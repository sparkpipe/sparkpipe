uint64_t SparkPrefixCacheHashBlock(const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash);

typedef struct PrefixEntryKey {
	uint64_t parent_hash;
	uint64_t block_hash;
	uint64_t content_hash;
	uint32_t first_token_index;
	uint32_t token_count;
} PrefixEntryKey;

typedef struct PrefixLayoutSpec {
	uint32_t block_token_count;
	uint32_t entry_count;
	uint32_t logical_block_count;
	uint32_t sequence_binding_count;
	const void *entries;
	const void *sequence_bindings;
	uint32_t entry_hash_bucket_count;
	const void *entry_hash_bucket_heads;
	uint32_t binding_hash_bucket_count;
	const void *binding_lookup_heads;
	const void *binding_sequence_heads;
} PrefixLayoutSpec;

typedef struct PrefixInstallSpec {
	PrefixEntryKey key;
	const uint8_t *content_digest;
	uint32_t entry_flags;
	uint64_t operation_epoch;
} PrefixInstallSpec;

static uint32_t cache_minimum_u_32(uint32_t left, uint32_t right) {
    return left < right ? left : right;
}

static uint32_t maximum_reusable_token_count(const SparkPrefixCache *cache, uint32_t token_count) {
    if (cache == 0 || token_count <= 1u) return 0u;
    return token_count - 1u;
}

static uint64_t cache_mix_u_64(uint64_t hash_value, uint64_t value) {
    hash_value ^= value;
    hash_value *= 1099511628211ull;
    hash_value ^= hash_value >> 32u;
    return hash_value;
}

static uint32_t SparkPrefixCacheBucketIndex(uint64_t hash_value, uint32_t bucket_count) {
    hash_value ^= hash_value >> 33u;
    hash_value *= UINT64_C(0xff51afd7ed558ccd);
    hash_value ^= hash_value >> 33u;
    return (uint32_t)(hash_value % bucket_count);
}

static uint32_t SparkPrefixCacheEntryBucket(
	const SparkPrefixCache *cache, const PrefixEntryKey *key) {
	uint64_t h = cache_mix_u_64(key->parent_hash, key->block_hash);
	h = cache_mix_u_64(h, key->content_hash);
	h = cache_mix_u_64(h, ((uint64_t)key->first_token_index << 32u) | key->token_count);
	return SparkPrefixCacheBucketIndex(h, cache->entry_hash_bucket_count);
}

static uint32_t cache_binding_lookup_bucket(const SparkPrefixCache *cache,
    uint64_t sequence_id, uint32_t first_token_index) {
    return SparkPrefixCacheBucketIndex(cache_mix_u_64(sequence_id, first_token_index),
        cache->binding_hash_bucket_count);
}

static uint32_t cache_binding_sequence_bucket(const SparkPrefixCache *cache, uint64_t sequence_id) {
    return SparkPrefixCacheBucketIndex(sequence_id, cache->binding_hash_bucket_count);
}

static uint64_t cache_hash_block_content(const uint32_t *token_ids, uint32_t token_count) {
    uint64_t hash_value;
    uint32_t token_index;

    hash_value = 7809847782465536322ull;
    for (token_index = 0u; token_index < token_count; ++token_index) {
        hash_value = cache_mix_u_64(hash_value, ((uint64_t)token_ids[token_index] << 1u) ^
                (uint64_t)(token_index + 0x9e3779b9u));
    }
    return cache_mix_u_64(hash_value, token_count);
}


static void SparkPrefixCacheInitializeEntry(SparkPrefixCacheEntry *entry) {
    memset(entry, 0, sizeof(*entry));
    entry->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    entry->descriptor_bytes = SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES;
    entry->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    entry->hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
}

static void SparkPrefixCacheInitializeBinding(SparkPrefixCacheSequenceBinding *binding) {
    memset(binding, 0, sizeof(*binding));
    binding->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    binding->descriptor_bytes = SPARK_PREFIX_CACHE_BINDING_DESCRIPTOR_BYTES;
    binding->entry_index = SPARK_PREFIX_CACHE_NO_ENTRY;
    binding->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    binding->lookup_hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
    binding->sequence_hash_next = SPARK_PREFIX_CACHE_NO_ENTRY;
}

static int32_t SparkPrefixCacheLayoutValid(const PrefixLayoutSpec *s) {
	if (!s->block_token_count || s->block_token_count > SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS) return 0;
	if (!s->entry_count || !s->logical_block_count || !s->sequence_binding_count) return 0;
	if (!s->entries || !s->sequence_bindings) return 0;
	if ((s->entry_hash_bucket_count != 0u) != (s->entry_hash_bucket_heads != 0)) return 0;
	if ((s->binding_hash_bucket_count != 0u) != (s->binding_lookup_heads != 0)) return 0;
	return (s->binding_hash_bucket_count != 0u) == (s->binding_sequence_heads != 0);
}

static SparkStatus SparkPrefixCacheValidate(const SparkPrefixCache *cache) {
	PrefixLayoutSpec spec;
	if (!cache || cache->abi_version != SPARK_PREFIX_CACHE_ABI_VERSION ||
		cache->descriptor_bytes != SPARK_PREFIX_CACHE_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	spec.block_token_count = cache->block_token_count;
	spec.entry_count = cache->entry_count;
	spec.logical_block_count = cache->logical_block_count;
	spec.sequence_binding_count = cache->sequence_binding_count;
	spec.entries = cache->entries;
	spec.sequence_bindings = cache->sequence_bindings;
	spec.entry_hash_bucket_count = cache->entry_hash_bucket_count;
	spec.entry_hash_bucket_heads = cache->entry_hash_bucket_heads;
	spec.binding_hash_bucket_count = cache->binding_hash_bucket_count;
	spec.binding_lookup_heads = cache->binding_lookup_hash_bucket_heads;
	spec.binding_sequence_heads = cache->binding_sequence_hash_bucket_heads;
	if (!SparkPrefixCacheLayoutValid(&spec)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static uint32_t cache_entry_is_reusable(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry) {
	uint32_t req = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE;
	if (!cache || !entry) return 0u;
	if (!entry->token_count || entry->token_count > cache->block_token_count) return 0u;
	return (entry->flags & (req | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING)) == req;
}

static uint32_t cache_entry_is_committed(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry) {
	uint32_t mask = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE |
		SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
	uint32_t want = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE;
	if (cache_entry_is_reusable(cache, entry)) return 1u;
	return entry && (entry->flags & mask) == want ? 1u : 0u;
}

static uint32_t SparkPrefixCacheEntryIndex(const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry) {
	if (!cache || !entry) return SPARK_PREFIX_CACHE_NO_ENTRY;
	if (entry < cache->entries || entry >= cache->entries + cache->entry_count) return SPARK_PREFIX_CACHE_NO_ENTRY;
	return (uint32_t)(entry - cache->entries);
}

static void SparkPrefixCacheDigestBlock(const uint32_t *token_ids,
    uint32_t token_count, uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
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

static void cache_digest_from_tokens(SparkPrefixCacheDigestSource *source,
    const uint32_t *token_ids, uint32_t token_count) {
    source->token_ids = token_ids;
    source->token_count = token_count;
    source->ready = 0u;
}

static void cache_digest_from_value(SparkPrefixCacheDigestSource *source,
    const uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
    source->token_ids = 0;
    source->token_count = 0u;
    memcpy(source->digest, digest, SPARK_SHA256_DIGEST_BYTES);
    source->ready = 1u;
}

static const uint8_t *SparkPrefixCacheDigestValue(SparkPrefixCacheDigestSource *source) {
    if (source->ready == 0u) {
        SparkPrefixCacheDigestBlock(source->token_ids, source->token_count, source->digest);
        source->ready = 1u;
    }
    return source->digest;
}

static uint32_t cache_entry_matches(
	const SparkPrefixCache *cache, const SparkPrefixCacheEntry *e,
	const PrefixEntryKey *k, SparkPrefixCacheDigestSource *dig, uint32_t reusable_only) {
	if (!(e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID)) return 0u;
	if (e->parent_hash != k->parent_hash || e->block_hash != k->block_hash ||
		e->content_hash != k->content_hash) return 0u;
	if (e->first_token_index != k->first_token_index || e->token_count != k->token_count) return 0u;
	if (reusable_only && !cache_entry_is_reusable(cache, e)) return 0u;
	if (e->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) return 1u;
	return memcmp(e->content_digest, SparkPrefixCacheDigestValue(dig), SPARK_SHA256_DIGEST_BYTES) == 0;
}

static SparkPrefixCacheEntry *SparkPrefixCacheFindEntry(
	SparkPrefixCache *cache, const PrefixEntryKey *key,
	SparkPrefixCacheDigestSource *content_digest, uint32_t reusable_only) {
	uint32_t idx, visited;
	if (cache->entry_hash_bucket_count != 0u) {
		idx = cache->entry_hash_bucket_heads[SparkPrefixCacheEntryBucket(cache, key)];
		for (visited = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->entry_count; ++visited) {
			SparkPrefixCacheEntry *e;
			if (idx >= cache->entry_count) return 0;
			e = &cache->entries[idx];
			if (cache_entry_matches(cache, e, key, content_digest, reusable_only)) return e;
			idx = e->hash_next;
		}
		return 0;
	}
	for (idx = 0u; idx < cache->entry_count; ++idx) {
		SparkPrefixCacheEntry *e = &cache->entries[idx];
		if (cache_entry_matches(cache, e, key, content_digest, reusable_only)) return e;
	}
	return 0;
}

static SparkPrefixCacheSequenceBinding *binding_at_token_offset(SparkPrefixCache *cache,
    uint64_t sequence_id, uint32_t first_token_index) {
    uint32_t binding_index,visited;

    if (cache->binding_hash_bucket_count != 0u) {
        binding_index = cache->binding_lookup_hash_bucket_heads[
            cache_binding_lookup_bucket(cache, sequence_id, first_token_index)];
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

static void SparkPrefixCacheLinkEntry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry) {
    uint32_t bucket,entry_index;

    if (cache->entry_hash_bucket_count == 0u) return;
    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    bucket = SparkPrefixCacheEntryBucket(cache, &(PrefixEntryKey){entry->parent_hash, entry->block_hash,
		entry->content_hash, entry->first_token_index, entry->token_count});
    entry->hash_next = cache->entry_hash_bucket_heads[bucket];
    cache->entry_hash_bucket_heads[bucket] = entry_index;
}

static SparkStatus SparkPrefixCacheUnlinkEntry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry) {
    uint32_t bucket,current,entry_index,previous,visited;

    if (cache->entry_hash_bucket_count == 0u) return SPARK_STATUS_OK;
    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    bucket = SparkPrefixCacheEntryBucket(cache, &(PrefixEntryKey){entry->parent_hash, entry->block_hash,
		entry->content_hash, entry->first_token_index, entry->token_count});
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

static void SparkPrefixCacheLinkBinding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding) {
    uint32_t binding_index,bucket;

    if (cache->binding_hash_bucket_count == 0u) return;
    binding_index = (uint32_t)(binding - cache->sequence_bindings);
    bucket = cache_binding_lookup_bucket(cache, binding->sequence_id, binding->first_token_index);
    binding->lookup_hash_next = cache->binding_lookup_hash_bucket_heads[bucket];
    cache->binding_lookup_hash_bucket_heads[bucket] = binding_index;
    bucket = cache_binding_sequence_bucket(cache, binding->sequence_id);
    binding->sequence_hash_next = cache->binding_sequence_hash_bucket_heads[bucket];
    cache->binding_sequence_hash_bucket_heads[bucket] = binding_index;
}

static SparkStatus cache_unlink_binding_chain(SparkPrefixCacheSequenceBinding *bindings,
    uint32_t binding_count, uint32_t *head, uint32_t binding_index, uint32_t use_sequence_chain) {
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

static SparkStatus SparkPrefixCacheUnlinkBinding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding) {
    uint32_t binding_index,bucket;
    SparkStatus status;

    if (cache->binding_hash_bucket_count == 0u) return SPARK_STATUS_OK;
    binding_index = (uint32_t)(binding - cache->sequence_bindings);
    if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    bucket = cache_binding_lookup_bucket(cache, binding->sequence_id, binding->first_token_index);
    status = cache_unlink_binding_chain(cache->sequence_bindings,
        cache->sequence_binding_count, &cache->binding_lookup_hash_bucket_heads[bucket], binding_index, 0u);
    if (status != SPARK_STATUS_OK) return status;
    bucket = cache_binding_sequence_bucket(cache, binding->sequence_id);
    return cache_unlink_binding_chain(cache->sequence_bindings,
        cache->sequence_binding_count, &cache->binding_sequence_hash_bucket_heads[bucket], binding_index, 1u);
}

static SparkPrefixCacheSequenceBinding *cache_find_free_binding(SparkPrefixCache *cache) {
    if (cache == 0 || cache->free_binding_head == SPARK_PREFIX_CACHE_NO_ENTRY) return 0;
    if (cache->free_binding_head >= cache->sequence_binding_count ||
        (cache->sequence_bindings[cache->free_binding_head].flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) != 0u) {
        return 0;
    }
    return &cache->sequence_bindings[cache->free_binding_head];
}

static SparkStatus cache_acquire_logical_block(SparkPrefixCache *cache,
    uint32_t preferred_logical_block_index, uint32_t *logical_block_index_out) {
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaAcquireBlock(cache->kv_cache_arena, logical_block_index_out);
    if (preferred_logical_block_index >= cache->logical_block_count) {
        *logical_block_index_out = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    *logical_block_index_out = preferred_logical_block_index;
    return SPARK_STATUS_OK;
}

static SparkStatus cache_recycle_logical_block(SparkPrefixCache *cache, uint32_t logical_block_index) {
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaRecycleBlock(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus cache_retain_logical_block(SparkPrefixCache *cache, uint32_t logical_block_index) {
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus release_logical_block_reference(SparkPrefixCache *cache, uint32_t logical_block_index) {
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus mark_logical_block_resident(SparkPrefixCache *cache, uint32_t logical_block_index) {
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus fill_prefetch_source_block(SparkPrefixCache *cache,
    const SparkPrefixCacheEntry *entry, SparkKvCachePrefetchSourceBlock *source_block) {
    if (!cache || !entry || !source_block) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!(entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) ||
        entry->logical_block_index == SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK ||
        entry->logical_block_index >= cache->logical_block_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);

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

static SparkStatus cache_free_logical_block(SparkPrefixCache *cache, uint32_t logical_block_index) {
    if (cache->kv_cache_arena != 0)
        return SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, logical_block_index);
    return logical_block_index < cache->logical_block_count
        ? SPARK_STATUS_OK
        : SPARK_STATUS_INVALID_ARGUMENT;
}

static uint32_t has_current_lookahead_protection(
	const SparkPrefixCache *cache, const SparkPrefixCacheEntry *entry) {
	if (!cache || !entry || !cache->lookahead_protection_epoch) return 0u;
	return entry->lookahead_protection_epoch == cache->lookahead_protection_epoch &&
		entry->lookahead_request_count != 0u;
}

static uint32_t cache_entry_is_evictable(const SparkPrefixCacheEntry *entry) {
    return entry != 0 && (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u &&
        (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING) == 0u && entry->reference_count == 0u;
}

static uint32_t unprotected_victim_is_better(const SparkPrefixCacheEntry *candidate,
    const SparkPrefixCacheEntry *current) {
    if (current == 0) return 1u;
    return candidate->last_used_tick < current->last_used_tick;
}

static uint32_t protected_victim_is_better(const SparkPrefixCacheEntry *candidate,
    const SparkPrefixCacheEntry *current) {
    if (current == 0) return 1u;
    if (candidate->lookahead_priority != current->lookahead_priority)
        return candidate->lookahead_priority < current->lookahead_priority;
    return candidate->last_used_tick < current->last_used_tick;
}

static void cache_consider_victim(
	const SparkPrefixCache *cache, SparkPrefixCacheEntry *entry,
	SparkPrefixCacheEntry **unprot, SparkPrefixCacheEntry **prot) {
	if (!cache_entry_is_evictable(entry)) return;
	if (has_current_lookahead_protection(cache, entry)) {
		if (protected_victim_is_better(entry, *prot)) *prot = entry;
		return;
	}
	if (unprotected_victim_is_better(entry, *unprot)) *unprot = entry;
}

static SparkPrefixCacheEntry *SparkPrefixCacheSelectVictim(SparkPrefixCache *cache) {
	SparkPrefixCacheEntry *unprot = 0, *prot = 0;
	uint32_t i;
	if (cache->free_entry_head != SPARK_PREFIX_CACHE_NO_ENTRY) {
		if (cache->free_entry_head >= cache->entry_count) return 0;
		if (cache->entries[cache->free_entry_head].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) return 0;
		return &cache->entries[cache->free_entry_head];
	}
	for (i = 0u; i < cache->entry_count; ++i) {
		SparkPrefixCacheEntry *entry = &cache->entries[i];
		if (!(entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID)) return entry;
		cache_consider_victim(cache, entry, &unprot, &prot);
	}
	if (unprot) return unprot;
	if (prot) cache->lookahead_protected_eviction_skip_count += 1u;
	return prot;
}

static uint32_t SparkPrefixCacheNowSeconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_REALTIME, &now) != 0 || now.tv_sec <= 0) return 0u;
    return (uint32_t)now.tv_sec;
}

static SparkStatus SparkPrefixCacheInvalidateEntry(SparkPrefixCache *cache, SparkPrefixCacheEntry *entry) {
    uint32_t entry_index;
    SparkStatus status;

    if (entry == 0 || (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u) return SPARK_STATUS_OK;
    if (entry->reference_count != 0u) SPARK_FAIL(SPARK_STATUS_BUSY);
    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (entry->logical_block_index != SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK) {
        status = cache_free_logical_block(cache, entry->logical_block_index);
        if (status != SPARK_STATUS_OK) return status;
    }
    status = SparkPrefixCacheUnlinkEntry(cache, entry);
    if (status != SPARK_STATUS_OK) return status;
    SparkPrefixCacheInitializeEntry(entry);
    entry->reserved = cache->free_entry_head;
    cache->free_entry_head = entry_index;
    return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheInstallEntry(
	SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, const PrefixInstallSpec *spec) {
	uint32_t entry_index = SparkPrefixCacheEntryIndex(cache, entry);
	uint32_t logical_block_index;
	SparkStatus status;
	if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (entry->flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) {
		if (entry->reference_count != 0u) SPARK_FAIL(SPARK_STATUS_BUSY);
		logical_block_index = entry->logical_block_index;
		status = cache_recycle_logical_block(cache, logical_block_index);
		if (status != SPARK_STATUS_OK) return status;
		status = SparkPrefixCacheUnlinkEntry(cache, entry);
		if (status != SPARK_STATUS_OK) return status;
		cache->evicted_block_count += 1u;
	} else {
		if (cache->free_entry_head != entry_index) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = cache_acquire_logical_block(cache, entry_index, &logical_block_index);
		if (status != SPARK_STATUS_OK) return status;
		cache->free_entry_head = entry->reserved;
	}
	entry->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	entry->descriptor_bytes = SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES;
	entry->flags = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | spec->entry_flags;
	entry->token_count = spec->key.token_count;
	entry->first_token_index = spec->key.first_token_index;
	entry->logical_block_index = logical_block_index;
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
	cache->tick += 1u;
	entry->last_used_tick = cache->tick;
	entry->used_seconds = SparkPrefixCacheNowSeconds();
	cache->inserted_block_count += 1u;
	if (spec->entry_flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY) cache->live_only_block_count += 1u;
	SparkPrefixCacheLinkEntry(cache, entry);
	return SPARK_STATUS_OK;
}

static void SparkPrefixCacheInitializeLookup(SparkPrefixCacheLookup *lookup,
    uint64_t sequence_id, uint32_t requested_token_count) {
    memset(lookup, 0, sizeof(*lookup));
    lookup->abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
    lookup->descriptor_bytes = SPARK_PREFIX_CACHE_LOOKUP_DESCRIPTOR_BYTES;
    lookup->requested_token_count = requested_token_count;
    lookup->logical_block_index = SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK;
    lookup->sequence_id = sequence_id;
    lookup->last_block_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
}

static void cache_prepare_reservation_output(SparkPrefixCacheReservation *reservation,
    uint64_t sequence_id, uint32_t requested_token_count, uint64_t operation_epoch) {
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

static SparkStatus SparkPrefixCacheReleaseBinding(SparkPrefixCache *cache, SparkPrefixCacheSequenceBinding *binding) {
    uint32_t binding_index;
    SparkStatus status;

    if (binding == 0 || (binding->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) == 0u)
        return SPARK_STATUS_OK;
    if (binding->entry_index >= cache->entry_count || cache->entries[binding->entry_index].reference_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    binding_index = (uint32_t)(binding - cache->sequence_bindings);
    if (binding_index >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = release_logical_block_reference(cache, binding->logical_block_index);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkPrefixCacheUnlinkBinding(cache, binding);
    if (status != SPARK_STATUS_OK) return status;
    cache->entries[binding->entry_index].reference_count -= 1u;
    cache->released_block_count += 1u;
    SparkPrefixCacheInitializeBinding(binding);
    binding->reserved = cache->free_binding_head;
    cache->free_binding_head = binding_index;
    return SPARK_STATUS_OK;
}

static SparkStatus acquire_entry_for_sequence(SparkPrefixCache *cache,
    uint64_t sequence_id, SparkPrefixCacheEntry *entry, uint64_t operation_epoch, uint32_t binding_is_pending) {
    SparkPrefixCacheSequenceBinding *binding;
    uint32_t next_free_binding_index;
    uint32_t entry_index;
    SparkStatus status;

    entry_index = SparkPrefixCacheEntryIndex(cache, entry);
    if (entry_index == SPARK_PREFIX_CACHE_NO_ENTRY) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    binding = binding_at_token_offset(cache, sequence_id, entry->first_token_index);
    if (binding != 0) {
        if (binding->entry_index != entry_index) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        if (binding_is_pending != 0u)
            binding->flags |= SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING;
        return SPARK_STATUS_OK;
    }
    binding = cache_find_free_binding(cache);
    if (binding == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = cache_retain_logical_block(cache, entry->logical_block_index);
    if (status != SPARK_STATUS_OK) return status;
    next_free_binding_index = binding->reserved;
    if (cache->free_binding_head != (uint32_t)(binding - cache->sequence_bindings)) {
        (void)release_logical_block_reference(cache, entry->logical_block_index);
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
    entry->reference_count += 1u;
    cache->acquired_block_count += 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus cache_invalidate_pending_entry(
	SparkPrefixCache *cache, SparkPrefixCacheEntry *entry, uint64_t epoch) {
	uint32_t req = SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID | SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING;
	SparkStatus status;
	if ((entry->flags & req) != req || entry->reservation_epoch != epoch || entry->reference_count != 0u)
		return SPARK_STATUS_OK;
	status = SparkPrefixCacheInvalidateEntry(cache, entry);
	if (status != SPARK_STATUS_OK) return status;
	cache->cancelled_reserved_block_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus cache_rollback_hashed_bindings(
	SparkPrefixCache *cache, uint64_t seq_id, uint64_t epoch) {
	uint32_t idx = cache->binding_sequence_hash_bucket_heads[cache_binding_sequence_bucket(cache, seq_id)];
	uint32_t visited, entry_idx, next_idx;
	for (visited = 0u; idx != SPARK_PREFIX_CACHE_NO_ENTRY && visited < cache->sequence_binding_count; ++visited) {
		SparkPrefixCacheSequenceBinding *b;
		SparkStatus st;
		if (idx >= cache->sequence_binding_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		b = &cache->sequence_bindings[idx];
		next_idx = b->sequence_hash_next;
		if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) && b->sequence_id == seq_id &&
			b->acquire_epoch == epoch) {
			entry_idx = b->entry_index;
			st = SparkPrefixCacheReleaseBinding(cache, b);
			if (st != SPARK_STATUS_OK) return st;
			st = cache_invalidate_pending_entry(cache, &cache->entries[entry_idx], epoch);
			if (st != SPARK_STATUS_OK) return st;
		}
		idx = next_idx;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkPrefixCacheRollbackEpoch(
	SparkPrefixCache *cache, uint64_t seq_id, uint64_t epoch) {
	uint32_t i;
	SparkStatus st;
	if (cache->binding_hash_bucket_count != 0u)
		return cache_rollback_hashed_bindings(cache, seq_id, epoch);
	for (i = 0u; i < cache->sequence_binding_count; ++i) {
		SparkPrefixCacheSequenceBinding *b = &cache->sequence_bindings[i];
		if ((b->flags & SPARK_PREFIX_CACHE_BINDING_FLAG_VALID) && b->sequence_id == seq_id &&
			b->acquire_epoch == epoch) {
			st = SparkPrefixCacheReleaseBinding(cache, b);
			if (st != SPARK_STATUS_OK) return st;
		}
	}
	for (i = 0u; i < cache->entry_count; ++i) {
		st = cache_invalidate_pending_entry(cache, &cache->entries[i], epoch);
		if (st != SPARK_STATUS_OK) return st;
	}
	return SPARK_STATUS_OK;
}

static uint32_t cache_entry_scan_limit(const SparkPrefixCache *cache) {
    if (cache->inserted_block_count < cache->entry_count) return (uint32_t)cache->inserted_block_count;
    return cache->entry_count;
}


typedef struct SparkPrefixCacheParentIndex {
    uint32_t *slots;
    uint32_t mask;
} SparkPrefixCacheParentIndex;

static uint32_t SparkPrefixCacheParentSlot(const SparkPrefixCacheParentIndex *index,
    uint64_t block_hash, uint32_t first_token_index) {
    return (uint32_t)((block_hash ^ ((uint64_t)first_token_index * UINT64_C(0x9E3779B97F4A7C15))) & index->mask);
}

static void cache_parent_index_add(SparkPrefixCacheParentIndex *index,
    const SparkPrefixCache *cache, uint32_t entry_index) {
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

static SparkStatus cache_parent_index_open(SparkPrefixCacheParentIndex *index,
    const SparkPrefixCache *cache, uint32_t record_count) {
    uint64_t slot_count = 4u,target;
    uint32_t entry_index,entry_limit;

    entry_limit = cache_entry_scan_limit(cache);
    target = (uint64_t)entry_limit + (uint64_t)record_count;
    if (target > cache->entry_count)
        target = cache->entry_count;
    while (slot_count < 2ull * target)
        slot_count <<= 1u;
    index->mask = (uint32_t)(slot_count - 1u);
    index->slots = (uint32_t *)calloc((size_t)slot_count, sizeof(index->slots[0]));
    if (index->slots == 0) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (entry_index = 0u; entry_index < entry_limit; ++entry_index) {
        if (cache_entry_is_reusable(cache, &cache->entries[entry_index]) != 0u)
            cache_parent_index_add(index, cache, entry_index);
    }
    return SPARK_STATUS_OK;
}

static SparkPrefixCacheEntry *SparkPrefixCacheFindParent(const SparkPrefixCacheParentIndex *index,
    SparkPrefixCache *cache, const SparkPrefixCacheCommittedRecord *record) {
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

static void cache_parent_index_close(SparkPrefixCacheParentIndex *index) {
	free(index->slots);
	index->slots = 0;
	index->mask = 0u;
}


typedef struct SparkPrefixCacheWalk {
    uint64_t parent_hash;
    uint32_t token_offset;
    uint32_t matched_block_count;
    uint32_t partial;
    uint32_t clock_read;
    uint32_t now_seconds;
} SparkPrefixCacheWalk;

static void cache_hash_prefix_states(const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash,
    uint64_t *block_states, uint64_t *content_states) {
    uint32_t token_index;
    block_states[0] = parent_hash ^ 1099511628211ull;
    content_states[0] = 7809847782465536322ull;
    for (token_index = 0u; token_index < token_count; ++token_index) {
        block_states[token_index + 1u] = cache_mix_u_64(block_states[token_index],
            (uint64_t)token_ids[token_index] + ((uint64_t)token_index << 32u));
        content_states[token_index + 1u] = cache_mix_u_64(content_states[token_index],
            ((uint64_t)token_ids[token_index] << 1u) ^ (uint64_t)(token_index + 0x9e3779b9u));
    }
}

static void SparkPrefixCacheTouchEntry(SparkPrefixCache *cache,
    SparkPrefixCacheEntry *entry, SparkPrefixCacheWalk *walk, uint64_t block_hash, uint32_t count) {
    if (walk->clock_read == 0u) {
        walk->now_seconds = SparkPrefixCacheNowSeconds();
        walk->clock_read = 1u;
    }
    cache->tick++;
    entry->last_used_tick = cache->tick;
    entry->used_seconds = walk->now_seconds;
    walk->parent_hash = block_hash;
    walk->token_offset += count;
    walk->matched_block_count++;
    walk->partial = count != cache->block_token_count;
}

static SparkPrefixCacheEntry *cache_walk_next_bounded(SparkPrefixCache *cache,
    const uint32_t *token_ids, uint32_t maximum, SparkPrefixCacheWalk *walk) {
    SparkPrefixCacheEntry *entry;
    SparkPrefixCacheDigestSource digest;
    uint32_t count;
    uint64_t block_hash,content_hash;
    uint64_t block_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];
    uint64_t content_states[SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS + 1u];

    if (walk->partial != 0u || walk->token_offset >= maximum) return 0;
    if (walk->matched_block_count == 0u)
        walk->parent_hash = SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH;
    count = cache_minimum_u_32(cache->block_token_count, maximum - walk->token_offset);
    block_hash = SparkPrefixCacheHashBlock(&token_ids[walk->token_offset], count,walk->parent_hash);
    content_hash = cache_hash_block_content(&token_ids[walk->token_offset],count);
    cache_digest_from_tokens(&digest,&token_ids[walk->token_offset], count);
    entry = SparkPrefixCacheFindEntry(cache,
        &(PrefixEntryKey){walk->parent_hash, block_hash, content_hash, walk->token_offset, count},
        &digest, 1u);
    if (entry != 0) {
        SparkPrefixCacheTouchEntry(cache,entry,walk,block_hash,count);
        return entry;
    }
    if (count <= 1u) return 0;
    cache_hash_prefix_states(&token_ids[walk->token_offset],count - 1u,
        walk->parent_hash,block_states,content_states);
    for (count -= 1u; count != 0u; count--) {
        block_hash = cache_mix_u_64(block_states[count],count);
        content_hash = cache_mix_u_64(content_states[count],count);
        cache_digest_from_tokens(&digest,&token_ids[walk->token_offset],count);
        entry = SparkPrefixCacheFindEntry(cache,
            &(PrefixEntryKey){walk->parent_hash, block_hash, content_hash, walk->token_offset, count},
            &digest, 1u);
        if (entry == 0) continue;
        SparkPrefixCacheTouchEntry(cache,entry,walk,block_hash,count);
        return entry;
    }
    return 0;
}

static SparkPrefixCacheEntry *SparkPrefixCacheWalkNext(
	SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheWalk *walk) {
    return(cache_walk_next_bounded(cache,token_ids,maximum_reusable_token_count(cache,token_count),walk));
}

