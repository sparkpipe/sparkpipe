#pragma once

#include "sparkpipe/spark_kv_page_cache.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_core_util.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_kv_shared_index.h"
#include "sparkpipe/spark_model_driver_support.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SPARK_KV_PAGE_CACHE_DEMOTE_WINDOW 32u
#define SPARK_KV_PAGE_CACHE_BUSY_VICTIMS 16u
#define SPARK_KV_PAGE_CACHE_FAILED_WRITE_BATCH 32u

extern SparkStatus SparkKvPageStoreSample(const SparkKvPageStore *store, SparkKvPageStore *sample);

static uint64_t kvpc_hash_id(const SparkModelDriverCacheIdentity *identity, uint32_t token_count)
{
	uint64_t hash = SparkFnv1a64Bytes(
	    SparkFnv1a64Init(), identity->sha256, sizeof(identity->sha256));
	return SparkFnv1a64Mix(SparkFnv1a64U64(hash, token_count));
}

static uint32_t kvpc_bucket(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	return (uint32_t)(kvpc_hash_id(identity, token_count) % cache->hash_bucket_count);
}

static uint32_t kvpc_cfg_arena_ok(const SparkKvPageCacheConfiguration *cfg)
{
	if (cfg->kv_cache_arena == 0 || cfg->kv_cache_arena->block_token_count == 0u) {
		return 0u;
	}
	if (cfg->kv_cache_arena->block_token_count > SPARK_KV_CACHE_MAX_BLOCK_TOKENS) {
		return 0u;
	}
	if (cfg->entry_capacity > cfg->kv_cache_arena->logical_block_count) {
		return 0u;
	}
	if (cfg->page_store == 0) {
		return 1u;
	}
	return (cfg->page_store->abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION &&
	        cfg->page_store->logical_page_capacity >= cfg->kv_cache_arena->logical_block_count)
		? 1u : 0u;
}

static uint32_t kvpc_cfg_valid(const SparkKvPageCacheConfiguration *cfg)
{
	if (cfg == 0 || cfg->abi_version != SPARK_KV_PAGE_CACHE_ABI_VERSION ||
	    cfg->descriptor_bytes != SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES) {
		return 0u;
	}
	if (cfg->sequence_capacity == 0u || cfg->entry_capacity == 0u ||
	    cfg->hash_bucket_count == 0u || cfg->reserved0 != 0u) {
		return 0u;
	}
	if (cfg->entries == 0 || cfg->sequences == 0 ||
	    cfg->hash_bucket_heads == 0 || cfg->entry_indices_by_logical_page == 0) {
		return 0u;
	}
	return kvpc_cfg_arena_ok(cfg);
}

static uint32_t kvpc_valid(const SparkKvPageCache *cache)
{
	if (cache == 0 || cache->abi_version != SPARK_KV_PAGE_CACHE_ABI_VERSION ||
	    cache->descriptor_bytes != SPARK_KV_PAGE_CACHE_BYTES) {
		return 0u;
	}
	if (cache->sequence_capacity == 0u || cache->entry_capacity == 0u ||
	    cache->hash_bucket_count == 0u) {
		return 0u;
	}
	if (cache->kv_cache_arena == 0 || cache->kv_cache_arena->block_token_count == 0u) {
		return 0u;
	}
	if (cache->entries == 0 || cache->sequences == 0) {
		return 0u;
	}
	return (cache->hash_bucket_heads != 0 && cache->entry_indices_by_logical_page != 0) ? 1u : 0u;
}

static uint32_t kvpc_state_store_ok(const SparkKvPageCache *cache, const SparkKvPageStore *store)
{
	if (store == 0 || store == cache->page_store || store->worker_state == 0) {
		return 0u;
	}
	if (store->abi_version != SPARK_KV_PAGE_STORE_ABI_VERSION ||
	    store->descriptor_bytes != SPARK_KV_PAGE_STORE_BYTES) {
		return 0u;
	}
	return store->logical_page_capacity >= cache->kv_cache_arena->logical_block_count ? 1u : 0u;
}

SparkStatus SparkPcacheAttachState(
    SparkKvPageCache *cache,
    SparkKvPageStore *store,
    uint32_t anchor_token_count)
{
	if (kvpc_valid(cache) == 0u || cache->page_store == 0 || cache->state_store != 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (kvpc_state_store_ok(cache, store) == 0u || anchor_token_count == 0u ||
	    anchor_token_count % cache->kv_cache_arena->block_token_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cache->live_sequence_count != 0u || cache->published_page_count != 0u ||
	    store->backing_page_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	cache->state_store = store;
	cache->state_anchor_token_count = anchor_token_count;
	return SPARK_STATUS_OK;
}

static void kvpc_reset_entry_links(SparkKvPageCacheEntry *entry, uint32_t free_next)
{
	entry->parent_entry_index = SPARK_KV_PAGE_CACHE_NO_INDEX;
	entry->logical_page_index = SPARK_KV_CACHE_NO_BLOCK;
	entry->hash_next = SPARK_KV_PAGE_CACHE_NO_INDEX;
	entry->lru_prev = SPARK_KV_PAGE_CACHE_NO_INDEX;
	entry->lru_next = SPARK_KV_PAGE_CACHE_NO_INDEX;
	entry->free_next = free_next;
}

SparkStatus SparkKvPageCacheInitialize(
    SparkKvPageCache *cache,
    const SparkKvPageCacheConfiguration *configuration)
{
	uint32_t index;
	if (cache == 0 || kvpc_cfg_valid(configuration) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(cache, 0, sizeof(*cache));
	cache->abi_version = SPARK_KV_PAGE_CACHE_ABI_VERSION;
	cache->descriptor_bytes = SPARK_KV_PAGE_CACHE_BYTES;
	cache->sequence_capacity = configuration->sequence_capacity;
	cache->entry_capacity = configuration->entry_capacity;
	cache->hash_bucket_count = configuration->hash_bucket_count;
	cache->kv_cache_arena = configuration->kv_cache_arena;
	cache->page_store = configuration->page_store;
	cache->entries = configuration->entries;
	cache->sequences = configuration->sequences;
	cache->hash_bucket_heads = configuration->hash_bucket_heads;
	cache->entry_indices_by_logical_page = configuration->entry_indices_by_logical_page;
	cache->free_entry_head = 0u;
	cache->lru_head = SPARK_KV_PAGE_CACHE_NO_INDEX;
	cache->lru_tail = SPARK_KV_PAGE_CACHE_NO_INDEX;
	memset(cache->sequences, 0, (size_t)cache->sequence_capacity * sizeof(cache->sequences[0]));
	for (index = 0u; index < cache->sequence_capacity; index++) {
		cache->sequences[index].terminal_entry_index = SPARK_KV_PAGE_CACHE_NO_INDEX;
		cache->sequences[index].mutable_logical_page_index = SPARK_KV_CACHE_NO_BLOCK;
		cache->sequences[index].mutable_page_count = 0u;
	}
	memset(cache->entries, 0, (size_t)cache->entry_capacity * sizeof(cache->entries[0]));
	for (index = 0u; index < cache->entry_capacity; index++) {
		uint32_t nxt = index + 1u < cache->entry_capacity ? index + 1u : SPARK_KV_PAGE_CACHE_NO_INDEX;
		kvpc_reset_entry_links(&cache->entries[index], nxt);
	}
	for (index = 0u; index < cache->hash_bucket_count; index++) {
		cache->hash_bucket_heads[index] = SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	for (index = 0u; index < cache->kv_cache_arena->logical_block_count; index++) {
		cache->entry_indices_by_logical_page[index] = SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheAttachCopy(
    SparkKvPageCache *cache,
    const SparkKvPageCacheDeviceCopy *copy)
{
	if (kvpc_valid(cache) == 0u || copy == 0 || cache->device_copy.copy_page != 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (copy->copy_page == 0 || copy->retire_copies == 0 ||
	    copy->destination_pins == 0 || copy->defer_free == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cache->live_sequence_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	cache->device_copy = *copy;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheAttachUnread(
    SparkKvPageCache *cache,
    SparkKvPageCacheUnread *slots,
    uint32_t capacity)
{
	if (kvpc_valid(cache) == 0u || slots == 0 || capacity == 0u ||
	    (capacity & (capacity - 1u)) != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(slots, 0, (size_t)capacity * sizeof(*slots));
	cache->unread = slots;
	cache->unread_capacity = capacity;
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_snap_spec_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSnapshot *snapshot)
{
	if (snapshot == 0 || snapshot->store == 0 ||
	    snapshot->store->abi_version != SPARK_KV_SNAPSHOT_ABI_VERSION) {
		return 0u;
	}
	if (snapshot->page_capacity == 0u || snapshot->reserved0 != 0u ||
	    snapshot->links == 0 || snapshot->page == 0) {
		return 0u;
	}
	if (snapshot->pending_terminals == 0 || snapshot->pending_capacity == 0u) {
		return 0u;
	}
	return (cache->state_store == 0 || snapshot->state != 0) ? 1u : 0u;
}

SparkStatus SparkPcacheAttachSnapshot(
    SparkKvPageCache *cache,
    SparkKvPageCacheSnapshot *snapshot)
{
	if (kvpc_valid(cache) == 0u || cache->page_store == 0 || cache->snapshot != 0 ||
	    kvpc_snap_spec_ok(cache, snapshot) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	cache->snapshot = snapshot;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheAttachShared(
    SparkKvPageCache *cache,
    const SparkKvPageCacheSharedSpec *spec)
{
	if (kvpc_valid(cache) == 0u || spec == 0 || spec->index == 0 || spec->index->slots == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (spec->generations == 0 || spec->chain_slots == 0 ||
	    spec->chain_generations == 0 || spec->chain_capacity == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cache->state_store != 0 || cache->shared_index != 0 ||
	    cache->kv_cache_arena->shared_page_count != spec->index->slot_count) {
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	memset(
	    spec->generations, 0,
	    (size_t)cache->kv_cache_arena->logical_block_count * sizeof(*spec->generations));
	cache->shared_generations = spec->generations;
	cache->shared_chain_slots = spec->chain_slots;
	cache->shared_chain_generations = spec->chain_generations;
	cache->shared_chain_capacity = spec->chain_capacity;
	cache->shared_index = spec->index;
	return SPARK_STATUS_OK;
}

static void kvpc_lru_unlink(SparkKvPageCache *cache, uint32_t entry_index)
{
	SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	if (entry->lru_prev != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		cache->entries[entry->lru_prev].lru_next = entry->lru_next;
	} else {
		cache->lru_head = entry->lru_next;
	}
	if (entry->lru_next != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		cache->entries[entry->lru_next].lru_prev = entry->lru_prev;
	} else {
		cache->lru_tail = entry->lru_prev;
	}
	entry->lru_prev = SPARK_KV_PAGE_CACHE_NO_INDEX;
	entry->lru_next = SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static void kvpc_lru_link_after(SparkKvPageCache *cache, uint32_t entry_index, uint32_t previous)
{
	SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	uint32_t next = previous == SPARK_KV_PAGE_CACHE_NO_INDEX
		? cache->lru_head : cache->entries[previous].lru_next;
	entry->lru_prev = previous;
	entry->lru_next = next;
	if (previous == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		cache->lru_head = entry_index;
	} else {
		cache->entries[previous].lru_next = entry_index;
	}
	if (next == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		cache->lru_tail = entry_index;
	} else {
		cache->entries[next].lru_prev = entry_index;
	}
}

static uint32_t kvpc_lru_pred(const SparkKvPageCache *cache, uint64_t epoch)
{
	uint32_t forward = cache->lru_head;
	uint32_t backward = cache->lru_tail;
	for (;;) {
		if (backward == SPARK_KV_PAGE_CACHE_NO_INDEX ||
		    cache->entries[backward].last_used_epoch < epoch) {
			return backward;
		}
		if (forward == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			return cache->lru_tail;
		}
		if (cache->entries[forward].last_used_epoch > epoch) {
			return cache->entries[forward].lru_prev;
		}
		backward = cache->entries[backward].lru_prev;
		forward = cache->entries[forward].lru_next;
	}
}

static void kvpc_ref(SparkKvPageCache *cache, uint32_t entry_index)
{
	uint32_t prev = cache->entries[entry_index].reference_count;
	cache->entries[entry_index].reference_count = prev + 1u;
	if (prev == 0u) {
		kvpc_lru_unlink(cache, entry_index);
	}
}

static void kvpc_deref(SparkKvPageCache *cache, uint32_t entry_index)
{
	cache->entries[entry_index].reference_count--;
	if (cache->entries[entry_index].reference_count == 0u) {
		uint32_t pred = kvpc_lru_pred(cache, cache->entries[entry_index].last_used_epoch);
		kvpc_lru_link_after(cache, entry_index, pred);
	}
}

static uint64_t kvpc_wall_sec(void)
{
	struct timespec now;
	if (clock_gettime(CLOCK_REALTIME, &now) != 0 || now.tv_sec < 0) {
		return 0u;
	}
	return (uint64_t)now.tv_sec;
}

static void kvpc_touch(SparkKvPageCache *cache, uint32_t entry_index)
{
	cache->epoch++;
	cache->entries[entry_index].last_used_epoch = cache->epoch;
	cache->entries[entry_index].used_seconds = kvpc_wall_sec();
	if (cache->entries[entry_index].reference_count != 0u) {
		return;
	}
	kvpc_lru_unlink(cache, entry_index);
	kvpc_lru_link_after(cache, entry_index, cache->lru_tail);
}

static uint32_t kvpc_reused(const SparkKvPageCache *cache, uint32_t entry_index)
{
	return (cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) != 0u
		? 1u : 0u;
}

static void kvpc_mark_reused(SparkKvPageCache *cache, uint32_t entry_index)
{
	while (entry_index < cache->entry_capacity && kvpc_reused(cache, entry_index) == 0u) {
		cache->entries[entry_index].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED;
		entry_index = cache->entries[entry_index].parent_entry_index;
	}
}

static SparkKvPageCacheUnread *kvpc_unread_slot(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    uint32_t *tag)
{
	uint64_t value = 0u;
	memcpy(&value, identity->sha256, sizeof(value));
	value ^= (uint64_t)token_count * UINT64_C(0x9e3779b97f4a7c15);
	*tag = (uint32_t)value | 1u;
	return &cache->unread[(uint32_t)(value >> 32u) & (cache->unread_capacity - 1u)];
}

static void kvpc_note_unread(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    uint64_t used_seconds)
{
	SparkKvPageCacheUnread *slot;
	uint32_t tag;
	if (cache->unread == 0) {
		return;
	}
	slot = kvpc_unread_slot(cache, identity, token_count, &tag);
	slot->tag = tag;
	slot->used_seconds = (uint32_t)used_seconds;
}

static uint32_t kvpc_take_unread(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	SparkKvPageCacheUnread *slot;
	uint32_t tag;
	if (cache->unread == 0) {
		return 0u;
	}
	slot = kvpc_unread_slot(cache, identity, token_count, &tag);
	if (slot->tag != tag) {
		return 0u;
	}
	memset(slot, 0, sizeof(*slot));
	cache->unread_return_count++;
	return 1u;
}

static uint32_t kvpc_entry_matches(
    const SparkKvPageCacheEntry *entry,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	if ((entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u ||
	    entry->token_count != token_count) {
		return 0u;
	}
	return memcmp(&entry->identity, identity, sizeof(*identity)) == 0 ? 1u : 0u;
}

static uint32_t kvpc_find_const(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	uint32_t entry_index;
	if (kvpc_valid(cache) == 0u || identity == 0 || token_count == 0u) {
		return SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	entry_index = cache->hash_bucket_heads[kvpc_bucket(cache, identity, token_count)];
	while (entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		const SparkKvPageCacheEntry *entry;
		if (entry_index >= cache->entry_capacity) {
			return SPARK_KV_PAGE_CACHE_NO_INDEX;
		}
		entry = &cache->entries[entry_index];
		if (kvpc_entry_matches(entry, identity, token_count) != 0u) {
			return entry_index;
		}
		entry_index = entry->hash_next;
	}
	return SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static uint32_t kvpc_find_entry(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    uint32_t record_stats)
{
	uint32_t found = kvpc_find_const(cache, identity, token_count);
	if (found != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_touch(cache, found);
		if (record_stats != 0u) {
			cache->prefix_hit_count++;
		}
		return found;
	}
	if (record_stats != 0u) {
		cache->prefix_miss_count++;
	}
	return SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static void kvpc_unlink_entry(SparkKvPageCache *cache, uint32_t entry_index)
{
	SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	uint32_t bucket = kvpc_bucket(cache, &entry->identity, entry->token_count);
	uint32_t *link = &cache->hash_bucket_heads[bucket];
	while (*link != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (*link == entry_index) {
			*link = entry->hash_next;
			return;
		}
		link = &cache->entries[*link].hash_next;
	}
}

static uint32_t kvpc_copy_pins(const SparkKvPageCache *cache, uint32_t logical_page_index)
{
	return cache->device_copy.destination_pins != 0
		? cache->device_copy.destination_pins(cache->device_copy.context, logical_page_index)
		: 0u;
}

static uint32_t kvpc_shared_slot(const SparkKvPageCache *cache, uint32_t logical_page_index)
{
	const SparkKvCacheBlock *block;
	if (cache->shared_index == 0 ||
	    logical_page_index >= cache->kv_cache_arena->logical_block_count) {
		return SPARK_KV_SHARED_NO_SLOT;
	}
	block = &cache->kv_cache_arena->blocks[logical_page_index];
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) == 0u ||
	    block->resident_slot_index < cache->kv_cache_arena->shared_page_base) {
		return SPARK_KV_SHARED_NO_SLOT;
	}
	if (block->resident_slot_index - cache->kv_cache_arena->shared_page_base >=
	    cache->shared_index->slot_count) {
		return SPARK_KV_SHARED_NO_SLOT;
	}
	return block->resident_slot_index - cache->kv_cache_arena->shared_page_base;
}

static void kvpc_drop_shared(SparkKvPageCache *cache, uint32_t logical_page_index)
{
	uint32_t slot = kvpc_shared_slot(cache, logical_page_index);
	if (slot == SPARK_KV_SHARED_NO_SLOT) {
		return;
	}
	if (SparkKvSharedIndexWriting(cache->shared_index, slot) != 0u) {
		SparkKvSharedIndexAbandon(cache->shared_index, slot);
	} else {
		SparkKvSharedIndexRelease(cache->shared_index, slot);
	}
	cache->shared_generations[logical_page_index] = 0u;
}

static uint32_t kvpc_can_discard(const SparkKvPageCache *cache, uint32_t logical_page_index)
{
	const SparkKvCacheBlock *block;
	uint32_t pins;
	if (logical_page_index >= cache->kv_cache_arena->logical_block_count) {
		return 0u;
	}
	pins = kvpc_copy_pins(cache, logical_page_index);
	block = &cache->kv_cache_arena->blocks[logical_page_index];
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
	    block->reference_count != 1u || block->residency_reference_count != pins) {
		return 0u;
	}
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u) {
		return 0u;
	}
	return ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) == 0u || pins == 0u) ? 1u : 0u;
}

static SparkStatus kvpc_discard_page(SparkKvPageCache *cache, uint32_t logical_page_index)
{
	SparkKvCacheBlockView view;
	SparkStatus status;
	uint32_t pins = kvpc_copy_pins(cache, logical_page_index);
	if (kvpc_can_discard(cache, logical_page_index) == 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (cache->page_store != 0 &&
	    (cache->kv_cache_arena->blocks[logical_page_index].flags &
	     SPARK_KV_CACHE_BLOCK_FLAG_SHARED) == 0u) {
		status = SparkKvCacheArenaResolveBlock(cache->kv_cache_arena, logical_page_index, &view);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		status = cache->state_store != 0
			? SparkKvPageStoreInvalidatePair(
			      cache->page_store, cache->state_store, logical_page_index, view.generation)
			: SparkKvPageStoreInvalidate(cache->page_store, logical_page_index, view.generation);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	status = SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, logical_page_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (pins != 0u) {
		return cache->device_copy.defer_free(cache->device_copy.context, logical_page_index) ==
		    SPARK_STATUS_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	kvpc_drop_shared(cache, logical_page_index);
	return SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, logical_page_index);
}

static inline SparkStatus kvpc_alloc_state_entry(
    uint32_t **entries,
    uint32_t *count,
    uint32_t *capacity,
    uint32_t *stack_entries,
    uint32_t entry)
{
	if (*count == *capacity) {
		size_t cur = (size_t)(*capacity);
		size_t next_cap = cur != 0u ? cur + cur : 256u;
		uint32_t *grown = next_cap <= (size_t)UINT32_MAX
			? (uint32_t *)malloc(next_cap * sizeof(*grown)) : 0;
		if (grown == 0) {
			if (*entries != stack_entries) {
				free(*entries);
			}
			*entries = stack_entries;
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if (*count != 0u) {
			memcpy(grown, *entries, (size_t)(*count) * sizeof(*grown));
		}
		if (*entries != stack_entries) {
			free(*entries);
		}
		*entries = grown;
		*capacity = (uint32_t)next_cap;
	}
	(*entries)[*count] = entry;
	(*count)++;
	return SPARK_STATUS_OK;
}

#define SparkKvPageCacheAppendStateEntry kvpc_alloc_state_entry
