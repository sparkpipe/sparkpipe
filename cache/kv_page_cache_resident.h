#pragma once

#include "kv_page_cache_restore.h"

static uint32_t kvpc_export_entry_ok(const SparkKvPageCache *cache, uint32_t index)
{
	const SparkKvCacheArena *arena = cache->kv_cache_arena;
	const SparkKvPageCacheEntry *entry;
	const SparkKvCacheBlock *block;
	uint32_t mask = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID | SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE;
	if (index >= cache->entry_capacity) {
		return 0u;
	}
	entry = &cache->entries[index];
	if ((entry->flags & mask) != SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID ||
	    entry->page_count == 0u || entry->logical_page_index >= arena->logical_block_count) {
		return 0u;
	}
	if (cache->entry_indices_by_logical_page[entry->logical_page_index] != index) {
		return 0u;
	}
	block = &arena->blocks[entry->logical_page_index];
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u ||
	    (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u) {
		return 0u;
	}
	if (block->resident_slot_index >= arena->resident_block_capacity) {
		return 0u;
	}
	return arena->resident_slot_logical_block_indices[block->resident_slot_index] ==
	    entry->logical_page_index ? 1u : 0u;
}

static uint32_t kvpc_export_less(
    uint32_t left_pages,
    uint32_t left_entry,
    uint32_t right_pages,
    uint32_t right_entry)
{
	if (left_pages != right_pages) {
		return left_pages < right_pages ? 1u : 0u;
	}
	return left_entry < right_entry ? 1u : 0u;
}

static uint32_t kvpc_export_chain_ok(const SparkKvPageCache *cache, uint32_t index)
{
	uint32_t cur = index;
	uint32_t steps = 0u;
	while (steps <= cache->entry_capacity) {
		const SparkKvPageCacheEntry *entry;
		uint32_t parent;
		if (kvpc_export_entry_ok(cache, cur) == 0u) {
			return 0u;
		}
		entry = &cache->entries[cur];
		parent = entry->parent_entry_index;
		if ((entry->page_count == 1u) != (parent == SPARK_KV_PAGE_CACHE_NO_INDEX)) {
			return 0u;
		}
		if (parent == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			return 1u;
		}
		if (parent >= cache->entry_capacity ||
		    kvpc_export_less(
		        cache->entries[parent].page_count, parent,
		        entry->page_count, cur) == 0u) {
			return 0u;
		}
		cur = parent;
		steps++;
	}
	return 0u;
}

static void kvpc_exp_heap_sift(
    SparkKvPageCacheResidentRecord *records,
    uint32_t root,
    uint32_t count)
{
	for (;;) {
		uint32_t child = root * 2u + 1u;
		uint32_t pick = root;
		if (child < count &&
		    kvpc_export_less(
		        records[pick].page_count, records[pick].reserved0,
		        records[child].page_count, records[child].reserved0) != 0u) {
			pick = child;
		}
		if (child + 1u < count &&
		    kvpc_export_less(
		        records[pick].page_count, records[pick].reserved0,
		        records[child + 1u].page_count, records[child + 1u].reserved0) != 0u) {
			pick = child + 1u;
		}
		if (pick == root) {
			return;
		}
		SparkKvPageCacheResidentRecord swap = records[root];
		records[root] = records[pick];
		records[pick] = swap;
		root = pick;
	}
}

static uint32_t kvpc_exp_heap_push(
    SparkKvPageCacheResidentRecord *records,
    uint32_t count,
    uint32_t capacity,
    uint32_t page_count,
    uint32_t entry_index)
{
	uint32_t node;
	if (count < capacity) {
		node = count;
		records[node].page_count = page_count;
		records[node].reserved0 = entry_index;
		while (node > 0u) {
			uint32_t parent = (node - 1u) / 2u;
			if (kvpc_export_less(
			        records[parent].page_count, records[parent].reserved0,
			        records[node].page_count, records[node].reserved0) == 0u) {
				break;
			}
			SparkKvPageCacheResidentRecord swap = records[parent];
			records[parent] = records[node];
			records[node] = swap;
			node = parent;
		}
		return count + 1u;
	}
	if (kvpc_export_less(
	        page_count, entry_index,
	        records[0].page_count, records[0].reserved0) != 0u) {
		records[0].page_count = page_count;
		records[0].reserved0 = entry_index;
		kvpc_exp_heap_sift(records, 0u, count);
	}
	return count;
}

static uint32_t kvpc_find_exp_parent(
    const SparkKvPageCacheResidentRecord *records,
    uint32_t count,
    uint32_t target_pages,
    uint32_t target_entry)
{
	uint32_t low = 0u;
	uint32_t high = count;
	while (low < high) {
		uint32_t mid = low + (high - low) / 2u;
		if (records[mid].page_count == target_pages &&
		    records[mid].reserved0 == target_entry) {
			return mid;
		}
		if (kvpc_export_less(
		        records[mid].page_count, records[mid].reserved0,
		        target_pages, target_entry) != 0u) {
			low = mid + 1u;
		} else {
			high = mid;
		}
	}
	return SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static void kvpc_fill_export_records(
    const SparkKvPageCache *cache,
    SparkKvPageCacheResidentRecord *records,
    uint32_t count)
{
	const SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t idx;
	for (idx = 0u; idx < count; idx++) {
		uint32_t entry_idx = records[idx].reserved0;
		const SparkKvPageCacheEntry *entry = &cache->entries[entry_idx];
		const SparkKvCacheBlock *block = &arena->blocks[entry->logical_page_index];
		uint32_t parent_rec = SPARK_KV_PAGE_CACHE_NO_INDEX;
		if (entry->parent_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
			uint32_t p_idx = entry->parent_entry_index;
			parent_rec = kvpc_find_exp_parent(
			    records, idx, cache->entries[p_idx].page_count, p_idx);
		}
		memset(&records[idx], 0, sizeof(records[idx]));
		records[idx].identity = entry->identity;
		records[idx].token_count = entry->token_count;
		records[idx].page_count = entry->page_count;
		records[idx].resident_slot = block->resident_slot_index;
		records[idx].parent_record = parent_rec;
		records[idx].flags = entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED;
		records[idx].reserved0 = entry_idx;
		records[idx].used_seconds = entry->used_seconds;
	}
	for (idx = 0u; idx < count; idx++) {
		records[idx].reserved0 = 0u;
	}
}

SparkStatus SparkPcacheExportResident(
    const SparkKvPageCache *cache,
    SparkKvPageCacheResidentRecord *records,
    uint32_t capacity,
    uint32_t *count_out)
{
	const SparkKvCacheArena *arena;
	uint32_t slot;
	uint32_t count = 0u;
	uint32_t idx;
	if (kvpc_valid(cache) == 0u || records == 0 || count_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*count_out = 0u;
	arena = cache->kv_cache_arena;
	if (capacity == 0u || arena->resident_block_capacity == 0u) {
		return SPARK_STATUS_OK;
	}
	for (slot = 0u; slot < arena->resident_block_capacity; slot++) {
		uint32_t page = arena->resident_slot_logical_block_indices[slot];
		uint32_t entry_idx;
		if (page >= arena->logical_block_count) {
			continue;
		}
		entry_idx = cache->entry_indices_by_logical_page[page];
		if (entry_idx >= cache->entry_capacity ||
		    cache->entries[entry_idx].logical_page_index != page) {
			continue;
		}
		if (arena->blocks[page].resident_slot_index != slot ||
		    kvpc_export_chain_ok(cache, entry_idx) == 0u) {
			continue;
		}
		count = kvpc_exp_heap_push(
		    records, count, capacity, cache->entries[entry_idx].page_count, entry_idx);
	}
	for (idx = count; idx > 1u; idx--) {
		SparkKvPageCacheResidentRecord swap = records[0];
		records[0] = records[idx - 1u];
		records[idx - 1u] = swap;
		kvpc_exp_heap_sift(records, 0u, idx - 1u);
	}
	kvpc_fill_export_records(cache, records, count);
	*count_out = count;
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_record_tokens_ok(
    const SparkKvCacheArena *arena,
    const SparkKvPageCacheResidentRecord *record)
{
	uint64_t block = arena->block_token_count;
	uint64_t low;
	uint64_t high;
	if (record->reserved0 != 0u ||
	    (record->flags & ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) != 0u ||
	    record->page_count == 0u) {
		return 0u;
	}
	low = (uint64_t)(record->page_count - 1u) * block;
	high = (uint64_t)record->page_count * block;
	return ((uint64_t)record->token_count > low && (uint64_t)record->token_count <= high) ? 1u : 0u;
}

static uint32_t kvpc_record_fits(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheResidentRecord *record,
    uint32_t parent)
{
	const SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t block = arena->block_token_count;
	if (kvpc_record_tokens_ok(arena, record) == 0u) {
		return 0u;
	}
	if ((parent == SPARK_KV_PAGE_CACHE_NO_INDEX) != (record->page_count == 1u)) {
		return 0u;
	}
	if (parent != SPARK_KV_PAGE_CACHE_NO_INDEX &&
	    (cache->entries[parent].page_count + 1u != record->page_count ||
	     cache->entries[parent].token_count != (record->page_count - 1u) * block)) {
		return 0u;
	}
	if (record->resident_slot >= arena->resident_block_capacity ||
	    arena->resident_slot_logical_block_indices[record->resident_slot] != SPARK_KV_CACHE_NO_BLOCK) {
		return 0u;
	}
	return kvpc_find_const(cache, &record->identity, record->token_count) ==
	    SPARK_KV_PAGE_CACHE_NO_INDEX ? 1u : 0u;
}

static SparkStatus kvpc_stage_adopt_block(
    SparkKvPageCache *cache,
    uint32_t resident_slot,
    uint32_t *page_out)
{
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	SparkStatus status = SparkKvCacheArenaAcquireBlock(cache->kv_cache_arena, &page);
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, page);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaAdoptResidentSlot(cache->kv_cache_arena, page, resident_slot);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaMarkBlockDirty(cache->kv_cache_arena, page);
	}
	if (status == SPARK_STATUS_OK &&
	    cache->entry_indices_by_logical_page[page] != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	*page_out = page;
	return status;
}

static SparkStatus kvpc_adopt_one(
    SparkKvPageCache *cache,
    const SparkKvPageCacheResidentRecord *record,
    uint32_t parent,
    uint64_t record_epoch)
{
	SparkKvPageCacheEntry *entry;
	uint32_t entry_index;
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	uint32_t bucket;
	SparkStatus status = kvpc_acquire_entry(cache, &entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvpc_stage_adopt_block(cache, record->resident_slot, &page);
	if (status != SPARK_STATUS_OK) {
		kvpc_abort_import_page(cache, entry_index, page);
		SPARK_RETURN(status);
	}
	entry = &cache->entries[entry_index];
	entry->flags = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID | record->flags |
	    (cache->state_store != 0 ? SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS : 0u);
	if (cache->snapshot != 0 && cache->snapshot->store != 0 &&
	    (entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) != 0u) {
		SparkKvSnapshotKey key;
		kvpc_snap_key(
		    cache, &record->identity, record->token_count, SPARK_KV_SNAPSHOT_FILE_PAGES, &key);
		if (SparkKvSnapshotContains(cache->snapshot->store, &key) == 0u) {
			entry->flags &= ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED;
		}
	}
	entry->token_count = record->token_count;
	entry->page_count = record->page_count;
	entry->parent_entry_index = parent;
	entry->logical_page_index = page;
	entry->reference_count = 1u;
	entry->identity = record->identity;
	cache->entry_indices_by_logical_page[page] = entry_index;
	cache->epoch = record_epoch;
	entry->last_used_epoch = record_epoch;
	entry->used_seconds = record->used_seconds;
	bucket = kvpc_bucket(cache, &entry->identity, entry->token_count);
	entry->hash_next = cache->hash_bucket_heads[bucket];
	cache->hash_bucket_heads[bucket] = entry_index;
	cache->published_page_count++;
	if (parent != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_ref(cache, parent);
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_resolve_adopt_parent(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheResidentRecord *records,
    uint32_t index,
    uint64_t epoch_base)
{
	const SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t p_rec = records[index].parent_record;
	uint32_t rslot;
	uint32_t page;
	uint32_t entry_idx;
	if (p_rec >= index) {
		return SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	rslot = records[p_rec].resident_slot;
	if (rslot >= arena->resident_block_capacity) {
		return SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	page = arena->resident_slot_logical_block_indices[rslot];
	if (page >= arena->logical_block_count) {
		return SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	entry_idx = cache->entry_indices_by_logical_page[page];
	if (entry_idx >= cache->entry_capacity) {
		return SPARK_KV_PAGE_CACHE_NO_INDEX;
	}
	return cache->entries[entry_idx].last_used_epoch == epoch_base + (uint64_t)p_rec + 1u
	    ? entry_idx : SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static void kvpc_deref_adopted(SparkKvPageCache *cache, uint64_t epoch_base)
{
	const SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t slot;
	for (slot = 0u; slot < arena->resident_block_capacity; slot++) {
		uint32_t page = arena->resident_slot_logical_block_indices[slot];
		uint32_t entry_idx;
		if (page >= arena->logical_block_count) {
			continue;
		}
		entry_idx = cache->entry_indices_by_logical_page[page];
		if (entry_idx < cache->entry_capacity &&
		    cache->entries[entry_idx].last_used_epoch > epoch_base) {
			kvpc_deref(cache, entry_idx);
		}
	}
}

static SparkStatus kvpc_try_adopt_record(
    SparkKvPageCache *cache,
    const SparkKvPageCacheResidentRecord *records,
    uint32_t index,
    uint64_t epoch_base,
    uint32_t *adopted_io)
{
	uint32_t parent = SPARK_KV_PAGE_CACHE_NO_INDEX;
	SparkStatus status;
	if (records[index].parent_record != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		parent = kvpc_resolve_adopt_parent(cache, records, index, epoch_base);
		if (parent == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			return SPARK_STATUS_OK;
		}
	}
	if (kvpc_record_fits(cache, &records[index], parent) == 0u) {
		return SPARK_STATUS_OK;
	}
	status = kvpc_adopt_one(cache, &records[index], parent, epoch_base + (uint64_t)index + 1u);
	if (status == SPARK_STATUS_OK) {
		(*adopted_io)++;
	}
	return status;
}

SparkStatus SparkPcacheAdoptResident(
    SparkKvPageCache *cache,
    const SparkKvPageCacheResidentRecord *records,
    uint32_t count,
    uint32_t *adopted_out)
{
	uint64_t epoch_base;
	uint32_t index;
	uint32_t adopted = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	if (kvpc_valid(cache) == 0u || (records == 0 && count != 0u) || adopted_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*adopted_out = 0u;
	if (count == 0u) {
		return SPARK_STATUS_OK;
	}
	epoch_base = cache->epoch;
	for (index = 0u; index < count && status == SPARK_STATUS_OK; index++) {
		status = kvpc_try_adopt_record(cache, records, index, epoch_base, &adopted);
	}
	kvpc_deref_adopted(cache, epoch_base);
	*adopted_out = adopted;
	return status == SPARK_STATUS_CAPACITY_EXCEEDED ? SPARK_STATUS_OK : status;
}
