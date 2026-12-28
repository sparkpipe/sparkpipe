#pragma once

#include "kv_page_cache_publish.h"

static SparkStatus kvpc_snap_copy(
    SparkKvPageStore *store,
    uint32_t direction,
    uintptr_t device_address,
    uint8_t *host,
    uint64_t bytes)
{
	if (bytes == 0u) {
		return SPARK_STATUS_OK;
	}
	if (device_address == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (store->copy_function != 0) {
		return store->copy_function(
		    store->copy_context, direction, device_address, host, bytes);
	}
	if (direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) {
		memcpy(host, (const void *)device_address, (size_t)bytes);
	} else {
		memcpy((void *)device_address, host, (size_t)bytes);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_snap_page(
    SparkKvPageCache *cache,
    uint32_t direction,
    uint32_t logical_page_index,
    uint8_t *host)
{
	SparkKvCacheBlockView view;
	SparkStatus status = SparkKvCacheArenaResolveBlock(
	    cache->kv_cache_arena, logical_page_index, &view);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (view.key_block_stride_bytes + view.value_block_stride_bytes !=
	    cache->page_store->page_bytes) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u ||
	    direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvpc_snap_copy(
	    cache->page_store, direction, view.key_device_address,
	    host, view.key_block_stride_bytes);
	if (status == SPARK_STATUS_OK) {
		status = kvpc_snap_copy(
		    cache->page_store, direction, view.value_device_address,
		    host + view.key_block_stride_bytes, view.value_block_stride_bytes);
	}
	SPARK_RETURN(status);
}

static SparkStatus kvpc_write_state(
    SparkKvPageCache *cache,
    uint32_t logical_page_index,
    const uint8_t *host)
{
	const SparkKvCacheBlock *block = &cache->kv_cache_arena->blocks[logical_page_index];
	uint32_t demotions = 0u;
	for (;;) {
		SparkStatus status = SparkKvPageStoreWriteback(
		    cache->state_store, logical_page_index, block->resident_slot_index,
		    block->generation, (uintptr_t)host, cache->state_store->page_bytes, 0u, 0u);
		if (status == SPARK_STATUS_OK) {
			SparkPcacheSpillStates(cache);
			return SPARK_STATUS_OK;
		}
		if (status == SPARK_STATUS_BUSY) {
			status = SparkKvPageStoreWaitForTransfers(cache->state_store);
		} else if (status == SPARK_STATUS_CAPACITY_EXCEEDED &&
		           demotions < SPARK_KV_PAGE_CACHE_DEMOTE_WINDOW) {
			demotions++;
			status = SparkPcacheDemoteState(cache, &logical_page_index, 1u);
		} else {
			SPARK_RETURN(status);
		}
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
}

static void kvpc_snap_key(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    uint32_t file_kind,
    SparkKvSnapshotKey *key)
{
	memset(key, 0, sizeof(*key));
	memcpy(key->layout_sha256, cache->snapshot->layout_sha256, sizeof(key->layout_sha256));
	memcpy(key->identity_sha256, identity->sha256, sizeof(key->identity_sha256));
	key->token_count = token_count;
	key->file_kind = file_kind;
}

static void kvpc_entry_key(
    const SparkKvPageCache *cache,
    uint32_t entry_index,
    uint32_t file_kind,
    SparkKvSnapshotKey *key)
{
	kvpc_snap_key(
	    cache, &cache->entries[entry_index].identity,
	    cache->entries[entry_index].token_count, file_kind, key);
}

static void kvpc_parent_key(
    const SparkKvPageCache *cache,
    uint32_t entry_index,
    SparkKvSnapshotKey *key)
{
	uint32_t parent = cache->entries[entry_index].parent_entry_index;
	if (parent == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		memset(key, 0, sizeof(*key));
	} else {
		kvpc_entry_key(cache, parent, SPARK_KV_SNAPSHOT_FILE_PAGES, key);
	}
}

static void kvpc_forget_saved_state(SparkKvPageCache *cache, uint32_t entry_index)
{
	SparkKvSnapshotKey key;
	if (cache->snapshot == 0 ||
	    (cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE) == 0u) {
		return;
	}
	kvpc_entry_key(cache, entry_index, SPARK_KV_SNAPSHOT_FILE_STATE, &key);
	(void)SparkKvSnapshotRemove(cache->snapshot->store, &key);
	cache->entries[entry_index].flags &= ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE;
}

static uint32_t kvpc_entry_unsaved(const SparkKvPageCache *cache, uint32_t entry_index)
{
	uint32_t flags = cache->entries[entry_index].flags;
	if ((flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u) {
		return 0u;
	}
	if ((flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) == 0u) {
		return 1u;
	}
	if (cache->state_store == 0 || kvpc_state_unsaved(cache, entry_index) == 0u) {
		return 0u;
	}
	return kvpc_state_wanted(cache, entry_index) != 0u ? 1u : 0u;
}

static void kvpc_save_log(SparkKvPageCache *cache, SparkStatus status, uint32_t terminal)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	uint32_t tokens = terminal < cache->entry_capacity ? cache->entries[terminal].token_count : 0u;
	snapshot->save_failure_count++;
	if (status != snapshot->last_save_status) {
		fprintf(
		    stderr,
		    "KV-SNAPSHOT save status=%" PRId32 " tokens=%" PRIu32 " failures=%" PRIu64 "\n",
		    (int32_t)status, tokens, snapshot->save_failure_count);
	}
	snapshot->last_save_status = status;
}

static uint32_t kvpc_save_pending(const SparkKvPageCacheSnapshot *snapshot, uint32_t terminal)
{
	uint32_t index;
	for (index = 0u; index < snapshot->pending_count; index++) {
		uint32_t pos = (snapshot->pending_head + index) % snapshot->pending_capacity;
		if (snapshot->pending_terminals[pos] == terminal) {
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus kvpc_save_push(SparkKvPageCache *cache, uint32_t terminal)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	uint32_t slot;
	if (snapshot->pending_count == snapshot->pending_capacity) {
		snapshot->save_skipped_count++;
		if (snapshot->full_logged == 0u) {
			fprintf(
			    stderr,
			    "KV-SNAPSHOT save queue full pending=%" PRIu32 " skipped=%" PRIu64 "\n",
			    snapshot->pending_count, snapshot->save_skipped_count);
		}
		snapshot->full_logged = 1u;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	kvpc_ref(cache, terminal);
	slot = (snapshot->pending_head + snapshot->pending_count) % snapshot->pending_capacity;
	snapshot->pending_terminals[slot] = terminal;
	snapshot->pending_count++;
	snapshot->save_mark_count++;
	return SPARK_STATUS_OK;
}

static void kvpc_save_pop(SparkKvPageCache *cache)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	uint32_t terminal = snapshot->pending_terminals[snapshot->pending_head];
	snapshot->pending_head = (snapshot->pending_head + 1u) % snapshot->pending_capacity;
	snapshot->pending_count--;
	snapshot->head_start_ns = 0u;
	snapshot->head_saved_pages = 0u;
	snapshot->full_logged = 0u;
	kvpc_deref(cache, terminal);
}

static uint32_t kvpc_save_target(const SparkKvPageCache *cache, uint32_t entry_index)
{
	while (entry_index < cache->entry_capacity) {
		uint32_t stateless =
		    (cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) != 0u &&
		    cache->state_store != 0;
		if (kvpc_reused(cache, entry_index) != 0u && stateless == 0u) {
			return entry_index;
		}
		entry_index = cache->entries[entry_index].parent_entry_index;
	}
	return SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static void kvpc_mark_save(SparkKvPageCache *cache, uint32_t resident_sequence_slot)
{
	uint32_t terminal = cache->sequences[resident_sequence_slot].terminal_entry_index;
	if (cache->snapshot == 0 || terminal == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return;
	}
	if (terminal >= cache->entry_capacity) {
		kvpc_save_log(cache, SPARK_STATUS_INTERNAL_ERROR, terminal);
		return;
	}
	terminal = kvpc_save_target(cache, terminal);
	if (terminal == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return;
	}
	if (cache->state_store != 0 && kvpc_state_unsaved(cache, terminal) != 0u) {
		cache->entries[terminal].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
	}
	if (kvpc_entry_unsaved(cache, terminal) == 0u ||
	    kvpc_save_pending(cache->snapshot, terminal) != 0u) {
		return;
	}
	(void)kvpc_save_push(cache, terminal);
}

void SparkPcachePersistCkpt(SparkKvPageCache *cache, uint32_t resident_sequence_slot)
{
	uint32_t terminal;
	if (kvpc_valid(cache) == 0u || cache->state_store == 0 || cache->snapshot == 0) {
		return;
	}
	if (resident_sequence_slot >= cache->sequence_capacity) {
		return;
	}
	terminal = cache->sequences[resident_sequence_slot].terminal_entry_index;
	if (terminal >= cache->entry_capacity || kvpc_reused(cache, terminal) == 0u) {
		return;
	}
	if (kvpc_state_anchor(cache, terminal) != 0u || kvpc_state_unsaved(cache, terminal) == 0u) {
		return;
	}
	cache->entries[terminal].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
	cache->checkpoint_persist_count++;
	if (kvpc_save_pending(cache->snapshot, terminal) == 0u &&
	    kvpc_save_eligible(cache, terminal) != 0u) {
		(void)kvpc_save_push(cache, terminal);
	}
}

SparkStatus SparkPcachePromoteState(SparkKvPageCache *cache, uint32_t logical_page_index)
{
	SparkKvPageCacheEntry *entry;
	SparkStatus status;
	uint32_t entry_index;
	if (kvpc_valid(cache) == 0u || cache->state_store == 0 ||
	    logical_page_index >= cache->kv_cache_arena->logical_block_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	entry_index = cache->entry_indices_by_logical_page[logical_page_index];
	if (entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX || entry_index >= cache->entry_capacity) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	entry = &cache->entries[entry_index];
	if ((entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u ||
	    (entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) == 0u) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	entry->flags &= ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS;
	cache->state_promoted_count++;
	status = kvpc_retain_states(cache, entry_index);
	if (status != SPARK_STATUS_OK || cache->snapshot == 0) {
		SPARK_RETURN(status);
	}
	if (kvpc_reused(cache, entry_index) != 0u && kvpc_entry_unsaved(cache, entry_index) != 0u &&
	    kvpc_save_pending(cache->snapshot, entry_index) == 0u) {
		status = kvpc_save_push(cache, entry_index);
	}
	return status == SPARK_STATUS_BUSY ? SPARK_STATUS_OK : status;
}

static SparkStatus kvpc_save_check(const SparkKvPageCache *cache, uint32_t entry_index)
{
	const SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	uint32_t index = entry_index;
	while (index != SPARK_KV_PAGE_CACHE_NO_INDEX && index < cache->entry_capacity) {
		if ((cache->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) != 0u) {
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		}
		index = cache->entries[index].parent_entry_index;
	}
	if (entry->page_count == 0u || entry->page_count > cache->snapshot->page_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_save_eligible(const SparkKvPageCache *cache, uint32_t entry_index)
{
	const SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	uint32_t index = entry_index;
	while (index != SPARK_KV_PAGE_CACHE_NO_INDEX && index < cache->entry_capacity) {
		if ((cache->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) != 0u) {
			return 0u;
		}
		index = cache->entries[index].parent_entry_index;
	}
	return (entry->page_count != 0u && entry->page_count <= cache->snapshot->page_capacity)
	    ? 1u : 0u;
}

static uint32_t kvpc_save_order_after(
    const SparkKvPageCacheSaveOrder *left,
    const SparkKvPageCacheSaveOrder *right)
{
	if (left->last_used_epoch != right->last_used_epoch) {
		return left->last_used_epoch < right->last_used_epoch ? 1u : 0u;
	}
	return left->entry_index > right->entry_index ? 1u : 0u;
}

static void kvpc_save_order_sift(
    SparkKvPageCacheSaveOrder *order,
    uint32_t root,
    uint32_t count)
{
	for (;;) {
		uint32_t child = root * 2u + 1u;
		uint32_t pick = root;
		if (child < count && kvpc_save_order_after(&order[child], &order[pick]) != 0u) {
			pick = child;
		}
		if (child + 1u < count &&
		    kvpc_save_order_after(&order[child + 1u], &order[pick]) != 0u) {
			pick = child + 1u;
		}
		if (pick == root) {
			return;
		}
		SparkKvPageCacheSaveOrder swap = order[root];
		order[root] = order[pick];
		order[pick] = swap;
		root = pick;
	}
}

static void kvpc_sort_save_order(SparkKvPageCacheSaveOrder *order, uint32_t count)
{
	uint32_t idx;
	if (count <= 1u) {
		return;
	}
	for (idx = count / 2u; idx > 0u; idx--) {
		kvpc_save_order_sift(order, idx - 1u, count);
	}
	for (idx = count - 1u; idx > 0u; idx--) {
		SparkKvPageCacheSaveOrder swap = order[0];
		order[0] = order[idx];
		order[idx] = swap;
		kvpc_save_order_sift(order, 0u, idx);
	}
}

static uint32_t kvpc_parked_save_ok(const SparkKvPageCache *cache, uint32_t entry_index)
{
	if (entry_index >= cache->entry_capacity || kvpc_reused(cache, entry_index) == 0u) {
		return 0u;
	}
	if (kvpc_entry_unsaved(cache, entry_index) == 0u) {
		return 0u;
	}
	if ((cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) != 0u &&
	    cache->state_store != 0) {
		return 0u;
	}
	if (kvpc_save_pending(cache->snapshot, entry_index) != 0u ||
	    cache->snapshot->pending_count == cache->snapshot->pending_capacity) {
		return 0u;
	}
	return kvpc_save_eligible(cache, entry_index);
}

uint32_t SparkPcacheSaveParked(SparkKvPageCache *cache, uint32_t logical_page_index)
{
	uint32_t entry_index;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 ||
	    logical_page_index >= cache->kv_cache_arena->logical_block_count) {
		return 0u;
	}
	entry_index = cache->entry_indices_by_logical_page[logical_page_index];
	if (kvpc_parked_save_ok(cache, entry_index) == 0u ||
	    kvpc_save_push(cache, entry_index) != SPARK_STATUS_OK) {
		return 0u;
	}
	cache->snapshot->park_save_queued_count++;
	return 1u;
}

void SparkPcachePersistStates(SparkKvPageCache *cache)
{
	uint32_t entry;
	if (kvpc_valid(cache) == 0u || cache->state_store == 0) {
		return;
	}
	for (entry = 0u; entry < cache->entry_capacity; entry++) {
		if (kvpc_state_unsaved(cache, entry) != 0u) {
			cache->entries[entry].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
		}
	}
}

static uint32_t kvpc_mark_spec_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheMarkSpec *spec)
{
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 || spec == 0) {
		return 0u;
	}
	if (spec->order == 0 || spec->order_capacity < cache->entry_capacity) {
		return 0u;
	}
	return (spec->marked_out != 0 && spec->deferred_out != 0 && spec->ineligible_out != 0)
	    ? 1u : 0u;
}

static uint32_t kvpc_collect_unsaved(
    const SparkKvPageCache *cache,
    SparkKvPageCacheSaveOrder *order,
    uint32_t *ineligible_out)
{
	uint32_t entry;
	uint32_t count = 0u;
	uint32_t ineligible = 0u;
	for (entry = 0u; entry < cache->entry_capacity; entry++) {
		if (kvpc_entry_unsaved(cache, entry) == 0u ||
		    kvpc_save_pending(cache->snapshot, entry) != 0u) {
			continue;
		}
		if (kvpc_save_eligible(cache, entry) == 0u) {
			ineligible++;
			continue;
		}
		order[count].last_used_epoch = cache->entries[entry].last_used_epoch;
		order[count].entry_index = entry;
		count++;
	}
	*ineligible_out = ineligible;
	return count;
}

SparkStatus SparkPcacheMarkUnsaved(
    SparkKvPageCache *cache,
    const SparkKvPageCacheMarkSpec *spec)
{
	uint32_t count;
	uint32_t index;
	uint32_t marked = 0u;
	uint32_t deferred = 0u;
	uint32_t ineligible = 0u;
	if (kvpc_mark_spec_ok(cache, spec) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	count = kvpc_collect_unsaved(cache, spec->order, &ineligible);
	kvpc_sort_save_order(spec->order, count);
	for (index = 0u; index < count; index++) {
		uint32_t entry = spec->order[index].entry_index;
		SparkStatus status;
		if (kvpc_save_pending(cache->snapshot, entry) != 0u ||
		    kvpc_entry_unsaved(cache, entry) == 0u) {
			continue;
		}
		if (cache->snapshot->pending_count == cache->snapshot->pending_capacity) {
			deferred += count - index;
			break;
		}
		status = kvpc_save_push(cache, entry);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		marked++;
	}
	*spec->marked_out = marked;
	*spec->deferred_out = deferred;
	*spec->ineligible_out = ineligible;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheCountUnsaved(
    const SparkKvPageCache *cache,
    uint32_t *unsaved_out,
    uint32_t *ineligible_out)
{
	uint32_t entry;
	uint32_t unsaved = 0u;
	uint32_t ineligible = 0u;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 ||
	    unsaved_out == 0 || ineligible_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (entry = 0u; entry < cache->entry_capacity; entry++) {
		if (kvpc_entry_unsaved(cache, entry) == 0u) {
			continue;
		}
		if (kvpc_save_eligible(cache, entry) != 0u) {
			unsaved++;
		} else {
			ineligible++;
		}
	}
	*unsaved_out = unsaved;
	*ineligible_out = ineligible;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_save_source(SparkKvPageCache *cache, SparkKvPageCacheSaveWork *work)
{
	SparkKvCacheBlockView view;
	SparkStatus status = SparkKvCacheArenaResolveBlock(
	    cache->kv_cache_arena, work->logical_page_index, &view);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (view.key_block_stride_bytes + view.value_block_stride_bytes !=
	    cache->page_store->page_bytes) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	work->generation = view.generation;
	if ((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u) {
		status = SparkKvCacheArenaPinResidentBlock(
		    cache->kv_cache_arena, work->logical_page_index);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		work->pinned = 1u;
		work->source = SPARK_KV_PAGE_CACHE_SAVE_DEVICE;
		work->key_device_address = view.key_device_address;
		work->key_bytes = view.key_block_stride_bytes;
		work->value_device_address = view.value_device_address;
		work->value_bytes = view.value_block_stride_bytes;
		return SPARK_STATUS_OK;
	}
	if ((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) == 0u) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	work->source = SPARK_KV_PAGE_CACHE_SAVE_BACKING;
	return SPARK_STATUS_OK;
}

static void kvpc_save_drop_head(SparkKvPageCache *cache, SparkStatus status)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	kvpc_save_log(cache, status, snapshot->pending_terminals[snapshot->pending_head]);
	kvpc_save_pop(cache);
}

static uint32_t kvpc_page_save_missing(SparkKvPageCache *cache, uint32_t index)
{
	SparkKvSnapshotKey key;
	if ((cache->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) == 0u) {
		return 1u;
	}
	kvpc_entry_key(cache, index, SPARK_KV_SNAPSHOT_FILE_PAGES, &key);
	if (SparkKvSnapshotContains(cache->snapshot->store, &key) == 0u) {
		cache->entries[index].flags &= ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED;
		return 1u;
	}
	return 0u;
}

static uint32_t kvpc_save_unsaved_entry(
    SparkKvPageCache *cache,
    uint32_t terminal,
    uint32_t *file_kind)
{
	uint32_t index = terminal;
	uint32_t topmost = SPARK_KV_PAGE_CACHE_NO_INDEX;
	*file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
	while (index != SPARK_KV_PAGE_CACHE_NO_INDEX && index < cache->entry_capacity) {
		uint32_t page_missing = kvpc_page_save_missing(cache, index);
		uint32_t state_missing = 0u;
		if (cache->state_store != 0 && kvpc_state_unsaved(cache, index) != 0u &&
		    kvpc_state_wanted(cache, index) != 0u) {
			state_missing = 1u;
		}
		if (page_missing == 0u && state_missing == 0u) {
			break;
		}
		topmost = index;
		*file_kind = page_missing != 0u ? SPARK_KV_SNAPSHOT_FILE_PAGES : SPARK_KV_SNAPSHOT_FILE_STATE;
		index = cache->entries[index].parent_entry_index;
	}
	return topmost;
}

static uint32_t kvpc_saved_flag(uint32_t file_kind)
{
	return file_kind == SPARK_KV_SNAPSHOT_FILE_STATE
	    ? SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE
	    : SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED;
}

static SparkStatus kvpc_save_begin(
    SparkKvPageCache *cache,
    uint32_t entry_index,
    uint32_t file_kind,
    SparkKvPageCacheSaveWork *work)
{
	uint32_t kind = file_kind == SPARK_KV_SNAPSHOT_FILE_STATE
	    ? SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_STATE
	    : SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_PAGES;
	uint64_t bytes = file_kind == SPARK_KV_SNAPSHOT_FILE_STATE
	    ? cache->state_store->page_bytes
	    : cache->page_store->page_bytes;
	SparkKvSnapshotKey key;
	SparkKvSnapshotKey parent;
	kvpc_entry_key(cache, entry_index, file_kind, &key);
	kvpc_parent_key(cache, entry_index, &parent);
	return SparkKvSnapshotWriteBegin(
	    cache->snapshot->store, &key, &parent, &kind, &bytes,
	    1u, cache->entries[entry_index].used_seconds, &work->ticket);
}

static void kvpc_resave(
    SparkKvPageCache *cache,
    uint32_t entry_index,
    uint32_t file_kind,
    SparkStatus status)
{
	cache->entries[entry_index].flags &= ~kvpc_saved_flag(file_kind);
	kvpc_save_log(cache, status, entry_index);
	if (status != SPARK_STATUS_IO_ERROR ||
	    kvpc_save_pending(cache->snapshot, entry_index) != 0u ||
	    kvpc_save_eligible(cache, entry_index) == 0u) {
		return;
	}
	if (kvpc_save_push(cache, entry_index) == SPARK_STATUS_OK) {
		cache->snapshot->write_resaved_count++;
	}
}

static void kvpc_recheck_all_saved(SparkKvPageCache *cache)
{
	static const uint32_t kinds[2] = {
	    SPARK_KV_SNAPSHOT_FILE_PAGES,
	    SPARK_KV_SNAPSHOT_FILE_STATE,
	};
	uint32_t entry;
	for (entry = 0u; entry < cache->entry_capacity; entry++) {
		uint32_t kind;
		if ((cache->entries[entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u) {
			continue;
		}
		for (kind = 0u; kind < 2u; kind++) {
			SparkKvSnapshotKey key;
			if ((cache->entries[entry].flags & kvpc_saved_flag(kinds[kind])) == 0u) {
				continue;
			}
			kvpc_entry_key(cache, entry, kinds[kind], &key);
			if (SparkKvSnapshotContains(cache->snapshot->store, &key) == 0u) {
				kvpc_resave(cache, entry, kinds[kind], SPARK_STATUS_IO_ERROR);
			}
		}
	}
}

static void kvpc_take_failed_writes(SparkKvPageCache *cache)
{
	SparkKvSnapshotKey keys[SPARK_KV_PAGE_CACHE_FAILED_WRITE_BATCH];
	SparkStatus statuses[SPARK_KV_PAGE_CACHE_FAILED_WRITE_BATCH];
	uint32_t count;
	uint32_t lost = 0u;
	do {
		uint32_t batch_lost = 0u;
		uint32_t index;
		count = SparkKvSnapshotTakeFailedWrites(
		    cache->snapshot->store, keys, statuses,
		    SPARK_KV_PAGE_CACHE_FAILED_WRITE_BATCH, &batch_lost);
		lost += batch_lost;
		for (index = 0u; index < count; index++) {
			const SparkModelDriverCacheIdentity *id =
			    (const SparkModelDriverCacheIdentity *)(const void *)keys[index].identity_sha256;
			uint32_t entry = kvpc_find_const(cache, id, keys[index].token_count);
			cache->snapshot->write_failed_count++;
			if (entry < cache->entry_capacity &&
			    (cache->entries[entry].flags & kvpc_saved_flag(keys[index].file_kind)) != 0u) {
				kvpc_resave(cache, entry, keys[index].file_kind, statuses[index]);
			}
		}
	} while (count == SPARK_KV_PAGE_CACHE_FAILED_WRITE_BATCH);
	if (lost == 0u) {
		return;
	}
	fprintf(
	    stderr,
	    "KV-SNAPSHOT %" PRIu32 " failed writes overflowed the store's list"
	    "; every saved entry is checked against the store\n",
	    lost);
	cache->snapshot->write_failed_count += lost;
	kvpc_recheck_all_saved(cache);
}

static SparkStatus kvpc_bind_save_work(
    SparkKvPageCache *cache,
    uint32_t terminal,
    uint32_t entry_index,
    uint32_t file_kind,
    SparkKvPageCacheSaveWork *work)
{
	SparkStatus status;
	work->terminal_entry_index = terminal;
	work->entry_index = entry_index;
	work->logical_page_index = cache->entries[entry_index].logical_page_index;
	work->file_kind = file_kind;
	if (file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		work->generation = cache->kv_cache_arena->blocks[work->logical_page_index].generation;
		work->state = (uint8_t *)work->ticket.segments[0].data;
		status = SPARK_STATUS_OK;
	} else {
		status = kvpc_save_source(cache, work);
		work->page = (uint8_t *)work->ticket.segments[0].data;
	}
	if (status != SPARK_STATUS_OK) {
		SparkKvSnapshotWriteCancel(cache->snapshot->store, &work->ticket);
		kvpc_save_drop_head(cache, status);
		return status;
	}
	if (cache->write_meter != 0) {
		SparkKvWriteMeterRecord(cache->write_meter, work->ticket.file_bytes, SparkMonotonicNs());
	}
	cache->snapshot->in_flight = 1u;
	cache->snapshot->in_flight_entry = entry_index;
	return SPARK_STATUS_OK;
}

static void kvpc_finish_save_head(SparkKvPageCache *cache)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	if (snapshot->head_saved_pages != 0u) {
		snapshot->save_count++;
		snapshot->save_ns += SparkMonotonicNs() - snapshot->head_start_ns;
	}
	kvpc_save_pop(cache);
}

static SparkStatus kvpc_save_try_head(
    SparkKvPageCache *cache,
    SparkKvPageCacheSaveWork *work)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	uint32_t terminal = snapshot->pending_terminals[snapshot->pending_head];
	uint32_t file_kind;
	uint32_t entry_index;
	SparkStatus status;
	if (snapshot->head_start_ns == 0u) {
		snapshot->head_start_ns = SparkMonotonicNs();
		snapshot->head_saved_pages = 0u;
	}
	entry_index = kvpc_save_unsaved_entry(cache, terminal, &file_kind);
	if (entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_finish_save_head(cache);
		return SPARK_STATUS_PENDING;
	}
	status = kvpc_save_check(cache, entry_index);
	if (status != SPARK_STATUS_OK) {
		kvpc_save_drop_head(cache, status);
		return SPARK_STATUS_PENDING;
	}
	memset(work, 0, sizeof(*work));
	status = kvpc_save_begin(cache, entry_index, file_kind, work);
	if (status == SPARK_STATUS_DUPLICATE) {
		cache->entries[entry_index].flags |= kvpc_saved_flag(file_kind);
		return SPARK_STATUS_PENDING;
	}
	if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) {
		snapshot->save_deferred_count++;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (status != SPARK_STATUS_OK) {
		kvpc_save_drop_head(cache, status);
		return SPARK_STATUS_PENDING;
	}
	return kvpc_bind_save_work(cache, terminal, entry_index, file_kind, work) == SPARK_STATUS_OK
	    ? SPARK_STATUS_OK : SPARK_STATUS_PENDING;
}

SparkStatus SparkPcacheSaveTake(SparkKvPageCache *cache, SparkKvPageCacheSaveWork *work)
{
	SparkKvPageCacheSnapshot *snapshot;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 || work == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	snapshot = cache->snapshot;
	if (snapshot->in_flight != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	kvpc_take_failed_writes(cache);
	while (snapshot->pending_count != 0u) {
		SparkStatus status = kvpc_save_try_head(cache, work);
		if (status != SPARK_STATUS_PENDING) {
			return status;
		}
	}
	return SPARK_STATUS_NOT_FOUND;
}

SparkStatus SparkPcacheSaveFinish(
    SparkKvPageCache *cache,
    SparkKvPageCacheSaveWork *work,
    SparkStatus copy_status)
{
	SparkKvPageCacheSnapshot *snapshot;
	SparkStatus status = SPARK_STATUS_OK;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 || work == 0 ||
	    cache->snapshot->in_flight == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	snapshot = cache->snapshot;
	if (work->pinned != 0u) {
		status = SparkKvCacheArenaUnpinResidentBlock(
		    cache->kv_cache_arena, work->logical_page_index);
	}
	work->pinned = 0u;
	if (status == SPARK_STATUS_OK) {
		status = copy_status;
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkKvSnapshotWriteCommit(snapshot->store, &work->ticket);
	} else {
		SparkKvSnapshotWriteCancel(snapshot->store, &work->ticket);
	}
	snapshot->in_flight = 0u;
	if (status != SPARK_STATUS_OK) {
		if (snapshot->pending_count != 0u &&
		    snapshot->pending_terminals[snapshot->pending_head] == work->terminal_entry_index) {
			kvpc_save_drop_head(cache, status);
		} else {
			kvpc_save_log(cache, status, work->terminal_entry_index);
		}
		SPARK_RETURN(status);
	}
	cache->entries[work->entry_index].flags |= kvpc_saved_flag(work->file_kind);
	snapshot->save_page_count++;
	snapshot->head_saved_pages++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_read_backing(
    SparkKvPageStore *store,
    uint32_t logical_page_index,
    uint64_t generation,
    uint8_t *host)
{
	SparkStatus status = SparkKvPageStoreReadback(
	    store, logical_page_index, generation, (uintptr_t)host, store->page_bytes);
	while (status == SPARK_STATUS_BUSY) {
		status = SparkKvPageStoreWaitForTransfers(store);
		if (status == SPARK_STATUS_OK) {
			status = SparkKvPageStoreReadback(
			    store, logical_page_index, generation, (uintptr_t)host, store->page_bytes);
		}
	}
	SPARK_RETURN(status);
}

static uint32_t kvpc_save_copy_args_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSaveWork *work)
{
	if (kvpc_valid(cache) == 0u || work == 0) {
		return 0u;
	}
	if (work->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		return (work->state != 0 && cache->state_store != 0) ? 1u : 0u;
	}
	return (work->page != 0 && cache->page_store != 0) ? 1u : 0u;
}

SparkStatus SparkPcacheSaveCopy(SparkKvPageCache *cache, SparkKvPageCacheSaveWork *work)
{
	SparkStatus status;
	if (kvpc_save_copy_args_ok(cache, work) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (work->file_kind == SPARK_KV_SNAPSHOT_FILE_STATE) {
		return kvpc_read_backing(
		    cache->state_store, work->logical_page_index, work->generation, work->state);
	}
	if (work->source == SPARK_KV_PAGE_CACHE_SAVE_DEVICE) {
		status = kvpc_snap_copy(
		    cache->page_store, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,
		    work->key_device_address, work->page, work->key_bytes);
		if (status == SPARK_STATUS_OK) {
			status = kvpc_snap_copy(
			    cache->page_store, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,
			    work->value_device_address, work->page + work->key_bytes, work->value_bytes);
		}
	} else {
		status = kvpc_read_backing(
		    cache->page_store, work->logical_page_index, work->generation, work->page);
	}
	SPARK_RETURN(status);
}
