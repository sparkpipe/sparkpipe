#pragma once

#include "kv_page_cache_snap.h"

SparkStatus SparkPcacheDrainSaves(SparkKvPageCache *cache)
{
	SparkKvPageCacheSaveWork work;
	for (;;) {
		SparkStatus status = SparkPcacheSaveTake(cache, &work);
		if (status == SPARK_STATUS_NOT_FOUND) {
			return SPARK_STATUS_OK;
		}
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		(void)SparkPcacheSaveFinish(cache, &work, SparkPcacheSaveCopy(cache, &work));
	}
}

uint32_t SparkPcacheSavePending(const SparkKvPageCache *cache)
{
	return (cache != 0 && cache->snapshot != 0) ? cache->snapshot->pending_count : 0u;
}

void SparkPcacheCancelSaves(SparkKvPageCache *cache)
{
	uint32_t count;
	if (cache == 0 || cache->snapshot == 0 || cache->snapshot->in_flight != 0u) {
		return;
	}
	count = cache->snapshot->pending_count;
	while (cache->snapshot->pending_count != 0u) {
		kvpc_save_pop(cache);
	}
	cache->snapshot->save_cancelled_count += count;
}

static void kvpc_mark_chain_persist_state(SparkKvPageCache *cache, uint32_t entry)
{
	uint32_t index = entry;
	if (cache->state_store == 0) {
		return;
	}
	while (index != SPARK_KV_PAGE_CACHE_NO_INDEX && index < cache->entry_capacity) {
		if (kvpc_state_unsaved(cache, index) != 0u) {
			cache->entries[index].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
		}
		index = cache->entries[index].parent_entry_index;
	}
}

SparkStatus SparkPcacheSavePrefix(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	uint32_t entry;
	uint32_t index;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 || identity == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	entry = kvpc_find_const(cache, identity, token_count);
	if (entry == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	kvpc_mark_chain_persist_state(cache, entry);
	for (index = entry;
	     index != SPARK_KV_PAGE_CACHE_NO_INDEX && index < cache->entry_capacity;
	     index = cache->entries[index].parent_entry_index) {
		SparkStatus status;
		if (kvpc_entry_unsaved(cache, index) == 0u ||
		    kvpc_save_pending(cache->snapshot, index) != 0u) {
			continue;
		}
		status = kvpc_save_push(cache, index);
		if (status == SPARK_STATUS_OK) {
			status = SparkPcacheDrainSaves(cache);
		}
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	return SparkPcacheDrainSaves(cache);
}

static SparkStatus kvpc_validate_chain(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSnapshotLink *links,
    uint32_t page_count,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	uint32_t index;
	uint32_t block = cache->kv_cache_arena->block_token_count;
	if (page_count == 0u || links[page_count - 1u].token_count != token_count) {
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if (memcmp(&links[page_count - 1u].identity, identity, sizeof(*identity)) != 0) {
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	for (index = 0u; index < page_count; index++) {
		uint32_t low = index * block;
		uint32_t high = (index + 1u) * block;
		if (links[index].reserved0 != 0u ||
		    links[index].token_count <= low || links[index].token_count > high) {
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		if (index + 1u < page_count && links[index].token_count != high) {
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
	}
	return SPARK_STATUS_OK;
}

typedef struct KvPcImportSpec {
	const SparkKvPageCacheSnapshotLink *link;
	uint32_t parent;
	uint32_t page_count;
	const uint8_t *payload;
	const uint8_t *state;
} KvPcImportSpec;

static void kvpc_abort_import_page(SparkKvPageCache *cache, uint32_t entry_index, uint32_t page)
{
	if (page != SPARK_KV_CACHE_NO_BLOCK) {
		if (cache->kv_cache_arena->blocks[page].reference_count != 0u) {
			(void)SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, page);
		}
		(void)SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, page);
	}
	cache->entries[entry_index].free_next = cache->free_entry_head;
	cache->free_entry_head = entry_index;
}

static SparkStatus kvpc_stage_import_block(
    SparkKvPageCache *cache,
    const KvPcImportSpec *spec,
    uint32_t *page_out)
{
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	SparkStatus status = kvpc_acq_page(cache, &page);
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, page);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvpc_mark_resident(cache, page);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvpc_snap_page(
		    cache, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE, page, (uint8_t *)spec->payload);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaMarkBlockDirty(cache->kv_cache_arena, page);
	}
	if (status == SPARK_STATUS_OK && spec->state != 0) {
		status = kvpc_write_state(cache, page, spec->state);
	}
	if (status == SPARK_STATUS_OK &&
	    cache->entry_indices_by_logical_page[page] != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	*page_out = page;
	return status;
}

static SparkStatus kvpc_import_page(
    SparkKvPageCache *cache,
    const KvPcImportSpec *spec,
    uint32_t *entry_index_out)
{
	SparkKvPageCacheEntry *entry;
	uint32_t entry_index;
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	uint32_t bucket;
	SparkStatus status = kvpc_acquire_entry(cache, &entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvpc_stage_import_block(cache, spec, &page);
	if (status != SPARK_STATUS_OK) {
		kvpc_abort_import_page(cache, entry_index, page);
		SPARK_RETURN(status);
	}
	entry = &cache->entries[entry_index];
	entry->flags = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID |
	    ((spec->state == 0 && cache->state_store != 0)
	         ? SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS : 0u);
	entry->token_count = spec->link->token_count;
	entry->page_count = spec->page_count;
	entry->parent_entry_index = spec->parent;
	entry->logical_page_index = page;
	entry->reference_count = 1u;
	entry->identity = spec->link->identity;
	cache->entry_indices_by_logical_page[page] = entry_index;
	cache->epoch++;
	entry->last_used_epoch = cache->epoch;
	entry->used_seconds = kvpc_wall_sec();
	bucket = kvpc_bucket(cache, &entry->identity, entry->token_count);
	entry->hash_next = cache->hash_bucket_heads[bucket];
	cache->hash_bucket_heads[bucket] = entry_index;
	cache->published_page_count++;
	*entry_index_out = entry_index;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_restore_outcome(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    SparkStatus status,
    SparkKvPageCacheRestoreJob *job)
{
	if (status == SPARK_STATUS_OK || status == SPARK_STATUS_NOT_FOUND ||
	    status == SPARK_STATUS_HASH_MISMATCH) {
		return status;
	}
	if (status == SPARK_STATUS_CAPACITY_EXCEEDED) {
		return SPARK_STATUS_NOT_FOUND;
	}
	(void)SparkKvSnapshotRemove(store, key);
	if (status != SPARK_STATUS_IO_ERROR) {
		return SPARK_STATUS_HASH_MISMATCH;
	}
	job->read_errors++;
	return SPARK_STATUS_NOT_FOUND;
}

static uint32_t kvpc_restore_job_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheRestoreJob *job)
{
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 ||
	    cache->snapshot->store == 0 || job == 0) {
		return 0u;
	}
	if (job->links == 0 || job->page == 0) {
		return 0u;
	}
	return (cache->state_store == 0 || job->state != 0) ? 1u : 0u;
}

SparkStatus SparkPcacheRestoreBegin(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	uint32_t existing;
	if (kvpc_restore_job_ok(cache, job) == 0u || identity == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	job->identity = *identity;
	job->token_count = token_count;
	job->page_count = 0u;
	job->next_page = 0u;
	job->imported_pages = 0u;
	job->read_errors = 0u;
	job->parent = SPARK_KV_PAGE_CACHE_NO_INDEX;
	job->need = SPARK_KV_PAGE_CACHE_RESTORE_DONE;
	job->start_ns = SparkMonotonicNs();
	existing = kvpc_find_const(cache, identity, token_count);
	if (existing != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if ((cache->entries[existing].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) == 0u ||
		    cache->state_store == 0) {
			return SPARK_STATUS_OK;
		}
		kvpc_ref(cache, existing);
		memset(&job->links[0], 0, sizeof(job->links[0]));
		job->links[0].token_count = token_count;
		job->links[0].identity = *identity;
		job->parent = existing;
		job->page_count = 1u;
		job->next_page = 1u;
		job->need = SPARK_KV_PAGE_CACHE_RESTORE_NEED_STATE;
	}
	return SPARK_STATUS_PENDING;
}

static SparkStatus kvpc_adopt_shared_block(
    SparkKvPageCache *cache,
    uint32_t slot,
    uint64_t generation,
    uint32_t *page_out)
{
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	SparkStatus status = SparkKvSharedIndexAcquire(cache->shared_index, slot, generation);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = SparkKvCacheArenaAdoptSharedBlock(cache->kv_cache_arena, slot, &page);
	if (status == SPARK_STATUS_CAPACITY_EXCEEDED &&
	    SparkPcacheEvictUnused(cache) == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaAdoptSharedBlock(cache->kv_cache_arena, slot, &page);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, page);
	}
	if (status == SPARK_STATUS_OK &&
	    cache->entry_indices_by_logical_page[page] != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if (status != SPARK_STATUS_OK) {
		SparkKvSharedIndexRelease(cache->shared_index, slot);
		if (page != SPARK_KV_CACHE_NO_BLOCK) {
			if (cache->kv_cache_arena->blocks[page].reference_count != 0u) {
				(void)SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, page);
			}
			(void)SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, page);
		}
		return status;
	}
	*page_out = page;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_import_shared_page(
    SparkKvPageCache *cache,
    const SparkKvSharedIndexView *view,
    uint32_t slot,
    uint32_t parent,
    uint32_t page_count)
{
	SparkKvPageCacheEntry *entry;
	uint32_t entry_index;
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	uint32_t bucket;
	SparkStatus status = kvpc_acquire_entry(cache, &entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvpc_adopt_shared_block(cache, slot, view->generation, &page);
	if (status != SPARK_STATUS_OK) {
		cache->entries[entry_index].free_next = cache->free_entry_head;
		cache->free_entry_head = entry_index;
		return status;
	}
	cache->shared_generations[page] = view->generation;
	entry = &cache->entries[entry_index];
	entry->flags = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID;
	entry->token_count = view->token_count;
	entry->page_count = page_count;
	entry->parent_entry_index = parent;
	entry->logical_page_index = page;
	entry->reference_count = 1u;
	entry->priority = cache->admission_priority;
	memcpy(entry->identity.sha256, view->identity, sizeof(entry->identity.sha256));
	cache->entry_indices_by_logical_page[page] = entry_index;
	cache->epoch++;
	entry->last_used_epoch = cache->epoch;
	entry->used_seconds = kvpc_wall_sec();
	bucket = kvpc_bucket(cache, &entry->identity, entry->token_count);
	entry->hash_next = cache->hash_bucket_heads[bucket];
	cache->hash_bucket_heads[bucket] = entry_index;
	cache->published_page_count++;
	cache->shared_imported_page_count++;
	kvpc_mark_reused(cache, entry_index);
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_shared_miss(SparkKvPageCache *cache)
{
	cache->shared_import_miss_count++;
	return SPARK_STATUS_NOT_FOUND;
}

static uint32_t kvpc_walk_shared_chain(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	SparkKvSharedIndexView view;
	uint32_t block = cache->kv_cache_arena->block_token_count;
	uint32_t expected = (token_count - 1u) / block + 1u;
	uint32_t depth = 0u;
	uint32_t slot = SparkKvSharedIndexFind(
	    cache->shared_index, identity->sha256, token_count, &view);
	if (slot == SPARK_KV_SHARED_NO_SLOT || expected > cache->shared_chain_capacity) {
		return 0u;
	}
	for (;;) {
		uint32_t child_tokens;
		uint64_t parent_gen;
		cache->shared_chain_slots[depth] = slot;
		cache->shared_chain_generations[depth] = view.generation;
		depth++;
		if (view.parent_slot == SPARK_KV_SHARED_NO_SLOT) {
			break;
		}
		child_tokens = view.token_count;
		parent_gen = view.parent_generation;
		slot = view.parent_slot;
		if (depth == cache->shared_chain_capacity ||
		    SparkKvSharedIndexRead(cache->shared_index, slot, &view) == 0u ||
		    view.generation != parent_gen) {
			return 0u;
		}
		if (view.token_count % block != 0u || view.token_count >= child_tokens ||
		    child_tokens - view.token_count > block) {
			return 0u;
		}
	}
	return (view.token_count <= block && expected == depth) ? depth : 0u;
}

static SparkStatus kvpc_import_shared_level(
    SparkKvPageCache *cache,
    uint32_t depth,
    uint32_t level,
    uint32_t *parent_io)
{
	SparkKvSharedIndexView view;
	SparkModelDriverCacheIdentity link;
	uint32_t slot = cache->shared_chain_slots[level];
	uint32_t existing;
	SparkStatus status;
	if (SparkKvSharedIndexRead(cache->shared_index, slot, &view) == 0u ||
	    view.generation != cache->shared_chain_generations[level]) {
		return SPARK_STATUS_NOT_FOUND;
	}
	memcpy(link.sha256, view.identity, sizeof(link.sha256));
	existing = kvpc_find_const(cache, &link, view.token_count);
	if (existing != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (cache->entries[existing].parent_entry_index != *parent_io) {
			return SPARK_STATUS_NOT_FOUND;
		}
		kvpc_ref(cache, existing);
		if (*parent_io != SPARK_KV_PAGE_CACHE_NO_INDEX) {
			kvpc_deref(cache, *parent_io);
		}
		*parent_io = existing;
		return SPARK_STATUS_OK;
	}
	status = kvpc_import_shared_page(cache, &view, slot, *parent_io, depth - level);
	if (status == SPARK_STATUS_OK) {
		*parent_io = kvpc_find_const(cache, &link, view.token_count);
	}
	return status;
}

SparkStatus SparkPcacheImportShared(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	uint32_t depth;
	uint32_t level;
	uint32_t parent = SPARK_KV_PAGE_CACHE_NO_INDEX;
	SparkStatus status = SPARK_STATUS_OK;
	if (kvpc_valid(cache) == 0u || identity == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cache->shared_index == 0) {
		return SPARK_STATUS_NOT_FOUND;
	}
	if (kvpc_find_const(cache, identity, token_count) != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return SPARK_STATUS_OK;
	}
	depth = kvpc_walk_shared_chain(cache, identity, token_count);
	if (depth == 0u) {
		return kvpc_shared_miss(cache);
	}
	for (level = depth; level > 0u && status == SPARK_STATUS_OK; level--) {
		status = kvpc_import_shared_level(cache, depth, level - 1u, &parent);
	}
	if (parent != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_deref(cache, parent);
	}
	if (status != SPARK_STATUS_OK) {
		return kvpc_shared_miss(cache);
	}
	cache->shared_import_count++;
	return SPARK_STATUS_OK;
}

uint32_t SparkPcacheHasEntry(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	return kvpc_find_const(cache, identity, token_count) != SPARK_KV_PAGE_CACHE_NO_INDEX ? 1u : 0u;
}

uint32_t SparkPcachePrefixReady(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	uint32_t existing = kvpc_find_const(cache, identity, token_count);
	if (existing == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return 0u;
	}
	if ((cache->entries[existing].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) == 0u ||
	    cache->state_store == 0) {
		return 1u;
	}
	return 0u;
}

static void kvpc_probe_store(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    SparkModelDriverCacheProbe *probe)
{
	SparkKvSnapshotKey key;
	uint32_t depth;
	uint32_t state = 0u;
	if (cache->snapshot->store == 0) {
		return;
	}
	kvpc_snap_key(cache, identity, token_count, SPARK_KV_SNAPSHOT_FILE_PAGES, &key);
	for (depth = 0u; depth < cache->snapshot->page_capacity; depth++) {
		SparkKvSnapshotKey parent;
		if (SparkKvSnapshotParent(cache->snapshot->store, &key, &parent) != SPARK_STATUS_OK) {
			return;
		}
		if (state == 0u) {
			SparkKvSnapshotKey state_key = key;
			state_key.file_kind = SPARK_KV_SNAPSHOT_FILE_STATE;
			if (cache->state_store == 0 ||
			    SparkKvSnapshotStored(cache->snapshot->store, &state_key) != 0u) {
				state = key.token_count;
			}
		}
		if (parent.token_count == 0u) {
			probe->saved_token_count = token_count;
			probe->state_token_count = state;
			return;
		}
		key = parent;
	}
}

static uint32_t kvpc_entry_resident(const SparkKvPageCache *cache, uint32_t page)
{
	const SparkKvCacheBlock *block;
	if (page >= cache->kv_cache_arena->logical_block_count) {
		return 0u;
	}
	block = &cache->kv_cache_arena->blocks[page];
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u) {
		return 0u;
	}
	return block->resident_slot_index != SPARK_KV_CACHE_NO_RESIDENT_SLOT ? 1u : 0u;
}

static uint32_t kvpc_entry_page_stored(const SparkKvPageCache *cache, uint32_t index)
{
	SparkKvSnapshotKey key;
	if (cache->snapshot == 0 || cache->snapshot->store == 0 ||
	    (cache->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) == 0u) {
		return 0u;
	}
	kvpc_entry_key(cache, index, SPARK_KV_SNAPSHOT_FILE_PAGES, &key);
	return SparkKvSnapshotStored(cache->snapshot->store, &key);
}

static void kvpc_probe_step(
    const SparkKvPageCache *cache,
    uint32_t index,
    SparkModelDriverCacheProbe *probe,
    uint32_t *saved_io)
{
	const SparkKvPageCacheEntry *entry = &cache->entries[index];
	uint32_t parent_tokens = entry->parent_entry_index < cache->entry_capacity
	    ? cache->entries[entry->parent_entry_index].token_count : 0u;
	if (probe->state_token_count == 0u &&
	    (cache->state_store == 0 || kvpc_holds_state(cache, index) != 0u)) {
		probe->state_token_count = entry->token_count;
	}
	if (probe->read_token_count == 0u && kvpc_reused(cache, index) != 0u) {
		probe->read_token_count = entry->token_count;
	}
	if (kvpc_entry_resident(cache, entry->logical_page_index) != 0u) {
		probe->resident_token_count += entry->token_count - parent_tokens;
	}
	if (kvpc_entry_page_stored(cache, index) == 0u) {
		*saved_io = 0u;
	} else if (*saved_io == 0u) {
		*saved_io = entry->token_count;
	}
}

void SparkPcacheProbePrefix(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    SparkModelDriverCacheProbe *probe)
{
	uint32_t index;
	uint32_t saved = 0u;
	uint32_t visited = 0u;
	if (probe == 0) {
		return;
	}
	memset(probe, 0, sizeof(*probe));
	if (kvpc_valid(cache) == 0u || identity == 0 || token_count == 0u) {
		return;
	}
	index = kvpc_find_const(cache, identity, token_count);
	if (index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (cache->snapshot != 0) {
			kvpc_probe_store(cache, identity, token_count, probe);
		}
		return;
	}
	probe->held_token_count = token_count;
	while (index < cache->entry_capacity && visited <= cache->entry_capacity) {
		visited++;
		kvpc_probe_step(cache, index, probe, &saved);
		index = cache->entries[index].parent_entry_index;
	}
	probe->saved_token_count = saved;
}

static void kvpc_reverse_links(SparkKvPageCacheSnapshotLink *links, uint32_t depth)
{
	uint32_t index;
	for (index = 0u; index < depth / 2u; index++) {
		SparkKvPageCacheSnapshotLink swap = links[index];
		links[index] = links[depth - 1u - index];
		links[depth - 1u - index] = swap;
	}
}

SparkStatus SparkPcacheReadChain(
    const SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job)
{
	SparkKvSnapshotKey key;
	uint32_t depth = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 || cache->snapshot->store == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (job == 0 || job->links == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (job->need == SPARK_KV_PAGE_CACHE_RESTORE_NEED_STATE &&
	    job->parent != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return SPARK_STATUS_OK;
	}
	kvpc_snap_key(cache, &job->identity, job->token_count, SPARK_KV_SNAPSHOT_FILE_PAGES, &key);
	for (;;) {
		SparkKvSnapshotKey parent;
		if (depth >= cache->snapshot->page_capacity) {
			status = SPARK_STATUS_VALIDATION_FAILED;
			break;
		}
		memset(&job->links[depth], 0, sizeof(job->links[depth]));
		job->links[depth].token_count = key.token_count;
		memcpy(
		    job->links[depth].identity.sha256,
		    key.identity_sha256, sizeof(job->links[depth].identity.sha256));
		depth++;
		status = SparkKvSnapshotParent(cache->snapshot->store, &key, &parent);
		if (status != SPARK_STATUS_OK || parent.token_count == 0u) {
			break;
		}
		key = parent;
	}
	kvpc_reverse_links(job->links, depth);
	job->page_count = depth;
	if (status == SPARK_STATUS_OK) {
		status = kvpc_validate_chain(
		    cache, job->links, job->page_count, &job->identity, job->token_count);
	}
	return kvpc_restore_outcome(cache->snapshot->store, &key, status, job);
}

SparkStatus SparkPcacheRestoreStep(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job)
{
	if (kvpc_valid(cache) == 0u || job == 0 || (job->page_count != 0u && job->links == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	while (job->next_page < job->page_count) {
		const SparkKvPageCacheSnapshotLink *link = &job->links[job->next_page];
		uint32_t existing = kvpc_find_const(cache, &link->identity, link->token_count);
		if (existing == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			break;
		}
		if (cache->entries[existing].parent_entry_index != job->parent) {
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		kvpc_ref(cache, existing);
		if (job->parent != SPARK_KV_PAGE_CACHE_NO_INDEX) {
			kvpc_deref(cache, job->parent);
		}
		job->parent = existing;
		job->next_page++;
	}
	if (job->next_page < job->page_count) {
		job->need = SPARK_KV_PAGE_CACHE_RESTORE_NEED_PAGE;
	} else if (job->parent < cache->entry_capacity && cache->state_store != 0 &&
	           (cache->entries[job->parent].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) != 0u) {
		job->need = SPARK_KV_PAGE_CACHE_RESTORE_NEED_STATE;
	} else {
		job->need = SPARK_KV_PAGE_CACHE_RESTORE_DONE;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_read_restore_seg(
    SparkKvSnapshotStore *store,
    const SparkKvSnapshotKey *key,
    uint32_t kind,
    uint8_t *buf,
    uint64_t expected_bytes)
{
	uint64_t bytes = 0u;
	SparkStatus status = SparkKvSnapshotReadSegment(
	    store, key, 0u, kind, buf, expected_bytes, &bytes);
	if (status == SPARK_STATUS_OK && bytes != expected_bytes) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	return status;
}

SparkStatus SparkPcacheRestoreRead(
    const SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job)
{
	const SparkKvPageCacheSnapshotLink *link;
	SparkKvSnapshotKey key;
	uint32_t page_wanted;
	uint32_t state_wanted;
	SparkStatus status = SPARK_STATUS_OK;
	if (kvpc_restore_job_ok(cache, job) == 0u || cache->page_store == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (job->need == SPARK_KV_PAGE_CACHE_RESTORE_DONE || job->page_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	page_wanted = job->need == SPARK_KV_PAGE_CACHE_RESTORE_NEED_PAGE ? 1u : 0u;
	if (page_wanted != 0u && job->next_page >= job->page_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	link = &job->links[page_wanted != 0u ? job->next_page : job->page_count - 1u];
	state_wanted = (cache->state_store != 0 &&
	                (page_wanted == 0u || job->next_page + 1u == job->page_count)) ? 1u : 0u;
	kvpc_snap_key(cache, &link->identity, link->token_count, SPARK_KV_SNAPSHOT_FILE_PAGES, &key);
	if (page_wanted != 0u) {
		status = kvpc_read_restore_seg(
		    cache->snapshot->store, &key, SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_PAGES,
		    job->page, cache->page_store->page_bytes);
	}
	if (status == SPARK_STATUS_OK && state_wanted != 0u) {
		key.file_kind = SPARK_KV_SNAPSHOT_FILE_STATE;
		status = kvpc_read_restore_seg(
		    cache->snapshot->store, &key, SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_STATE,
		    job->state, cache->state_store->page_bytes);
	}
	return kvpc_restore_outcome(cache->snapshot->store, &key, status, job);
}

static SparkStatus kvpc_apply_restored_state(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job)
{
	SparkStatus status;
	if (job->parent == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return SPARK_STATUS_OK;
	}
	if (job->parent >= cache->entry_capacity || cache->state_store == 0 || job->state == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((cache->entries[job->parent].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) == 0u) {
		return SPARK_STATUS_OK;
	}
	status = kvpc_write_state(cache, cache->entries[job->parent].logical_page_index, job->state);
	if (status == SPARK_STATUS_OK) {
		cache->entries[job->parent].flags =
		    (cache->entries[job->parent].flags & ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) |
		    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE;
		kvpc_mark_reused(cache, job->parent);
		status = kvpc_retain_states(cache, job->parent);
	}
	SPARK_RETURN(status == SPARK_STATUS_CAPACITY_EXCEEDED ? SPARK_STATUS_NOT_FOUND : status);
}

static SparkStatus kvpc_finish_restored_page(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job,
    uint32_t created,
    uint32_t with_state)
{
	uint32_t flag = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED;
	if (with_state != 0u) {
		flag |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE;
	}
	cache->entries[created].flags |= flag;
	kvpc_mark_reused(cache, created);
	if (with_state != 0u) {
		SparkStatus status = kvpc_retain_states(cache, created);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	job->parent = created;
	job->next_page++;
	job->imported_pages++;
	cache->snapshot->restore_page_count++;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheRestoreApply(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job)
{
	const SparkKvPageCacheSnapshotLink *link;
	uint32_t created;
	uint32_t with_state = 0u;
	SparkStatus status;
	if (kvpc_restore_job_ok(cache, job) == 0u || cache->page_store == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (job->need == SPARK_KV_PAGE_CACHE_RESTORE_NEED_STATE) {
		return kvpc_apply_restored_state(cache, job);
	}
	if (job->need != SPARK_KV_PAGE_CACHE_RESTORE_NEED_PAGE || job->next_page >= job->page_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	link = &job->links[job->next_page];
	if (kvpc_find_const(cache, &link->identity, link->token_count) != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return SPARK_STATUS_OK;
	}
	if (job->next_page + 1u == job->page_count && cache->state_store != 0) {
		with_state = 1u;
	}
	KvPcImportSpec spec = {
	    .link = link,
	    .parent = job->parent,
	    .page_count = job->next_page + 1u,
	    .payload = job->page,
	    .state = with_state != 0u ? job->state : 0,
	};
	status = kvpc_import_page(cache, &spec, &created);
	if (status == SPARK_STATUS_CAPACITY_EXCEEDED && with_state != 0u) {
		return SPARK_STATUS_NOT_FOUND;
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	return kvpc_finish_restored_page(cache, job, created, with_state);
}

SparkStatus SparkPcacheRestoreEnd(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job,
    SparkStatus status)
{
	SparkKvPageCacheSnapshot *snapshot;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0 || job == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	snapshot = cache->snapshot;
	if (job->parent < cache->entry_capacity) {
		kvpc_deref(cache, job->parent);
	}
	job->parent = SPARK_KV_PAGE_CACHE_NO_INDEX;
	if (job->read_errors != 0u) {
		snapshot->restore_read_error_count += job->read_errors;
		fprintf(
		    stderr,
		    "KV-SNAPSHOT restore read_error tokens=%" PRIu32 " read_errors=%" PRIu64 "\n",
		    job->token_count, snapshot->restore_read_error_count);
	}
	if (status == SPARK_STATUS_HASH_MISMATCH) {
		snapshot->restore_corrupt_count++;
		if ((snapshot->restore_corrupt_count & (snapshot->restore_corrupt_count - 1u)) == 0u) {
			fprintf(
			    stderr,
			    "KV-SNAPSHOT restore corrupt tokens=%" PRIu32 " corrupt=%" PRIu64 "\n",
			    job->token_count, snapshot->restore_corrupt_count);
		}
		status = SPARK_STATUS_NOT_FOUND;
	}
	if (status == SPARK_STATUS_NOT_FOUND) {
		snapshot->restore_miss_count++;
		return status;
	}
	snapshot->last_restore_status = status;
	if (status != SPARK_STATUS_OK) {
		snapshot->restore_failure_count++;
		fprintf(
		    stderr,
		    "KV-SNAPSHOT restore status=%" PRId32 " tokens=%" PRIu32 " failures=%" PRIu64 "\n",
		    (int32_t)status, job->token_count, snapshot->restore_failure_count);
		SPARK_RETURN(status);
	}
	snapshot->restore_count++;
	snapshot->restore_ns += SparkMonotonicNs() - job->start_ns;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheRestorePrefix(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count)
{
	SparkKvPageCacheRestoreJob job;
	SparkStatus status;
	if (kvpc_valid(cache) == 0u || cache->snapshot == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(&job, 0, sizeof(job));
	job.links = cache->snapshot->links;
	job.page = cache->snapshot->page;
	job.state = cache->snapshot->state;
	status = SparkPcacheRestoreBegin(cache, &job, identity, token_count);
	if (status != SPARK_STATUS_PENDING) {
		return status;
	}
	status = SparkPcacheReadChain(cache, &job);
	while (status == SPARK_STATUS_OK) {
		status = SparkPcacheRestoreStep(cache, &job);
		if (status != SPARK_STATUS_OK || job.need == SPARK_KV_PAGE_CACHE_RESTORE_DONE) {
			break;
		}
		status = SparkPcacheRestoreRead(cache, &job);
		if (status == SPARK_STATUS_OK) {
			status = SparkPcacheRestoreApply(cache, &job);
		}
	}
	return SparkPcacheRestoreEnd(cache, &job, status);
}
