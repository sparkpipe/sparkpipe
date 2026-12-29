#pragma once

#include "kv_page_cache_evict.h"

static uint32_t kvpc_is_ancestor(
    const SparkKvPageCache *cache,
    uint32_t terminal_entry_index,
    uint32_t ancestor_entry_index)
{
	while (terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (terminal_entry_index == ancestor_entry_index) {
			return 1u;
		}
		if (terminal_entry_index >= cache->entry_capacity) {
			return 0u;
		}
		terminal_entry_index = cache->entries[terminal_entry_index].parent_entry_index;
	}
	return 0u;
}

static SparkStatus kvpc_resolve_prefix(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t record_stats,
    uint32_t *entry_index_out)
{
	uint32_t entry_index;
	*entry_index_out = SPARK_KV_PAGE_CACHE_NO_INDEX;
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX) == 0u) {
		return SPARK_STATUS_OK;
	}
	entry_index = kvpc_find_entry(
	    cache, &lane->prefix_identity, lane->prefix_token_count, record_stats);
	if (entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if ((cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) != 0u &&
	    cache->state_store != 0) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if (cache->entries[entry_index].priority < cache->admission_priority) {
		cache->entries[entry_index].priority = cache->admission_priority;
	}
	*entry_index_out = entry_index;
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_seq_at(const SparkKvPageCacheSequence *sequence, uint64_t position)
{
	return position == sequence->next_token_position ? 1u : 0u;
}

static SparkStatus kvpc_valid_seq(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence,
    const SparkModelDriverCacheLane *lane,
    uint32_t prefix_entry_index)
{
	if (sequence->sequence_id != lane->sequence_id ||
	    kvpc_seq_at(sequence, lane->sequence_position) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (prefix_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX &&
	    kvpc_is_ancestor(cache, sequence->terminal_entry_index, prefix_entry_index) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_resolve_chain(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t record_stats,
    uint32_t *terminal_entry_index_out)
{
	SparkKvPageCacheSequence *sequence;
	uint32_t prefix_entry_index;
	SparkStatus status = kvpc_resolve_prefix(cache, lane, record_stats, &prefix_entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	if (sequence->sequence_id == lane->sequence_id) {
		status = kvpc_valid_seq(cache, sequence, lane, prefix_entry_index);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		*terminal_entry_index_out = sequence->terminal_entry_index;
		return SPARK_STATUS_OK;
	}
	if (prefix_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (lane->sequence_position != 0u) {
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		}
	} else if (lane->prefix_token_count != lane->sequence_position) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*terminal_entry_index_out = prefix_entry_index;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_resolve_const(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *terminal_entry_index_out)
{
	const SparkKvPageCacheSequence *sequence;
	uint32_t prefix_entry_index = SPARK_KV_PAGE_CACHE_NO_INDEX;
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX) != 0u) {
		prefix_entry_index = kvpc_find_const(
		    cache, &lane->prefix_identity, lane->prefix_token_count);
		if (prefix_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		}
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	if (sequence->sequence_id == lane->sequence_id) {
		SparkStatus status = kvpc_valid_seq(cache, sequence, lane, prefix_entry_index);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		*terminal_entry_index_out = sequence->terminal_entry_index;
		return SPARK_STATUS_OK;
	}
	if (prefix_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (lane->sequence_position != 0u) {
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		}
	} else if (lane->prefix_token_count != lane->sequence_position) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*terminal_entry_index_out = prefix_entry_index;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_append_pages(
    const SparkKvPageCache *cache,
    uint32_t terminal_entry_index,
    uint32_t *logical_page_indices,
    uint32_t logical_page_capacity,
    uint32_t *page_count_out)
{
	uint32_t cursor;
	uint32_t page_count;
	if (terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX &&
	    terminal_entry_index >= cache->entry_capacity) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	page_count = terminal_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX
		? 0u : cache->entries[terminal_entry_index].page_count;
	if (page_count > logical_page_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	cursor = page_count;
	while (terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		const SparkKvPageCacheEntry *entry;
		if (terminal_entry_index >= cache->entry_capacity || cursor == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		entry = &cache->entries[terminal_entry_index];
		cursor--;
		logical_page_indices[cursor] = entry->logical_page_index;
		terminal_entry_index = entry->parent_entry_index;
	}
	if (cursor != 0u) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	*page_count_out = page_count;
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_mut_page(const SparkKvPageCacheSequence *sequence, uint32_t index)
{
	return index == 0u
		? sequence->mutable_logical_page_index
		: sequence->mutable_following_pages[index - 1u];
}

static uint32_t kvpc_span_blocks(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane)
{
	uint32_t block = cache->kv_cache_arena->block_token_count;
	return (lane->context_token_count - 1u) / block -
	    (uint32_t)lane->sequence_position / block + 1u;
}

static SparkStatus kvpc_append_mut(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence,
    uint32_t *pages,
    uint32_t capacity,
    uint32_t *count)
{
	uint32_t index;
	if (sequence->mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK) {
		return SPARK_STATUS_OK;
	}
	if (sequence->terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX &&
	    cache->entries[sequence->terminal_entry_index].token_count >
	        sequence->mutable_first_token_index) {
		if (*count == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		pages[*count - 1u] = sequence->mutable_logical_page_index;
	} else {
		if (*count >= capacity) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		pages[*count] = sequence->mutable_logical_page_index;
		(*count)++;
	}
	for (index = 1u; index < sequence->mutable_page_count; index++) {
		if (*count >= capacity) {
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		pages[*count] = sequence->mutable_following_pages[index - 1u];
		(*count)++;
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_lane_args_ok(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane)
{
	if (kvpc_valid(cache) == 0u || SparkModelDriverCacheLaneIsValid(lane) == 0u) {
		return 0u;
	}
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE) != 0u) {
		return 0u;
	}
	return lane->resident_sequence_slot < cache->sequence_capacity ? 1u : 0u;
}

SparkStatus SparkPcacheResolvePages(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *logical_page_indices,
    uint32_t logical_page_capacity,
    uint32_t *logical_page_count_out)
{
	const SparkKvPageCacheSequence *sequence;
	uint32_t page_count = 0u;
	uint32_t terminal_entry_index;
	SparkStatus status;
	if (logical_page_count_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*logical_page_count_out = 0u;
	if (kvpc_lane_args_ok(cache, lane) == 0u ||
	    (logical_page_capacity != 0u && logical_page_indices == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvpc_resolve_const(cache, lane, &terminal_entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvpc_append_pages(
	    cache, terminal_entry_index, logical_page_indices, logical_page_capacity, &page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	if (sequence->sequence_id == lane->sequence_id) {
		status = kvpc_append_mut(
		    cache, sequence, logical_page_indices, logical_page_capacity, &page_count);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	*logical_page_count_out = page_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheMutableDemand(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_page_demand_out)
{
	const SparkKvPageCacheSequence *sequence;
	uint32_t first_token;
	uint32_t terminal_entry_index;
	uint32_t blocks;
	SparkStatus status;
	if (mutable_page_demand_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*mutable_page_demand_out = 0u;
	if (kvpc_lane_args_ok(cache, lane) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvpc_resolve_const(cache, lane, &terminal_entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (lane->context_token_count == lane->sequence_position) {
		return SPARK_STATUS_OK;
	}
	first_token = ((uint32_t)lane->sequence_position / cache->kv_cache_arena->block_token_count) *
	    cache->kv_cache_arena->block_token_count;
	blocks = kvpc_span_blocks(cache, lane);
	if (blocks > SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	if (sequence->sequence_id == lane->sequence_id &&
	    sequence->mutable_logical_page_index != SPARK_KV_CACHE_NO_BLOCK) {
		if (sequence->mutable_first_token_index != first_token ||
		    sequence->mutable_page_count > blocks) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		*mutable_page_demand_out = blocks - sequence->mutable_page_count;
		return SPARK_STATUS_OK;
	}
	if (lane->sequence_position != first_token &&
	    (terminal_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX ||
	     cache->entries[terminal_entry_index].token_count != lane->sequence_position ||
	     cache->page_store == 0)) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	*mutable_page_demand_out = blocks;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcachePrepareLane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *logical_page_indices,
    uint32_t logical_page_capacity,
    uint32_t *logical_page_count_out)
{
	SparkKvPageCacheSequence *sequence;
	uint32_t page_count = 0u;
	uint32_t prefix_entry_index;
	SparkStatus status;
	if (logical_page_count_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*logical_page_count_out = 0u;
	if (kvpc_lane_args_ok(cache, lane) == 0u ||
	    (logical_page_capacity != 0u && logical_page_indices == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvpc_resolve_chain(cache, lane, 1u, &prefix_entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	status = kvpc_append_pages(
	    cache, prefix_entry_index, logical_page_indices, logical_page_capacity, &page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (sequence->sequence_id == lane->sequence_id) {
		status = kvpc_append_mut(
		    cache, sequence, logical_page_indices, logical_page_capacity, &page_count);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	status = kvpc_ensure_resident(cache, logical_page_indices, page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	*logical_page_count_out = page_count;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_trim_mut(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t keep)
{
	while (sequence->mutable_page_count > keep) {
		uint32_t pg = kvpc_mut_page(sequence, sequence->mutable_page_count - 1u);
		SparkStatus status = kvpc_discard_page(cache, pg);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		sequence->mutable_page_count--;
	}
	if (sequence->mutable_page_count == 0u) {
		sequence->mutable_logical_page_index = SPARK_KV_CACHE_NO_BLOCK;
		sequence->mutable_first_token_index = 0u;
	}
	sequence->mutable_block_identity_count = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_release_mut(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence)
{
	return kvpc_trim_mut(cache, sequence, 0u);
}

static void kvpc_clear_keep(
    SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence)
{
	uint32_t entry_index;
	uint32_t index;
	for (entry_index = sequence->terminal_entry_index;
	     entry_index < cache->entry_capacity;
	     entry_index = cache->entries[entry_index].parent_entry_index) {
		uint32_t page = cache->entries[entry_index].logical_page_index;
		if (page < cache->kv_cache_arena->logical_block_count) {
			cache->kv_cache_arena->blocks[page].keep_priority = 0u;
			cache->kv_cache_arena->blocks[page].keep_deadline_ns = 0u;
		}
	}
	for (index = 0u; index < sequence->mutable_page_count; index++) {
		uint32_t page = kvpc_mut_page(sequence, index);
		if (page < cache->kv_cache_arena->logical_block_count) {
			cache->kv_cache_arena->blocks[page].keep_priority = 0u;
			cache->kv_cache_arena->blocks[page].keep_deadline_ns = 0u;
		}
	}
}

SparkStatus SparkPcacheReleaseLane(
    SparkKvPageCache *cache,
    uint32_t resident_sequence_slot,
    uint64_t sequence_id)
{
	SparkKvPageCacheSequence *sequence;
	uint64_t generation;
	SparkStatus status;
	if (kvpc_valid(cache) == 0u || resident_sequence_slot >= cache->sequence_capacity ||
	    sequence_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	sequence = &cache->sequences[resident_sequence_slot];
	if (sequence->sequence_id == 0u) {
		return SPARK_STATUS_OK;
	}
	if (sequence->sequence_id != sequence_id) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cache->live_sequence_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	kvpc_clear_keep(cache, sequence);
	status = kvpc_release_mut(cache, sequence);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (sequence->terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (sequence->terminal_entry_index >= cache->entry_capacity ||
		    cache->entries[sequence->terminal_entry_index].reference_count == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		kvpc_deref(cache, sequence->terminal_entry_index);
	}
	cache->live_sequence_count--;
	generation = sequence->generation + 1u;
	memset(sequence, 0, sizeof(*sequence));
	sequence->generation = generation != 0u ? generation : 1u;
	sequence->terminal_entry_index = SPARK_KV_PAGE_CACHE_NO_INDEX;
	sequence->mutable_logical_page_index = SPARK_KV_CACHE_NO_BLOCK;
	cache->released_sequence_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_bind_lane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t prefix_entry_index)
{
	SparkKvPageCacheSequence *sequence = &cache->sequences[lane->resident_sequence_slot];
	if (sequence->sequence_id == lane->sequence_id) {
		return kvpc_valid_seq(cache, sequence, lane, prefix_entry_index);
	}
	if (sequence->sequence_id != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	sequence->generation++;
	if (sequence->generation == 0u) {
		sequence->generation = 1u;
	}
	sequence->sequence_id = lane->sequence_id;
	sequence->next_token_position = (uint32_t)lane->sequence_position;
	sequence->terminal_entry_index = prefix_entry_index;
	sequence->mutable_logical_page_index = SPARK_KV_CACHE_NO_BLOCK;
	sequence->mutable_page_count = 0u;
	sequence->mutable_block_identity_count = 0u;
	if (prefix_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_ref(cache, prefix_entry_index);
	}
	cache->live_sequence_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_acq_page(SparkKvPageCache *cache, uint32_t *logical_page_index)
{
	SparkStatus status = SparkKvCacheArenaAcquireBlock(cache->kv_cache_arena, logical_page_index);
	if (status == SPARK_STATUS_CAPACITY_EXCEEDED &&
	    SparkPcacheEvictUnused(cache) == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaAcquireBlock(cache->kv_cache_arena, logical_page_index);
	}
	return status;
}

static SparkStatus kvpc_mark_resident(SparkKvPageCache *cache, uint32_t logical_page_index)
{
	uint64_t before = cache->kv_cache_arena->park_backing_full_count;
	uint64_t stalls = cache->kv_cache_arena->park_stall_count;
	uint32_t victim;
	uint32_t backing_full = 0u;
	SparkStatus status;
	(void)kvpc_discard_over_spill(cache, 1u);
	status = SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, logical_page_index);
	while (status == SPARK_STATUS_CAPACITY_EXCEEDED &&
	       cache->kv_cache_arena->park_backing_full_count != before) {
		backing_full = 1u;
		before = cache->kv_cache_arena->park_backing_full_count;
		if (kvpc_relieve_backing(cache, &logical_page_index, 1u) != SPARK_STATUS_OK) {
			break;
		}
		status = SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, logical_page_index);
	}
	if (status == SPARK_STATUS_IO_ERROR && cache->kv_cache_arena->park_stall_count != stalls &&
	    kvpc_discard_over_spill(cache, 1u) != 0u) {
		status = SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, logical_page_index);
	}
	kvpc_backing_note(cache, status, backing_full);
	if (status != SPARK_STATUS_CAPACITY_EXCEEDED || backing_full != 0u) {
		return status;
	}
	victim = kvpc_res_victim(cache, 0u);
	if (victim == SPARK_KV_PAGE_CACHE_NO_INDEX || kvpc_evict_entry(cache, victim) != SPARK_STATUS_OK) {
		return status;
	}
	return SparkKvCacheArenaMarkBlockResident(cache->kv_cache_arena, logical_page_index);
}

static uint32_t kvpc_live_pages(const SparkKvPageCache *cache)
{
	const SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t slot;
	uint32_t count = 0u;
	for (slot = 0u; slot < arena->resident_block_capacity; slot++) {
		uint32_t page = arena->resident_slot_logical_block_indices[slot];
		if (page != SPARK_KV_CACHE_NO_BLOCK &&
		    (page >= arena->logical_block_count ||
		     cache->entry_indices_by_logical_page[page] == SPARK_KV_PAGE_CACHE_NO_INDEX)) {
			count++;
		}
	}
	return count;
}

static uint32_t kvpc_discard_over_spill(SparkKvPageCache *cache, uint64_t slots_needed)
{
	SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t discarded = 0u;
	uint32_t degraded = arena->park_degraded != 0u ? 1u : 0u;
	for (;;) {
		uint64_t free_slots = arena->resident_block_capacity > arena->resident_block_count
			? arena->resident_block_capacity - arena->resident_block_count : 0u;
		uint32_t victim;
		if (free_slots >= slots_needed) {
			return discarded;
		}
		victim = kvpc_res_victim(cache, degraded == 0u ? 1u : 0u);
		if (victim == SPARK_KV_PAGE_CACHE_NO_INDEX ||
		    kvpc_evict_entry(cache, victim) != SPARK_STATUS_OK) {
			return discarded;
		}
		discarded++;
		if (degraded != 0u) {
			cache->degraded_discard_count++;
		}
	}
}
