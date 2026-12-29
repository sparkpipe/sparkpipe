#pragma once

#include "kv_page_cache_seq.h"

static uint32_t kvpc_free_pages(const SparkKvCacheArena *arena, uint32_t limit)
{
	uint32_t page;
	uint32_t count = 0u;
	for (page = arena->free_logical_block_head;
	     page < arena->logical_block_count && count < limit;
	     page = arena->blocks[page].free_next) {
		count++;
	}
	return count;
}

static SparkStatus kvpc_trim_room(
    SparkKvPageCache *cache,
    const uint32_t *held,
    uint32_t held_count,
    uint64_t fixed)
{
	SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint64_t before = arena->park_backing_full_count;
	uint64_t stalls = arena->park_stall_count;
	uint32_t target = (uint32_t)(arena->resident_block_capacity - fixed);
	uint32_t backing_full = 0u;
	SparkStatus status;
	(void)kvpc_discard_over_spill(cache, fixed);
	status = SparkKvCacheArenaTrimResidentBlocks(arena, held, held_count, target, 0);
	while (status == SPARK_STATUS_CAPACITY_EXCEEDED && arena->park_backing_full_count != before) {
		backing_full = 1u;
		before = arena->park_backing_full_count;
		if (kvpc_relieve_backing(cache, held, held_count) != SPARK_STATUS_OK) {
			break;
		}
		status = SparkKvCacheArenaTrimResidentBlocks(arena, held, held_count, target, 0);
	}
	if (status == SPARK_STATUS_IO_ERROR && arena->park_stall_count != stalls &&
	    kvpc_discard_over_spill(cache, fixed) != 0u) {
		status = SparkKvCacheArenaTrimResidentBlocks(arena, held, held_count, target, 0);
	}
	kvpc_backing_note(cache, status, backing_full);
	return status;
}

static SparkStatus kvpc_span_room(
    SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence,
    uint32_t pages)
{
	SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint64_t fixed = (uint64_t)arena->reserved_block_count +
	    atomic_load(&arena->unassigned_resident_block_count) + pages;
	uint32_t held[SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES];
	uint32_t index;
	if (fixed + kvpc_live_pages(cache) > arena->resident_block_capacity) {
		arena->resident_capacity_stall_count++;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (fixed + arena->resident_block_count <= arena->resident_block_capacity) {
		return SPARK_STATUS_OK;
	}
	for (index = 0u; index < sequence->mutable_page_count; index++) {
		held[index] = kvpc_mut_page(sequence, index);
	}
	while (fixed + arena->resident_block_count > arena->resident_block_capacity &&
	       kvpc_free_pages(arena, pages) < pages) {
		if (kvpc_evict_except(cache, held, sequence->mutable_page_count) != SPARK_STATUS_OK) {
			break;
		}
	}
	if (fixed + arena->resident_block_count <= arena->resident_block_capacity) {
		return SPARK_STATUS_OK;
	}
	return kvpc_trim_room(cache, held, sequence->mutable_page_count, fixed);
}

static uint32_t kvpc_shared_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence)
{
	uint32_t terminal = sequence->terminal_entry_index;
	if (cache->shared_index == 0) {
		return 0u;
	}
	if (sequence->mutable_page_count != 0u) {
		uint32_t last = kvpc_mut_page(sequence, sequence->mutable_page_count - 1u);
		return kvpc_shared_slot(cache, last) != SPARK_KV_SHARED_NO_SLOT ? 1u : 0u;
	}
	if (terminal == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return 1u;
	}
	if (cache->entries[terminal].token_count % cache->kv_cache_arena->block_token_count != 0u) {
		return 0u;
	}
	return kvpc_shared_slot(cache, cache->entries[terminal].logical_page_index) !=
	    SPARK_KV_SHARED_NO_SLOT ? 1u : 0u;
}

static SparkStatus kvpc_alloc_shared(SparkKvPageCache *cache, uint32_t *logical_page_index_out)
{
	uint64_t generation = 0u;
	uint32_t slot = 0u;
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	SparkStatus status = SparkKvSharedIndexReserve(cache->shared_index, &slot, &generation);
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
	if (status != SPARK_STATUS_OK) {
		SparkKvSharedIndexAbandon(cache->shared_index, slot);
		if (page != SPARK_KV_CACHE_NO_BLOCK) {
			if (cache->kv_cache_arena->blocks[page].reference_count != 0u) {
				(void)SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, page);
			}
			(void)SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, page);
		}
		return status;
	}
	cache->shared_generations[page] = generation;
	cache->shared_allocated_count++;
	*logical_page_index_out = page;
	return SPARK_STATUS_OK;
}

static void kvpc_rollback_page(SparkKvPageCache *cache, uint32_t page)
{
	if (page == SPARK_KV_CACHE_NO_BLOCK) {
		return;
	}
	if (page < cache->kv_cache_arena->logical_block_count &&
	    cache->kv_cache_arena->blocks[page].reference_count != 0u) {
		(void)SparkKvCacheArenaReleaseBlockReference(cache->kv_cache_arena, page);
	}
	kvpc_drop_shared(cache, page);
	(void)SparkKvCacheArenaFreeBlock(cache->kv_cache_arena, page);
}

static SparkStatus kvpc_alloc_mut(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t first_token_index)
{
	uint32_t page = SPARK_KV_CACHE_NO_BLOCK;
	SparkStatus status;
	if (sequence->mutable_page_count >= SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (kvpc_shared_ok(cache, sequence) != 0u &&
	    kvpc_alloc_shared(cache, &page) == SPARK_STATUS_OK) {
		status = SPARK_STATUS_OK;
	} else {
		page = SPARK_KV_CACHE_NO_BLOCK;
		status = kvpc_acq_page(cache, &page);
		if (status == SPARK_STATUS_OK) {
			status = SparkKvCacheArenaRetainBlock(cache->kv_cache_arena, page);
		}
		if (status == SPARK_STATUS_OK) {
			status = kvpc_mark_resident(cache, page);
		}
	}
	if (status != SPARK_STATUS_OK) {
		kvpc_rollback_page(cache, page);
		SPARK_RETURN(status);
	}
	if (sequence->mutable_page_count == 0u) {
		sequence->mutable_logical_page_index = page;
		sequence->mutable_first_token_index = first_token_index;
	} else {
		sequence->mutable_following_pages[sequence->mutable_page_count - 1u] = page;
	}
	sequence->mutable_page_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_clone_mut(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t first_token)
{
	uint32_t pages[2];
	uint32_t physical = 0u;
	uint32_t pinned = 0u;
	uint32_t allocated = 0u;
	SparkStatus status;
	if (sequence->terminal_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX ||
	    cache->entries[sequence->terminal_entry_index].token_count !=
	        sequence->next_token_position) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if (cache->device_copy.copy_page == 0) {
		if (cache->copy_unavailable_logged == 0u) {
			fprintf(stderr, "KV-COPY-ON-WRITE-UNAVAILABLE tokens=%" PRIu32 "\n", first_token);
		}
		cache->copy_unavailable_logged = 1u;
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	pages[0] = cache->entries[sequence->terminal_entry_index].logical_page_index;
	status = kvpc_ensure_resident(cache, pages, 1u);
	if (status == SPARK_STATUS_OK) {
		status = SparkKvCacheArenaPinResidentTable(cache->kv_cache_arena, pages, 1u, &physical);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	pinned = 1u;
	status = kvpc_alloc_mut(cache, sequence, first_token);
	if (status == SPARK_STATUS_OK) {
		allocated = 1u;
		pages[1] = sequence->mutable_logical_page_index;
		status = SparkKvCacheArenaPinResidentTable(
		    cache->kv_cache_arena, pages + 1u, 1u, &physical);
		if (status == SPARK_STATUS_OK) {
			pinned++;
		}
	}
	if (status == SPARK_STATUS_OK) {
		status = cache->device_copy.copy_page(cache->device_copy.context, pages[0], pages[1]);
	}
	if (status == SPARK_STATUS_OK) {
		return SPARK_STATUS_OK;
	}
	(void)SparkKvCacheArenaUnpinResidentTable(cache->kv_cache_arena, pages, pinned);
	if (allocated != 0u) {
		(void)kvpc_release_mut(cache, sequence);
	}
	SPARK_RETURN(status);
}

static void kvpc_save_read(SparkKvPageCache *cache, uint32_t entry_index)
{
	if (cache->snapshot == 0 || entry_index >= cache->entry_capacity) {
		return;
	}
	if (cache->state_store != 0 && kvpc_state_unsaved(cache, entry_index) != 0u) {
		cache->entries[entry_index].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
	}
	if (kvpc_entry_unsaved(cache, entry_index) != 0u &&
	    kvpc_save_pending(cache->snapshot, entry_index) == 0u &&
	    kvpc_save_eligible(cache, entry_index) != 0u) {
		(void)kvpc_save_push(cache, entry_index);
	}
}

static SparkStatus kvpc_check_span_ids(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t blocks,
    uint32_t held)
{
	uint32_t blk_tok = cache->kv_cache_arena->block_token_count;
	if (blocks > SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES) {
		return SPARK_STATUS_UNSUPPORTED;
	}
	if (held > blocks) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) != 0u) {
		uint32_t expect = lane->context_token_count / blk_tok -
		    (uint32_t)lane->sequence_position / blk_tok;
		return lane->block_identity_count == expect
			? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (lane->block_identity_count != 0u && lane->block_identity_count + 1u != blocks) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_verify_mut_resident(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence)
{
	uint32_t index;
	for (index = 0u; index < sequence->mutable_page_count; index++) {
		uint32_t pg = kvpc_mut_page(sequence, index);
		if ((cache->kv_cache_arena->blocks[pg].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u) {
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_grow_mut_span(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    SparkKvPageCacheSequence *sequence,
    uint32_t blocks,
    uint32_t *mutation_flags)
{
	uint32_t blk_tok = cache->kv_cache_arena->block_token_count;
	uint32_t first_token = ((uint32_t)lane->sequence_position / blk_tok) * blk_tok;
	uint32_t held = sequence->mutable_page_count;
	SparkStatus status = kvpc_check_span_ids(cache, lane, blocks, held);
	if (status == SPARK_STATUS_OK && blocks > 1u && held < blocks) {
		status = kvpc_span_room(cache, sequence, blocks - held);
	}
	if (status == SPARK_STATUS_OK &&
	    sequence->mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK) {
		status = lane->sequence_position == first_token
			? kvpc_alloc_mut(cache, sequence, first_token)
			: kvpc_clone_mut(cache, sequence, first_token);
		if (status == SPARK_STATUS_OK) {
			*mutation_flags |= SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE;
		}
	}
	if (status == SPARK_STATUS_OK && sequence->mutable_first_token_index != first_token) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	while (status == SPARK_STATUS_OK && sequence->mutable_page_count < blocks) {
		status = kvpc_alloc_mut(cache, sequence, first_token);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvpc_verify_mut_resident(cache, sequence);
	}
	if (status == SPARK_STATUS_OK && held != 0u && sequence->mutable_page_count > held) {
		*mutation_flags |= SPARK_KV_PAGE_CACHE_MUTATION_EXTENDED_MUTABLE;
	}
	return status;
}

static SparkStatus kvpc_finish_begin_span(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t newly_bound,
    uint32_t *mutation_flags_io)
{
	SparkKvPageCacheSequence *sequence = &cache->sequences[lane->resident_sequence_slot];
	uint32_t held = sequence->mutable_page_count;
	SparkStatus status = kvpc_grow_mut_span(
	    cache, lane, sequence, kvpc_span_blocks(cache, lane), mutation_flags_io);
	if (status != SPARK_STATUS_OK) {
		if (sequence->mutable_page_count > held) {
			(void)kvpc_trim_mut(cache, sequence, held);
		}
		if (newly_bound != 0u) {
			(void)SparkPcacheReleaseLane(cache, lane->resident_sequence_slot, lane->sequence_id);
		}
		SPARK_RETURN(status);
	}
	sequence->mutable_block_identity_count = (held << 16u) | (lane->block_identity_count & 0xFFFFu);
	if (lane->block_identity_count != 0u) {
		memcpy(
		    sequence->mutable_block_identities, lane->block_identities,
		    (size_t)lane->block_identity_count * sizeof(sequence->mutable_block_identities[0]));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_begin_lane_impl(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_logical_page_index_out,
    uint32_t *mutation_flags_out)
{
	uint32_t mutation_flags;
	uint32_t newly_bound;
	uint32_t prefix_entry_index;
	SparkStatus status;
	if (mutable_logical_page_index_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*mutable_logical_page_index_out = SPARK_KV_CACHE_NO_BLOCK;
	if (mutation_flags_out != 0) {
		*mutation_flags_out = 0u;
	}
	if (kvpc_lane_args_ok(cache, lane) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvpc_resolve_chain(cache, lane, 0u, &prefix_entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	newly_bound = cache->sequences[lane->resident_sequence_slot].sequence_id == 0u ? 1u : 0u;
	status = kvpc_bind_lane(cache, lane, prefix_entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (newly_bound != 0u && prefix_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_mark_reused(cache, prefix_entry_index);
		kvpc_save_read(cache, prefix_entry_index);
	}
	mutation_flags = newly_bound != 0u ? SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE : 0u;
	if (lane->context_token_count == lane->sequence_position) {
		if (lane->block_identity_count != 0u) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	} else {
		status = kvpc_finish_begin_span(cache, lane, newly_bound, &mutation_flags);
		if (status != SPARK_STATUS_OK) {
			return status;
		}
		*mutable_logical_page_index_out =
		    cache->sequences[lane->resident_sequence_slot].mutable_logical_page_index;
	}
	if (mutation_flags_out != 0) {
		*mutation_flags_out = mutation_flags;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheBeginLane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_logical_page_index_out)
{
	return kvpc_begin_lane_impl(cache, lane, mutable_logical_page_index_out, 0);
}

SparkStatus SparkPcacheBeginTx(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_logical_page_index_out,
    uint32_t *mutation_flags_out)
{
	if (mutation_flags_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return kvpc_begin_lane_impl(cache, lane, mutable_logical_page_index_out, mutation_flags_out);
}

SparkStatus SparkPcacheRollbackTx(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t mutation_flags)
{
	SparkKvPageCacheSequence *sequence;
	if (kvpc_valid(cache) == 0u || SparkModelDriverCacheLaneIsValid(lane) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((mutation_flags & ~SPARK_KV_PAGE_CACHE_KNOWN_MUTATIONS) != 0u ||
	    lane->resident_sequence_slot >= cache->sequence_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (mutation_flags == 0u) {
		return SPARK_STATUS_OK;
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	if (sequence->sequence_id != lane->sequence_id ||
	    kvpc_seq_at(sequence, lane->sequence_position) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((mutation_flags & SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE) != 0u) {
		return SparkPcacheReleaseLane(cache, lane->resident_sequence_slot, lane->sequence_id);
	}
	if ((mutation_flags & SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE) != 0u) {
		return kvpc_release_mut(cache, sequence);
	}
	if ((mutation_flags & SPARK_KV_PAGE_CACHE_MUTATION_EXTENDED_MUTABLE) != 0u) {
		uint32_t held = sequence->mutable_block_identity_count >> 16u;
		uint32_t keep = held != 0u ? held : 1u;
		return keep <= sequence->mutable_page_count
			? kvpc_trim_mut(cache, sequence, keep) : SPARK_STATUS_INVALID_ARGUMENT;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheBuildTable(
    SparkKvPageCache *cache,
    const SparkKvPageCacheTableSpec *spec)
{
	SparkKvPageCacheSequence *sequence;
	uint32_t page_count = 0u;
	SparkStatus status;
	if (spec == 0 || spec->logical_page_count_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*spec->logical_page_count_out = 0u;
	if (kvpc_valid(cache) == 0u || spec->resident_sequence_slot >= cache->sequence_capacity ||
	    spec->sequence_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (spec->logical_page_capacity != 0u && spec->logical_page_indices == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	sequence = &cache->sequences[spec->resident_sequence_slot];
	if (sequence->sequence_id != spec->sequence_id) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	status = kvpc_append_pages(
	    cache, sequence->terminal_entry_index,
	    spec->logical_page_indices, spec->logical_page_capacity, &page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvpc_append_mut(
	    cache, sequence, spec->logical_page_indices, spec->logical_page_capacity, &page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	*spec->logical_page_count_out = page_count;
	return SPARK_STATUS_OK;
}

static void kvpc_stamp_keep(
    SparkKvPageCache *cache,
    const uint32_t *logical_pages,
    uint32_t page_count)
{
	uint32_t index;
	for (index = 0u; index < page_count; index++) {
		uint32_t pg = logical_pages[index];
		if (pg < cache->kv_cache_arena->logical_block_count) {
			cache->kv_cache_arena->blocks[pg].keep_priority = cache->admission_priority;
			cache->kv_cache_arena->blocks[pg].keep_deadline_ns = cache->admission_deadline_ns;
		}
	}
}

static SparkStatus kvpc_rollback_pinned(
    SparkKvPageCache *cache,
    const SparkKvPageCachePinnedSpec *spec,
    uint32_t pinned_count,
    uint32_t mutation_flags,
    SparkStatus failure)
{
	SparkStatus status = SparkKvCacheArenaUnpinResidentTable(
	    cache->kv_cache_arena, spec->logical_pages, pinned_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = SparkPcacheRollbackTx(cache, spec->lane, mutation_flags);
	return status == SPARK_STATUS_OK ? failure : status;
}

static SparkStatus kvpc_pin_tail_table(
    SparkKvPageCache *cache,
    const SparkKvPageCachePinnedSpec *spec,
    uint32_t prepared_last,
    uint32_t *pinned_io,
    uint32_t page_count)
{
	uint32_t prepared_count = *pinned_io;
	SparkStatus status = SPARK_STATUS_OK;
	if (prepared_count != 0u && spec->logical_pages[prepared_count - 1u] != prepared_last) {
		status = SparkKvCacheArenaUnpinResidentTable(cache->kv_cache_arena, &prepared_last, 1u);
		if (status != SPARK_STATUS_OK) {
			spec->logical_pages[prepared_count - 1u] = prepared_last;
			return status;
		}
		prepared_count--;
		*pinned_io = prepared_count;
	}
	if (page_count < prepared_count) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SparkKvCacheArenaPinResidentTable(
	    cache->kv_cache_arena, spec->logical_pages + prepared_count,
	    page_count - prepared_count, spec->physical_pages + prepared_count);
}

SparkStatus SparkPcacheBeginPinned(
    SparkKvPageCache *cache,
    const SparkKvPageCachePinnedSpec *spec)
{
	uint32_t prepared_count = 0u;
	uint32_t page_count = 0u;
	uint32_t pinned_count;
	uint32_t prepared_last = SPARK_KV_CACHE_NO_BLOCK;
	uint32_t mutable_page = SPARK_KV_CACHE_NO_BLOCK;
	uint32_t mutation_flags = 0u;
	SparkStatus status;
	if (spec == 0 || spec->page_count_out == 0 || spec->mutation_flags_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*spec->page_count_out = 0u;
	*spec->mutation_flags_out = 0u;
	if (spec->logical_pages == 0 || spec->physical_pages == 0 || spec->page_capacity == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = SparkPcachePrepareLane(
	    cache, spec->lane, spec->logical_pages, spec->page_capacity, &prepared_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = SparkKvCacheArenaPinResidentTable(
	    cache->kv_cache_arena, spec->logical_pages, prepared_count, spec->physical_pages);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	pinned_count = prepared_count;
	if (prepared_count != 0u) {
		prepared_last = spec->logical_pages[prepared_count - 1u];
	}
	status = SparkPcacheBeginTx(cache, spec->lane, &mutable_page, &mutation_flags);
	if (status == SPARK_STATUS_OK) {
		SparkKvPageCacheTableSpec tbl = {
		    .resident_sequence_slot = spec->lane->resident_sequence_slot,
		    .logical_page_capacity = spec->page_capacity,
		    .sequence_id = spec->lane->sequence_id,
		    .logical_page_indices = spec->logical_pages,
		    .logical_page_count_out = &page_count,
		};
		status = SparkPcacheBuildTable(cache, &tbl);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvpc_pin_tail_table(cache, spec, prepared_last, &pinned_count, page_count);
	}
	if (status != SPARK_STATUS_OK) {
		return kvpc_rollback_pinned(cache, spec, pinned_count, mutation_flags, status);
	}
	kvpc_stamp_keep(cache, spec->logical_pages, page_count);
	*spec->page_count_out = page_count;
	*spec->mutation_flags_out = mutation_flags;
	return SPARK_STATUS_OK;
}
