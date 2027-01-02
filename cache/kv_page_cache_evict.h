#pragma once

#include "kv_page_cache_core.h"

static uint32_t kvpc_save_eligible(const SparkKvPageCache *cache, uint32_t entry_index);
static uint32_t kvpc_state_unsaved(const SparkKvPageCache *cache, uint32_t entry_index);
static uint32_t kvpc_save_pending(const SparkKvPageCacheSnapshot *snapshot, uint32_t terminal);
static SparkStatus kvpc_save_push(SparkKvPageCache *cache, uint32_t terminal);
static uint32_t kvpc_entry_unsaved(const SparkKvPageCache *cache, uint32_t entry_index);
static void kvpc_forget_saved_state(SparkKvPageCache *cache, uint32_t entry_index);
static SparkStatus kvpc_relieve_backing(
    SparkKvPageCache *cache,
    const uint32_t *protected_pages,
    uint32_t protected_count);
static void kvpc_backing_note(SparkKvPageCache *cache, SparkStatus status, uint32_t backing_full);
static uint32_t kvpc_discard_over_spill(SparkKvPageCache *cache, uint64_t slots_needed);

static uint32_t kvpc_page_protected(const uint32_t *pages, uint32_t count, uint32_t page)
{
	uint32_t index;
	for (index = 0u; index < count; index++) {
		if (pages[index] == page) {
			return 1u;
		}
	}
	return 0u;
}

static uint32_t kvpc_discard_safe(const SparkKvPageCache *cache, uint32_t entry_index)
{
	if (cache->snapshot == 0 ||
	    (cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) != 0u ||
	    kvpc_reused(cache, entry_index) == 0u) {
		return 1u;
	}
	return kvpc_save_eligible(cache, entry_index) == 0u ? 1u : 0u;
}

static uint32_t kvpc_better_victim(
    const SparkKvPageCache *cache,
    uint32_t cand,
    uint32_t cand_safe,
    uint32_t best,
    uint32_t best_safe)
{
	if (best == SPARK_KV_PAGE_CACHE_NO_INDEX ||
	    cache->entries[cand].priority < cache->entries[best].priority) {
		return 1u;
	}
	if (cache->entries[cand].priority == cache->entries[best].priority &&
	    cand_safe != 0u && best_safe == 0u) {
		return 1u;
	}
	return 0u;
}

static void kvpc_queue_demote_saves(
    SparkKvPageCache *cache,
    const uint32_t *candidates,
    uint32_t count,
    uint32_t best)
{
	uint32_t idx;
	for (idx = 0u; idx < count; idx++) {
		uint32_t cand = candidates[idx];
		if (cand == best || kvpc_discard_safe(cache, cand) != 0u) {
			continue;
		}
		if (kvpc_save_pending(cache->snapshot, cand) == 0u &&
		    kvpc_save_push(cache, cand) == SPARK_STATUS_OK) {
			cache->snapshot->demote_queued_count++;
		}
	}
}

static uint32_t kvpc_select_victim(
    SparkKvPageCache *cache,
    const uint32_t *protected_pages,
    uint32_t protected_count,
    uint32_t *unsaved_out)
{
	uint32_t candidates[SPARK_KV_PAGE_CACHE_DEMOTE_WINDOW];
	uint32_t count = 0u;
	uint32_t entry;
	uint32_t index;
	uint32_t best = SPARK_KV_PAGE_CACHE_NO_INDEX;
	uint32_t best_safe = 0u;
	*unsaved_out = 0u;
	for (entry = cache->lru_head;
	     entry != SPARK_KV_PAGE_CACHE_NO_INDEX && count < SPARK_KV_PAGE_CACHE_DEMOTE_WINDOW;
	     entry = cache->entries[entry].lru_next) {
		uint32_t pg = cache->entries[entry].logical_page_index;
		if (kvpc_can_discard(cache, pg) != 0u &&
		    kvpc_page_protected(protected_pages, protected_count, pg) == 0u) {
			candidates[count] = entry;
			count++;
		}
	}
	for (index = 0u; index < count; index++) {
		uint32_t safe = kvpc_discard_safe(cache, candidates[index]);
		if (kvpc_better_victim(cache, candidates[index], safe, best, best_safe) != 0u) {
			best = candidates[index];
			best_safe = safe;
		}
	}
	if (best == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return best;
	}
	kvpc_queue_demote_saves(cache, candidates, count, best);
	*unsaved_out = best_safe == 0u ? 1u : 0u;
	return best;
}

static uint32_t kvpc_res_cand_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheEntry *entry,
    uint32_t unread_only)
{
	if ((entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u ||
	    entry->reference_count != 0u) {
		return 0u;
	}
	if (kvpc_can_discard(cache, entry->logical_page_index) == 0u) {
		return 0u;
	}
	return (unread_only == 0u || (entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) == 0u)
		? 1u : 0u;
}

static uint32_t kvpc_res_victim(const SparkKvPageCache *cache, uint32_t unread_only)
{
	const SparkKvPageCacheEntry *victim = 0;
	uint32_t victim_index = SPARK_KV_PAGE_CACHE_NO_INDEX;
	uint32_t slot;
	for (slot = 0u; slot < cache->kv_cache_arena->resident_block_capacity; slot++) {
		uint32_t page = cache->kv_cache_arena->resident_slot_logical_block_indices[slot];
		uint32_t entry_index;
		const SparkKvPageCacheEntry *entry;
		if (page == SPARK_KV_CACHE_NO_BLOCK) {
			continue;
		}
		if (page >= cache->kv_cache_arena->logical_block_count) {
			return SPARK_KV_PAGE_CACHE_NO_INDEX;
		}
		entry_index = cache->entry_indices_by_logical_page[page];
		if (entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			continue;
		}
		if (entry_index >= cache->entry_capacity) {
			return SPARK_KV_PAGE_CACHE_NO_INDEX;
		}
		entry = &cache->entries[entry_index];
		if (kvpc_res_cand_ok(cache, entry, unread_only) == 0u) {
			continue;
		}
		if (victim == 0 || entry->priority < victim->priority ||
		    (entry->priority == victim->priority &&
		     entry->last_used_epoch < victim->last_used_epoch)) {
			victim = entry;
			victim_index = entry_index;
		}
	}
	return victim_index;
}

static SparkStatus kvpc_evict_parent_ref(
    SparkKvPageCache *cache,
    uint32_t parent,
    uint32_t relink_parent)
{
	if (parent == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return SPARK_STATUS_OK;
	}
	if (parent >= cache->entry_capacity || cache->entries[parent].reference_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (relink_parent == 0u && cache->entries[parent].reference_count != 1u) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (relink_parent != 0u) {
		kvpc_deref(cache, parent);
	} else {
		cache->entries[parent].reference_count--;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_evict_chain(
    SparkKvPageCache *cache,
    uint32_t entry_index,
    uint32_t on_lru,
    uint32_t relink_parent)
{
	SparkKvPageCacheEntry *entry;
	uint32_t parent;
	SparkStatus status;
	if (entry_index >= cache->entry_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	entry = &cache->entries[entry_index];
	if ((entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u ||
	    entry->reference_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	parent = entry->parent_entry_index;
	status = kvpc_discard_page(cache, entry->logical_page_index);
	if (status != SPARK_STATUS_OK) {
		if (on_lru == 0u) {
			kvpc_lru_link_after(cache, entry_index, kvpc_lru_pred(cache, entry->last_used_epoch));
		}
		SPARK_RETURN(status);
	}
	cache->entry_indices_by_logical_page[entry->logical_page_index] = SPARK_KV_PAGE_CACHE_NO_INDEX;
	kvpc_unlink_entry(cache, entry_index);
	if (on_lru != 0u) {
		kvpc_lru_unlink(cache, entry_index);
	}
	status = kvpc_evict_parent_ref(cache, parent, relink_parent);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	memset(entry, 0, sizeof(*entry));
	kvpc_reset_entry_links(entry, cache->free_entry_head);
	cache->free_entry_head = entry_index;
	cache->evicted_entry_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_evict_entry(SparkKvPageCache *cache, uint32_t entry_index)
{
	SparkModelDriverCacheIdentity identity;
	uint32_t flags;
	uint32_t token_count;
	uint64_t used_seconds;
	SparkStatus status;
	if (entry_index >= cache->entry_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	flags = cache->entries[entry_index].flags;
	token_count = cache->entries[entry_index].token_count;
	identity = cache->entries[entry_index].identity;
	used_seconds = cache->entries[entry_index].used_seconds;
	status = kvpc_evict_chain(cache, entry_index, 1u, 1u);
	if (status != SPARK_STATUS_OK || (flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) != 0u) {
		return status;
	}
	if ((flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) == 0u) {
		cache->unread_discard_count++;
	}
	if ((flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) == 0u) {
		kvpc_note_unread(cache, &identity, token_count, used_seconds);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_vacate_page(SparkKvPageCache *cache, uint32_t page)
{
	SparkKvCacheArena *arena = cache->kv_cache_arena;
	const SparkKvCacheBlock *block;
	uint32_t entry_index;
	uint32_t discardable = 0u;
	SparkStatus status;
	if (page >= arena->logical_block_count) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	block = &arena->blocks[page];
	entry_index = cache->entry_indices_by_logical_page[page];
	if (entry_index < cache->entry_capacity &&
	    (cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u &&
	    cache->entries[entry_index].reference_count == 0u &&
	    kvpc_can_discard(cache, page) != 0u) {
		discardable = 1u;
	}
	if (discardable != 0u && kvpc_discard_safe(cache, entry_index) != 0u) {
		return kvpc_evict_entry(cache, entry_index);
	}
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
	    block->residency_reference_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	status = SparkKvCacheArenaParkResidentBlock(arena, page);
	if (status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY || discardable == 0u) {
		SPARK_RETURN(status);
	}
	if (cache->snapshot != 0) {
		cache->snapshot->evicted_unsaved_count++;
	}
	return kvpc_evict_entry(cache, entry_index);
}

SparkStatus SparkPcacheVacateResident(
    SparkKvPageCache *cache,
    uint32_t limit,
    uint32_t *kept_limit,
    uint32_t *vacated_pages)
{
	SparkKvCacheArena *arena;
	uint64_t held;
	uint32_t slot;
	if (kvpc_valid(cache) == 0u || kept_limit == 0 || vacated_pages == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	arena = cache->kv_cache_arena;
	*vacated_pages = 0u;
	slot = arena->resident_block_capacity;
	while (slot > limit) {
		uint32_t page = arena->resident_slot_logical_block_indices[slot - 1u];
		if (page != SPARK_KV_CACHE_NO_BLOCK) {
			if (kvpc_vacate_page(cache, page) != SPARK_STATUS_OK ||
			    arena->resident_slot_logical_block_indices[slot - 1u] != SPARK_KV_CACHE_NO_BLOCK) {
				break;
			}
			(*vacated_pages)++;
		}
		slot--;
	}
	held = (uint64_t)arena->resident_block_count + arena->reserved_block_count +
	    atomic_load(&arena->unassigned_resident_block_count);
	if (held > slot) {
		slot = held < arena->resident_block_capacity ? (uint32_t)held : arena->resident_block_capacity;
	}
	*kept_limit = slot;
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_yield_better(
    const SparkKvPageCache *cache,
    uint32_t term,
    uint32_t chosen)
{
	if (chosen == SPARK_KV_PAGE_CACHE_NO_INDEX ||
	    cache->entries[term].priority < cache->entries[chosen].priority) {
		return 1u;
	}
	return (cache->entries[term].priority == cache->entries[chosen].priority &&
	        cache->entries[term].last_used_epoch < cache->entries[chosen].last_used_epoch)
		? 1u : 0u;
}

static uint32_t kvpc_yield_save(SparkKvPageCache *cache)
{
	SparkKvPageCacheSnapshot *snapshot = cache->snapshot;
	uint32_t index;
	uint32_t best = 0u;
	uint32_t chosen = SPARK_KV_PAGE_CACHE_NO_INDEX;
	if (snapshot == 0) {
		return 0u;
	}
	for (index = snapshot->in_flight != 0u ? 1u : 0u; index < snapshot->pending_count; index++) {
		uint32_t pos = (snapshot->pending_head + index) % snapshot->pending_capacity;
		uint32_t terminal = snapshot->pending_terminals[pos];
		if (terminal >= cache->entry_capacity || cache->entries[terminal].reference_count != 1u) {
			continue;
		}
		if (kvpc_yield_better(cache, terminal, chosen) != 0u) {
			best = index;
			chosen = terminal;
		}
	}
	if (chosen == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return 0u;
	}
	for (index = best; index + 1u < snapshot->pending_count; index++) {
		uint32_t dst = (snapshot->pending_head + index) % snapshot->pending_capacity;
		uint32_t src = (snapshot->pending_head + index + 1u) % snapshot->pending_capacity;
		snapshot->pending_terminals[dst] = snapshot->pending_terminals[src];
	}
	snapshot->pending_count--;
	if (best == 0u) {
		snapshot->head_start_ns = 0u;
		snapshot->head_saved_pages = 0u;
	}
	snapshot->full_logged = 0u;
	snapshot->save_cancelled_count++;
	kvpc_deref(cache, chosen);
	return 1u;
}

static SparkStatus kvpc_evict_victim_once(
    SparkKvPageCache *cache,
    uint32_t entry,
    uint32_t unsaved)
{
	SparkStatus status = kvpc_evict_entry(cache, entry);
	if (status == SPARK_STATUS_OK && unsaved != 0u && cache->snapshot != 0) {
		cache->snapshot->evicted_unsaved_count++;
	}
	return status;
}

static SparkStatus kvpc_evict_except(
    SparkKvPageCache *cache,
    const uint32_t *protected_pages,
    uint32_t protected_count)
{
	uint32_t held[SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES + SPARK_KV_PAGE_CACHE_BUSY_VICTIMS];
	uint32_t count = protected_count;
	uint32_t busy = 0u;
	if (protected_count > SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES ||
	    (protected_count != 0u && protected_pages == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (protected_count != 0u) {
		memcpy(held, protected_pages, (size_t)protected_count * sizeof(held[0]));
	}
	for (;;) {
		uint32_t unsaved = 0u;
		uint32_t entry = kvpc_select_victim(cache, held, count, &unsaved);
		SparkStatus status;
		if (entry == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			if (kvpc_yield_save(cache) != 0u) {
				continue;
			}
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		status = kvpc_evict_victim_once(cache, entry, unsaved);
		if (status != SPARK_STATUS_BUSY || busy == SPARK_KV_PAGE_CACHE_BUSY_VICTIMS) {
			return status;
		}
		held[count] = cache->entries[entry].logical_page_index;
		count++;
		busy++;
	}
}

SparkStatus SparkPcacheEvictUnused(SparkKvPageCache *cache)
{
	if (kvpc_valid(cache) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return kvpc_evict_except(cache, 0, 0u);
}

static uint32_t kvpc_holds_state(const SparkKvPageCache *cache, uint32_t entry_index)
{
	const uint32_t mask = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID |
	    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS;
	return (cache->entries[entry_index].flags & mask) == SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID
		? 1u : 0u;
}

static uint32_t kvpc_state_anchor(const SparkKvPageCache *cache, uint32_t entry_index)
{
	return cache->entries[entry_index].token_count % cache->state_anchor_token_count == 0u
		? 1u : 0u;
}

static uint32_t kvpc_state_wanted(const SparkKvPageCache *cache, uint32_t entry_index)
{
	if ((cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE) != 0u) {
		return 1u;
	}
	return kvpc_state_anchor(cache, entry_index);
}

static uint32_t kvpc_state_unsaved(const SparkKvPageCache *cache, uint32_t entry_index)
{
	const uint32_t mask = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID |
	    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS |
	    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE;
	return (cache->entries[entry_index].flags & mask) == SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID
		? 1u : 0u;
}

static uint32_t kvpc_state_pinned(
    const SparkKvPageCache *cache,
    uint32_t entry_index,
    const uint32_t *protected_pages,
    uint32_t protected_count)
{
	uint32_t index;
	if (kvpc_page_protected(
	        protected_pages, protected_count, cache->entries[entry_index].logical_page_index) != 0u) {
		return 1u;
	}
	if (cache->snapshot != 0 && cache->snapshot->in_flight != 0u &&
	    cache->snapshot->in_flight_entry == entry_index) {
		return 1u;
	}
	for (index = 0u; index < cache->sequence_capacity; index++) {
		const SparkKvPageCacheSequence *seq = &cache->sequences[index];
		if (seq->sequence_id != 0u && seq->terminal_entry_index == entry_index &&
		    seq->next_token_position == cache->entries[entry_index].token_count) {
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus kvpc_release_state(
    SparkKvPageCache *cache,
    uint32_t entry_index,
    uint32_t forget_saved)
{
	SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	uint64_t gen = cache->kv_cache_arena->blocks[entry->logical_page_index].generation;
	SparkStatus status = SparkKvPageStoreInvalidate(
	    cache->state_store, entry->logical_page_index, gen);
	if (status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND) {
		return status;
	}
	entry->flags = (entry->flags | SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) &
	    ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
	cache->state_demoted_count++;
	if (forget_saved != 0u) {
		kvpc_forget_saved_state(cache, entry_index);
	}
	return status;
}

static SparkStatus kvpc_supersede_anc_state(SparkKvPageCache *cache, uint32_t ancestor)
{
	SparkStatus status;
	if (kvpc_state_anchor(cache, ancestor) != 0u) {
		return SPARK_STATUS_OK;
	}
	if (kvpc_state_pinned(cache, ancestor, 0, 0u) != 0u) {
		cache->state_pinned_skip_count++;
		return SPARK_STATUS_OK;
	}
	status = kvpc_release_state(cache, ancestor, 1u);
	if (status == SPARK_STATUS_BUSY) {
		cache->state_pinned_skip_count++;
		return SPARK_STATUS_OK;
	}
	if (status == SPARK_STATUS_OK) {
		cache->state_superseded_count++;
		return SPARK_STATUS_OK;
	}
	return status == SPARK_STATUS_NOT_FOUND ? SPARK_STATUS_OK : status;
}

static SparkStatus kvpc_retain_states(SparkKvPageCache *cache, uint32_t entry_index)
{
	uint32_t ancestor;
	uint32_t kept = 1u;
	if (cache->state_store == 0 || kvpc_holds_state(cache, entry_index) == 0u) {
		return SPARK_STATUS_OK;
	}
	for (ancestor = cache->entries[entry_index].parent_entry_index;
	     ancestor != SPARK_KV_PAGE_CACHE_NO_INDEX;
	     ancestor = cache->entries[ancestor].parent_entry_index) {
		if (ancestor >= cache->entry_capacity) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if (kvpc_holds_state(cache, ancestor) == 0u) {
			continue;
		}
		kept++;
		if (kept > SPARK_KV_PAGE_CACHE_RECENT_STATES) {
			SparkStatus status = kvpc_supersede_anc_state(cache, ancestor);
			if (status != SPARK_STATUS_OK) {
				SPARK_RETURN(status);
			}
		}
	}
	return SPARK_STATUS_OK;
}

static void kvpc_mark_seq_states(SparkKvPageCache *cache, uint32_t terminal)
{
	uint32_t seen = 0u;
	uint32_t entry;
	for (entry = terminal;
	     entry < cache->entry_capacity;
	     entry = cache->entries[entry].parent_entry_index) {
		if (kvpc_holds_state(cache, entry) == 0u) {
			continue;
		}
		seen++;
		if (seen <= SPARK_KV_PAGE_CACHE_RECENT_STATES || kvpc_state_anchor(cache, entry) != 0u) {
			cache->entries[entry].state_mark = cache->state_pass;
		}
	}
}

static void kvpc_mark_live_states(SparkKvPageCache *cache)
{
	uint32_t index;
	cache->state_pass++;
	if (cache->state_pass == 0u) {
		uint32_t entry;
		for (entry = 0u; entry < cache->entry_capacity; entry++) {
			cache->entries[entry].state_mark = 0u;
		}
		cache->state_pass = 1u;
	}
	for (index = 0u; index < cache->sequence_capacity; index++) {
		if (cache->sequences[index].sequence_id != 0u) {
			kvpc_mark_seq_states(cache, cache->sequences[index].terminal_entry_index);
		}
	}
}

static uint32_t kvpc_state_live_rank(const SparkKvPageCache *cache, uint32_t entry)
{
	uint32_t live = cache->entries[entry].state_mark == cache->state_pass ? 1u : 0u;
	if ((cache->entries[entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE) == 0u) {
		live |= 2u;
	}
	return live;
}

static uint32_t kvpc_better_demote(
    const SparkKvPageCache *cache,
    uint32_t entry,
    uint32_t live,
    uint32_t best,
    uint32_t best_live)
{
	uint64_t ep_a;
	uint64_t ep_b;
	if (best == SPARK_KV_PAGE_CACHE_NO_INDEX || live < best_live) {
		return 1u;
	}
	if (live != best_live) {
		return 0u;
	}
	ep_a = cache->entries[entry].last_used_epoch;
	ep_b = cache->entries[best].last_used_epoch;
	return (ep_a < ep_b || (ep_a == ep_b && entry < best)) ? 1u : 0u;
}

typedef struct KvPcDemoteGuard {
	const uint32_t *protected_pages;
	uint32_t protected_count;
	const uint32_t *tried;
	uint32_t tried_count;
} KvPcDemoteGuard;

static uint32_t kvpc_pick_demote_state(
    const SparkKvPageCache *cache,
    const KvPcDemoteGuard *guard,
    uint32_t *best_live_out)
{
	uint32_t best = SPARK_KV_PAGE_CACHE_NO_INDEX;
	uint32_t best_live = 0u;
	uint32_t entry;
	for (entry = 0u; entry < cache->entry_capacity; entry++) {
		uint32_t live;
		if (kvpc_holds_state(cache, entry) == 0u ||
		    kvpc_state_pinned(cache, entry, guard->protected_pages, guard->protected_count) != 0u) {
			continue;
		}
		if (kvpc_page_protected(guard->tried, guard->tried_count, entry) != 0u) {
			continue;
		}
		live = kvpc_state_live_rank(cache, entry);
		if (kvpc_better_demote(cache, entry, live, best, best_live) != 0u) {
			best = entry;
			best_live = live;
		}
	}
	*best_live_out = best_live;
	return best;
}

SparkStatus SparkPcacheDemoteState(
    SparkKvPageCache *cache,
    const uint32_t *protected_pages,
    uint32_t protected_count)
{
	uint32_t tried[SPARK_KV_PAGE_CACHE_DEMOTE_WINDOW];
	uint32_t tried_count = 0u;
	uint32_t attempt;
	if (kvpc_valid(cache) == 0u || cache->state_store == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (protected_count != 0u && protected_pages == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	kvpc_mark_live_states(cache);
	for (attempt = 0u; attempt < SPARK_KV_PAGE_CACHE_DEMOTE_WINDOW; attempt++) {
		uint32_t best_live = 0u;
		KvPcDemoteGuard guard = {
		    .protected_pages = protected_pages,
		    .protected_count = protected_count,
		    .tried = tried,
		    .tried_count = tried_count,
		};
		uint32_t best = kvpc_pick_demote_state(cache, &guard, &best_live);
		SparkStatus status;
		if (best == SPARK_KV_PAGE_CACHE_NO_INDEX) {
			break;
		}
		status = kvpc_release_state(cache, best, 0u);
		if (status == SPARK_STATUS_OK) {
			cache->state_pressure_demoted_count++;
			if ((best_live & 2u) != 0u) {
				cache->state_dropped_unsaved_count++;
			}
			return SPARK_STATUS_OK;
		}
		if (status == SPARK_STATUS_BUSY) {
			tried[tried_count] = best;
			tried_count++;
		} else if (status != SPARK_STATUS_NOT_FOUND) {
			SPARK_RETURN(status);
		}
	}
	SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

static uint32_t kvpc_spill_cand_ok(const SparkKvPageCache *cache, uint32_t entry)
{
	if (kvpc_state_unsaved(cache, entry) == 0u ||
	    (cache->entries[entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE) != 0u) {
		return 0u;
	}
	if (kvpc_reused(cache, entry) == 0u || kvpc_state_pinned(cache, entry, 0, 0u) != 0u) {
		return 0u;
	}
	return kvpc_save_eligible(cache, entry);
}

static uint32_t kvpc_spill_before(const SparkKvPageCache *cache, uint32_t lhs, uint32_t rhs)
{
	uint64_t le = cache->entries[lhs].last_used_epoch;
	uint64_t re = cache->entries[rhs].last_used_epoch;
	return le != re ? (uint32_t)(le < re) : (uint32_t)(lhs < rhs);
}

static void kvpc_spill_sift_down(const SparkKvPageCache *cache, uint32_t *heap, uint32_t count, uint32_t root)
{
	for (;;) {
		uint32_t worst = root, left = root * 2u + 1u, right = left + 1u, tmp;
		if (left < count && kvpc_spill_before(cache, heap[worst], heap[left]) != 0u)
			worst = left;
		if (right < count && kvpc_spill_before(cache, heap[worst], heap[right]) != 0u)
			worst = right;
		if (worst == root)
			return;
		tmp = heap[root];
		heap[root] = heap[worst];
		heap[worst] = tmp;
		root = worst;
	}
}

static void kvpc_spill_sort(const SparkKvPageCache *cache, uint32_t *batch, uint32_t count)
{
	if (count <= 1u)
		return;
	for (uint32_t i = count / 2u; i > 0u; i--)
		kvpc_spill_sift_down(cache, batch, count, i - 1u);
	for (uint32_t end = count - 1u; end > 0u; end--) {
		uint32_t tmp = batch[0];
		batch[0] = batch[end];
		batch[end] = tmp;
		kvpc_spill_sift_down(cache, batch, end, 0u);
	}
}

static uint32_t kvpc_collect_spill_batch(const SparkKvPageCache *cache, uint32_t *batch, uint32_t cap)
{
	uint32_t count = 0u;
	for (uint32_t entry = 0u; entry < cache->entry_capacity; entry++) {
		if (kvpc_spill_cand_ok(cache, entry) == 0u)
			continue;
		if (count < cap) {
			batch[count++] = entry;
			if (count == cap) {
				for (uint32_t i = count / 2u; i > 0u; i--)
					kvpc_spill_sift_down(cache, batch, count, i - 1u);
			}
		} else if (kvpc_spill_before(cache, entry, batch[0]) != 0u) {
			batch[0] = entry;
			kvpc_spill_sift_down(cache, batch, count, 0u);
		}
	}
	kvpc_spill_sort(cache, batch, count);
	return count;
}

static uint32_t kvpc_spill_push_batch(
    SparkKvPageCache *cache,
    const uint32_t *batch,
    uint32_t count,
    uint32_t *failed_out)
{
	uint32_t pushed = 0u;
	uint32_t mask = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE |
	    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
	*failed_out = 0u;
	for (uint32_t idx = 0u; idx < count; idx++) {
		uint32_t best = batch[idx];
		uint32_t was_queued = (cache->entries[best].flags & mask) != 0u ? 1u : 0u;
		if (kvpc_save_pending(cache->snapshot, best) == 0u &&
		    kvpc_save_push(cache, best) != SPARK_STATUS_OK) {
			*failed_out = 1u;
			continue;
		}
		cache->entries[best].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
		if (was_queued == 0u) {
			cache->state_spill_queued_count++;
			pushed++;
		}
	}
	return pushed;
}

static void kvpc_count_state_spill(
    const SparkKvPageCache *cache,
    uint32_t *held_out,
    uint32_t *ready_out)
{
	uint32_t entry;
	uint32_t held = 0u;
	uint32_t ready = 0u;
	uint32_t mask = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE |
	    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE;
	for (entry = 0u; entry < cache->entry_capacity; entry++) {
		if (kvpc_holds_state(cache, entry) == 0u) {
			continue;
		}
		held++;
		if ((cache->entries[entry].flags & mask) != 0u) {
			ready++;
		}
	}
	*held_out = held;
	*ready_out = ready;
}

static uint32_t kvpc_spill_step(SparkKvPageCache *cache, uint32_t cap, uint32_t *held, uint32_t *ready)
{
	uint32_t batch[64];
	uint32_t pend = cache->snapshot->pending_count < cache->snapshot->pending_capacity ? (cache->snapshot->pending_capacity - cache->snapshot->pending_count) : 0u;
	uint32_t lim = pend < cap ? pend : cap;
	uint32_t count = kvpc_collect_spill_batch(cache, batch, lim > 64u ? 64u : lim);
	uint32_t prev_ready = *ready;
	uint32_t failed = 0u;
	uint32_t pushed;
	if (count == 0u)
		return 0u;
	pushed = kvpc_spill_push_batch(cache, batch, count, &failed);
	if (failed != 0u || pushed < count)
		kvpc_count_state_spill(cache, held, ready);
	else
		*ready += pushed;
	return (pushed > 0u || *ready > prev_ready) ? 1u : 0u;
}

void SparkPcacheSpillStates(SparkKvPageCache *cache)
{
	SparkKvPageStore sample;
	uint32_t held = 0u, ready = 0u, slots, headroom;
	if (kvpc_valid(cache) == 0u || cache->state_store == 0 || cache->snapshot == 0)
		return;
	if (SparkKvPageStoreSample(cache->state_store, &sample) != SPARK_STATUS_OK || sample.page_bytes == 0u)
		return;
	slots = (uint32_t)(sample.maximum_backing_bytes / sample.page_bytes);
	headroom = cache->sequence_capacity + 2u;
	if (sample.backing_page_count + headroom < slots)
		return;
	kvpc_count_state_spill(cache, &held, &ready);
	while (ready < headroom && ready < held &&
	       cache->snapshot->pending_count < cache->snapshot->pending_capacity) {
		uint32_t cap = held - ready < headroom - ready ? held - ready : headroom - ready;
		if (kvpc_spill_step(cache, cap, &held, &ready) == 0u)
			break;
	}
}

static SparkStatus kvpc_relieve_backing(
    SparkKvPageCache *cache,
    const uint32_t *protected_pages,
    uint32_t protected_count)
{
	SparkKvCacheArena *arena = cache->kv_cache_arena;
	uint32_t slot;
	for (slot = 0u; cache->page_store != 0 && slot < arena->resident_block_capacity; slot++) {
		uint32_t page = arena->resident_slot_logical_block_indices[slot];
		const SparkKvCacheBlock *block;
		SparkStatus status;
		if (page >= arena->logical_block_count) {
			continue;
		}
		block = &arena->blocks[page];
		if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u ||
		    (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u) {
			continue;
		}
		status = SparkKvPageStoreReleaseIdle(cache->page_store, page, block->generation);
		if (status == SPARK_STATUS_NOT_FOUND || status == SPARK_STATUS_BUSY) {
			continue;
		}
		if (status == SPARK_STATUS_OK) {
			status = SparkKvCacheArenaMarkBlockDirty(arena, page);
		}
		if (status == SPARK_STATUS_OK) {
			cache->backing_reclaim_count++;
		}
		SPARK_RETURN(status);
	}
	return kvpc_evict_except(cache, protected_pages, protected_count);
}

static void kvpc_backing_note(SparkKvPageCache *cache, SparkStatus status, uint32_t backing_full)
{
	if (status == SPARK_STATUS_OK) {
		cache->backing_full_logged = 0u;
		return;
	}
	if (status != SPARK_STATUS_CAPACITY_EXCEEDED || backing_full == 0u) {
		return;
	}
	cache->backing_full_count++;
	if (cache->backing_full_logged == 0u) {
		SparkKvPageStore sample;
		uint32_t ok = (cache->page_store != 0 &&
		               SparkKvPageStoreSample(cache->page_store, &sample) == SPARK_STATUS_OK)
			? 1u : 0u;
		uint32_t bpages = ok != 0u ? sample.backing_page_count : 0u;
		uint64_t bcap = ok != 0u ? (uint64_t)sample.logical_page_capacity : 0u;
		fprintf(
		    stderr,
		    "KV-BACKING-FULL backing_pages=%" PRIu32 " capacity=%" PRIu64 " reclaimed=%" PRIu64 "\n",
		    bpages, bcap, cache->backing_reclaim_count);
	}
	cache->backing_full_logged = 1u;
}

static SparkStatus kvpc_acquire_entry(SparkKvPageCache *cache, uint32_t *entry_index_out)
{
	SparkKvPageCacheEntry *entry;
	uint32_t entry_index = cache->free_entry_head;
	if (entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		SparkStatus status = kvpc_evict_except(cache, 0, 0u);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		entry_index = cache->free_entry_head;
	}
	if (entry_index >= cache->entry_capacity) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	entry = &cache->entries[entry_index];
	cache->free_entry_head = entry->free_next;
	memset(entry, 0, sizeof(*entry));
	kvpc_reset_entry_links(entry, SPARK_KV_PAGE_CACHE_NO_INDEX);
	*entry_index_out = entry_index;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_prefetch_relieved(
    SparkKvPageCache *cache,
    const uint32_t *pages,
    uint32_t page_count,
    uint32_t page)
{
	uint64_t before = cache->kv_cache_arena->park_backing_full_count;
	uint64_t stalls = cache->kv_cache_arena->park_stall_count;
	uint32_t backing_full = 0u;
	SparkStatus status = SparkKvPageStorePrefetch(cache->page_store, cache->kv_cache_arena, pages[page]);
	while (status == SPARK_STATUS_CAPACITY_EXCEEDED &&
	       cache->kv_cache_arena->park_backing_full_count != before) {
		backing_full = 1u;
		before = cache->kv_cache_arena->park_backing_full_count;
		if (kvpc_relieve_backing(cache, pages, page_count) != SPARK_STATUS_OK) {
			break;
		}
		status = SparkKvPageStorePrefetch(cache->page_store, cache->kv_cache_arena, pages[page]);
	}
	if (status == SPARK_STATUS_IO_ERROR && cache->kv_cache_arena->park_stall_count != stalls &&
	    kvpc_discard_over_spill(cache, 1u) != 0u) {
		status = SparkKvPageStorePrefetch(cache->page_store, cache->kv_cache_arena, pages[page]);
	}
	kvpc_backing_note(cache, status, backing_full);
	return status;
}

static SparkStatus kvpc_ensure_resident(
    SparkKvPageCache *cache,
    const uint32_t *logical_page_indices,
    uint32_t logical_page_count)
{
	SparkKvCacheBlockView view;
	SparkStatus result = SPARK_STATUS_OK;
	SparkStatus status;
	uint32_t page;
	if (cache->page_store != 0) {
		status = SparkKvPageStoreProgress(
		    cache->page_store, cache->kv_cache_arena, cache->page_store->transfer_capacity);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	for (page = 0u; page < logical_page_count; page++) {
		status = SparkKvCacheArenaResolveBlock(
		    cache->kv_cache_arena, logical_page_indices[page], &view);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		if ((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u) {
			continue;
		}
		if (cache->page_store == 0) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		status = kvpc_prefetch_relieved(cache, logical_page_indices, logical_page_count, page);
		if (status == SPARK_STATUS_BUSY) {
			result = SPARK_STATUS_BUSY;
		} else if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	return result;
}
