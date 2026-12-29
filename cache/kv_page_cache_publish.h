#pragma once

#include "kv_page_cache_lane.h"

static void kvpc_shift_mut(const SparkKvPageCache *cache, SparkKvPageCacheSequence *sequence)
{
	uint32_t index;
	if (sequence->mutable_page_count <= 1u) {
		sequence->mutable_logical_page_index = SPARK_KV_CACHE_NO_BLOCK;
		sequence->mutable_first_token_index = 0u;
		sequence->mutable_page_count = 0u;
		return;
	}
	sequence->mutable_logical_page_index = sequence->mutable_following_pages[0];
	for (index = 1u; index + 1u < sequence->mutable_page_count; index++) {
		sequence->mutable_following_pages[index - 1u] = sequence->mutable_following_pages[index];
	}
	sequence->mutable_first_token_index += cache->kv_cache_arena->block_token_count;
	sequence->mutable_page_count--;
}

static uint32_t kvpc_mut_parent(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence)
{
	uint32_t parent = sequence->terminal_entry_index;
	if (parent != SPARK_KV_PAGE_CACHE_NO_INDEX &&
	    cache->entries[parent].token_count > sequence->mutable_first_token_index) {
		parent = cache->entries[parent].parent_entry_index;
	}
	return parent;
}

static void kvpc_pub_shared(SparkKvPageCache *cache, uint32_t entry_index)
{
	const SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	SparkKvSharedIndexView parent_view;
	uint64_t parent_generation = 0u;
	uint32_t parent_slot = SPARK_KV_SHARED_NO_SLOT;
	uint32_t slot = kvpc_shared_slot(cache, entry->logical_page_index);
	if (slot == SPARK_KV_SHARED_NO_SLOT ||
	    (entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) != 0u ||
	    SparkKvSharedIndexWriting(cache->shared_index, slot) == 0u) {
		return;
	}
	if (entry->parent_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		uint32_t parent_page = cache->entries[entry->parent_entry_index].logical_page_index;
		parent_slot = kvpc_shared_slot(cache, parent_page);
		if (parent_slot == SPARK_KV_SHARED_NO_SLOT ||
		    SparkKvSharedIndexRead(cache->shared_index, parent_slot, &parent_view) == 0u ||
		    parent_view.generation != cache->shared_generations[parent_page]) {
			return;
		}
		parent_generation = parent_view.generation;
	} else if (entry->token_count > cache->kv_cache_arena->block_token_count) {
		return;
	}
	if (SparkKvSharedIndexPublish(
	        cache->shared_index, slot, entry->identity.sha256,
	        entry->token_count, parent_slot, parent_generation) == SPARK_STATUS_OK) {
		cache->shared_published_count++;
	}
}

static SparkStatus kvpc_pub_new(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t token_count,
    const SparkModelDriverCacheIdentity *identity)
{
	SparkKvPageCacheEntry *entry;
	uint32_t entry_index = SPARK_KV_PAGE_CACHE_NO_INDEX;
	uint32_t parent;
	SparkStatus status = kvpc_acquire_entry(cache, &entry_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	parent = kvpc_mut_parent(cache, sequence);
	if (parent != sequence->terminal_entry_index) {
		kvpc_deref(cache, sequence->terminal_entry_index);
		if (parent != SPARK_KV_PAGE_CACHE_NO_INDEX) {
			kvpc_ref(cache, parent);
		}
	}
	entry = &cache->entries[entry_index];
	entry->flags = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID |
	    (identity == 0 ? SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE : 0u);
	entry->token_count = token_count;
	entry->page_count = (token_count - 1u) / cache->kv_cache_arena->block_token_count + 1u;
	entry->parent_entry_index = parent;
	entry->logical_page_index = sequence->mutable_logical_page_index;
	entry->reference_count = 1u;
	entry->priority = cache->admission_priority;
	if (identity != 0) {
		entry->identity = *identity;
	} else {
		memset(&entry->identity, 0, sizeof(entry->identity));
	}
	if (cache->entry_indices_by_logical_page[entry->logical_page_index] !=
	    SPARK_KV_PAGE_CACHE_NO_INDEX) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	cache->entry_indices_by_logical_page[entry->logical_page_index] = entry_index;
	cache->epoch++;
	entry->last_used_epoch = cache->epoch;
	entry->used_seconds = kvpc_wall_sec();
	entry->hash_next = SPARK_KV_PAGE_CACHE_NO_INDEX;
	if (identity != 0) {
		uint32_t bucket = kvpc_bucket(cache, &entry->identity, entry->token_count);
		entry->hash_next = cache->hash_bucket_heads[bucket];
		cache->hash_bucket_heads[bucket] = entry_index;
	}
	sequence->terminal_entry_index = entry_index;
	kvpc_shift_mut(cache, sequence);
	cache->published_page_count++;
	kvpc_pub_shared(cache, entry_index);
	if (identity != 0 && kvpc_take_unread(cache, identity, token_count) != 0u) {
		kvpc_mark_reused(cache, entry_index);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_pub_dedup(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t entry_index)
{
	SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	SparkStatus status;
	if (entry->parent_entry_index != kvpc_mut_parent(cache, sequence)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	status = kvpc_release_mut(cache, sequence);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (sequence->terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (cache->entries[sequence->terminal_entry_index].reference_count == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		kvpc_deref(cache, sequence->terminal_entry_index);
	}
	kvpc_ref(cache, entry_index);
	sequence->terminal_entry_index = entry_index;
	cache->deduplicated_page_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_rekey_state(
    SparkKvPageCache *cache,
    uint32_t from_page,
    uint32_t entry_index)
{
	SparkKvPageCacheEntry *entry = &cache->entries[entry_index];
	SparkStatus status = SparkKvPageStoreRekey(
	    cache->state_store,
	    from_page, cache->kv_cache_arena->blocks[from_page].generation,
	    entry->logical_page_index,
	    cache->kv_cache_arena->blocks[entry->logical_page_index].generation);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	entry->flags &= ~SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS;
	cache->state_rekeyed_count++;
	if (cache->snapshot != 0 && kvpc_entry_unsaved(cache, entry_index) != 0u &&
	    kvpc_save_pending(cache->snapshot, entry_index) == 0u) {
		(void)kvpc_save_push(cache, entry_index);
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_pub_sealed(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence,
    const SparkModelDriverCacheLane *lane)
{
	if (sequence->mutable_logical_page_index != SPARK_KV_CACHE_NO_BLOCK ||
	    sequence->terminal_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return 0u;
	}
	if (cache->state_store != 0 &&
	    (lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS) == 0u) {
		return 0u;
	}
	return kvpc_find_const(cache, &lane->publish_identity, lane->publish_token_count) ==
	    sequence->terminal_entry_index ? 1u : 0u;
}

static SparkStatus kvpc_try_rekey_dedup(
    SparkKvPageCache *cache,
    uint32_t from_page,
    uint32_t entry_index,
    uint32_t stateless,
    uint32_t *rekeyed_out)
{
	SparkStatus status;
	*rekeyed_out = 0u;
	if (stateless != 0u || cache->state_store == 0 ||
	    (cache->entries[entry_index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS) == 0u) {
		return SPARK_STATUS_OK;
	}
	status = kvpc_rekey_state(cache, from_page, entry_index);
	if (status == SPARK_STATUS_OK) {
		*rekeyed_out = 1u;
		return SPARK_STATUS_OK;
	}
	if (status == SPARK_STATUS_NOT_FOUND || status == SPARK_STATUS_BUSY) {
		cache->stateful_dedup_lost_count++;
		return SPARK_STATUS_OK;
	}
	return status;
}

static uint32_t kvpc_pub_parent_ok(
    const SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence,
    uint32_t expected_parent_count)
{
	uint32_t parent = kvpc_mut_parent(cache, sequence);
	if (sequence->mutable_first_token_index != expected_parent_count) {
		return 0u;
	}
	if ((parent == SPARK_KV_PAGE_CACHE_NO_INDEX) != (expected_parent_count == 0u)) {
		return 0u;
	}
	if (parent != SPARK_KV_PAGE_CACHE_NO_INDEX &&
	    cache->entries[parent].token_count != expected_parent_count) {
		return 0u;
	}
	return 1u;
}

static SparkStatus kvpc_pub_existing(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t entry_index,
    uint32_t stateless)
{
	uint32_t rekeyed = 0u;
	SparkStatus status;
	kvpc_mark_reused(cache, entry_index);
	status = kvpc_try_rekey_dedup(
	    cache, sequence->mutable_logical_page_index, entry_index, stateless, &rekeyed);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	status = kvpc_pub_dedup(cache, sequence, entry_index);
	if (status == SPARK_STATUS_OK && rekeyed != 0u) {
		status = kvpc_retain_states(cache, entry_index);
	}
	SPARK_RETURN(status);
}

static SparkStatus kvpc_pub_mut(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    const SparkModelDriverCacheLane *lane)
{
	uint32_t blk_tok = cache->kv_cache_arena->block_token_count;
	uint32_t expected_parent_count;
	uint32_t entry_index;
	uint32_t stateless;
	SparkStatus status;
	if (kvpc_pub_sealed(cache, sequence, lane) != 0u) {
		return SPARK_STATUS_OK;
	}
	if (sequence->mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK ||
	    lane->publish_token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	stateless = (cache->state_store != 0 &&
	             (lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS) != 0u) ? 1u : 0u;
	if (cache->state_store != 0 && stateless == 0u) {
		uint32_t pg = sequence->mutable_logical_page_index;
		status = SparkKvPageStoreValidateRecord(
		    cache->state_store, pg, cache->kv_cache_arena->blocks[pg].generation);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	expected_parent_count = ((lane->publish_token_count - 1u) / blk_tok) * blk_tok;
	if (kvpc_pub_parent_ok(cache, sequence, expected_parent_count) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	entry_index = kvpc_find_entry(cache, &lane->publish_identity, lane->publish_token_count, 0u);
	if (entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return kvpc_pub_existing(cache, sequence, entry_index, stateless);
	}
	status = kvpc_pub_new(cache, sequence, lane->publish_token_count, &lane->publish_identity);
	if (status == SPARK_STATUS_OK && stateless != 0u) {
		cache->entries[sequence->terminal_entry_index].flags |=
		    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS;
	} else if (status == SPARK_STATUS_OK && cache->state_store != 0) {
		status = kvpc_retain_states(cache, sequence->terminal_entry_index);
	}
	SPARK_RETURN(status);
}

static SparkStatus kvpc_seal_dedup(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t entry_index)
{
	SparkStatus status;
	if (cache->entries[entry_index].parent_entry_index != kvpc_mut_parent(cache, sequence)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	status = kvpc_discard_page(cache, sequence->mutable_logical_page_index);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (sequence->terminal_entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		if (cache->entries[sequence->terminal_entry_index].reference_count == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		kvpc_deref(cache, sequence->terminal_entry_index);
	}
	kvpc_ref(cache, entry_index);
	sequence->terminal_entry_index = entry_index;
	kvpc_shift_mut(cache, sequence);
	cache->deduplicated_page_count++;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_seal_one(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t sealed)
{
	const SparkModelDriverCacheIdentity *identity;
	uint32_t token_count;
	uint32_t entry_index;
	uint32_t stateless = 0u;
	uint32_t rekeyed = 0u;
	SparkStatus status;
	if (cache->state_store != 0) {
		uint32_t pg = sequence->mutable_logical_page_index;
		status = SparkKvPageStoreValidateRecord(
		    cache->state_store, pg, cache->kv_cache_arena->blocks[pg].generation);
		if (status == SPARK_STATUS_NOT_FOUND) {
			stateless = 1u;
		} else if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	token_count = sequence->mutable_first_token_index + cache->kv_cache_arena->block_token_count;
	identity = sealed < (sequence->mutable_block_identity_count & 0xFFFFu)
		? &sequence->mutable_block_identities[sealed] : 0;
	entry_index = identity != 0
		? kvpc_find_entry(cache, identity, token_count, 0u) : SPARK_KV_PAGE_CACHE_NO_INDEX;
	if (entry_index != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		kvpc_mark_reused(cache, entry_index);
		status = kvpc_try_rekey_dedup(
		    cache, sequence->mutable_logical_page_index, entry_index, stateless, &rekeyed);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
		status = kvpc_seal_dedup(cache, sequence, entry_index);
		if (status == SPARK_STATUS_OK && rekeyed != 0u) {
			status = kvpc_retain_states(cache, entry_index);
		}
		return status;
	}
	status = kvpc_pub_new(cache, sequence, token_count, identity);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	if (stateless != 0u) {
		cache->entries[sequence->terminal_entry_index].flags |=
		    SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS;
		return SPARK_STATUS_OK;
	}
	return cache->state_store != 0
		? kvpc_retain_states(cache, sequence->terminal_entry_index) : SPARK_STATUS_OK;
}

static SparkStatus kvpc_seal_mut(
    SparkKvPageCache *cache,
    SparkKvPageCacheSequence *sequence,
    uint32_t count)
{
	uint32_t sealed;
	if (count > sequence->mutable_page_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (sealed = 0u; sealed < count; sealed++) {
		SparkStatus status = kvpc_seal_one(cache, sequence, sealed);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	sequence->mutable_block_identity_count = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_mark_written(
    SparkKvPageCache *cache,
    const SparkKvPageCacheSequence *sequence)
{
	uint32_t index;
	for (index = 0u; index < sequence->mutable_page_count; index++) {
		uint32_t page = kvpc_mut_page(sequence, index);
		SparkStatus status;
		if (page < cache->kv_cache_arena->logical_block_count &&
		    (cache->kv_cache_arena->blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u) {
			continue;
		}
		if (cache->page_store != 0 && page < cache->kv_cache_arena->logical_block_count) {
			status = SparkKvPageStoreSupersede(
			    cache->page_store, page, cache->kv_cache_arena->blocks[page].generation);
			if (status != SPARK_STATUS_OK) {
				SPARK_RETURN(status);
			}
		}
		status = SparkKvCacheArenaMarkBlockDirty(cache->kv_cache_arena, page);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_complete_args_ok(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane)
{
	const SparkKvPageCacheSequence *sequence;
	const uint32_t bad_flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE |
	    SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
	if (kvpc_valid(cache) == 0u || SparkModelDriverCacheLaneIsValid(lane) == 0u) {
		return 0u;
	}
	if ((lane->flags & bad_flags) != 0u ||
	    lane->resident_sequence_slot >= cache->sequence_capacity) {
		return 0u;
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	return (sequence->sequence_id == lane->sequence_id &&
	        kvpc_seq_at(sequence, lane->sequence_position) != 0u) ? 1u : 0u;
}

SparkStatus SparkPcacheCompleteLane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane)
{
	SparkKvPageCacheSequence *sequence;
	if (kvpc_complete_args_ok(cache, lane) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	if (lane->context_token_count != lane->sequence_position) {
		SparkStatus status;
		if (sequence->mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		status = kvpc_mark_written(cache, sequence);
		if (status == SPARK_STATUS_OK) {
			status = kvpc_seal_mut(cache, sequence, sequence->mutable_page_count - 1u);
		}
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH) != 0u) {
		SparkStatus status;
		if (lane->publish_token_count != lane->context_token_count) {
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		}
		status = kvpc_pub_mut(cache, sequence, lane);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	sequence->next_token_position = lane->context_token_count;
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_verify_args_ok(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint64_t kept)
{
	if (kvpc_valid(cache) == 0u || SparkModelDriverCacheLaneIsValid(lane) == 0u) {
		return 0u;
	}
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) == 0u ||
	    lane->resident_sequence_slot >= cache->sequence_capacity) {
		return 0u;
	}
	return (kept > lane->sequence_position && kept <= lane->context_token_count) ? 1u : 0u;
}

SparkStatus SparkPcacheCompleteVerify(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint64_t kept_context_token_count)
{
	SparkKvPageCacheSequence *sequence;
	uint32_t block;
	uint32_t first;
	uint32_t full;
	uint32_t keep;
	uint32_t identities;
	SparkStatus status;
	if (kvpc_verify_args_ok(cache, lane, kept_context_token_count) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	sequence = &cache->sequences[lane->resident_sequence_slot];
	block = cache->kv_cache_arena->block_token_count;
	first = sequence->mutable_first_token_index;
	if (sequence->sequence_id != lane->sequence_id ||
	    kvpc_seq_at(sequence, lane->sequence_position) == 0u ||
	    sequence->mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK ||
	    first != ((uint32_t)lane->sequence_position / block) * block) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	full = ((uint32_t)kept_context_token_count - first) / block;
	keep = full + (((uint32_t)kept_context_token_count - first) % block != 0u ? 1u : 0u);
	identities = sequence->mutable_block_identity_count & 0xFFFFu;
	if (keep > sequence->mutable_page_count || full > identities) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = kvpc_trim_mut(cache, sequence, keep);
	sequence->mutable_block_identity_count = identities;
	if (status == SPARK_STATUS_OK) {
		status = kvpc_mark_written(cache, sequence);
	}
	if (status == SPARK_STATUS_OK) {
		status = kvpc_seal_mut(cache, sequence, full);
	}
	sequence->mutable_block_identity_count = 0u;
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	sequence->next_token_position = (uint32_t)kept_context_token_count;
	return SPARK_STATUS_OK;
}
