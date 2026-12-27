#ifndef SPARKPIPE_STAGE_KV_RECURRENT_H
#define SPARKPIPE_STAGE_KV_RECURRENT_H

#include "stage_kv_pool.h"

static uint8_t *KvLaneState(const SparkStageKvBinding *binding, uint32_t slot)
{
	return (uint8_t *)binding->lane_state_slots[slot].host;
}

static void KvFreeBuffers(SparkDeviceBuffer *buffers, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		KvBindRelease(&buffers[i]);
}

static void KvLaneForgets(SparkStageKvBinding *binding, uint32_t slot)
{
	binding->lane_held_pages[slot] = SPARK_KV_CACHE_NO_BLOCK;
}

static void KvReclaimStagedSlot(SparkStageKvBinding *binding, uint32_t slot)
{
	if ( binding->lane_staged_in_map == 0 || slot >= binding->resident_sequence_capacity )
		return;
	if ( binding->lane_staged_in_map[slot] == 0u )
		return;
	binding->lane_staged_in_map[slot] = 0u;
#if defined(MADV_DONTNEED)
	if ( binding->staged_map != 0 && binding->staged_slot_stride != 0u ) {
		uint8_t *addr = binding->staged_map + (uint64_t)slot * binding->staged_slot_stride;
		(void)madvise(addr, (size_t)binding->staged_slot_stride, MADV_DONTNEED);
	}
#endif
}

static void KvReclaimAllStaged(SparkStageKvBinding *binding)
{
	for ( uint32_t slot = 0u; slot < binding->resident_sequence_capacity; ++slot ) {
		if ( binding->lane_state_in_use == 0 || binding->lane_state_in_use[slot] == 0u ) {
			KvReclaimStagedSlot(binding, slot);
			KvLaneForgets(binding, slot);
		}
	}
}

static uint32_t KvBounceSlotBusy(const SparkStageKvBinding *binding, uint32_t slot, uint32_t force)
{
	if ( binding->lane_state_in_use[slot] != 0u )
		return 1u;
	if ( force != 0u )
		return 0u;
	if ( binding->lane_staged_in_map != 0 && binding->lane_staged_in_map[slot] != 0u )
		return 1u;
	return atomic_load_explicit(&binding->lane_bound[slot], memory_order_acquire) != 0u ? 1u : 0u;
}

static uint32_t KvTrimStagedBounce(SparkStageKvBinding *binding, uint32_t force,
	SparkDeviceBuffer *doomed, uint32_t capacity)
{
	if ( binding->recurrent.lane_bytes == 0u )
		return 0u;
	for ( uint32_t slot = 0u; slot < binding->resident_sequence_capacity; ++slot ) {
		if ( KvBounceSlotBusy(binding, slot, force) != 0u )
			return 0u;
	}
	uint32_t count = 0u;
	for ( uint32_t s = 0u; s < SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS && count < capacity; ++s ) {
		if ( binding->staged_bounce[s].host == 0 )
			continue;
		doomed[count++] = binding->staged_bounce[s];
		memset(&binding->staged_bounce[s], 0, sizeof(binding->staged_bounce[s]));
	}
	return count;
}

static uint32_t KvActiveBoundCount(const SparkStageKvBinding *binding)
{
	uint32_t bound = 0u;
	for ( uint32_t slot = 0u; slot < binding->resident_sequence_capacity; ++slot ) {
		if ( atomic_load_explicit(&binding->lane_bound[slot], memory_order_acquire) != 0u )
			bound++;
	}
	return bound;
}

static uint32_t KvStateKeepLimit(const SparkStageKvBinding *binding)
{
	const uint32_t bound = KvActiveBoundCount(binding);
	uint32_t keep = SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS;
	if ( bound + SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS > keep )
		keep = bound + SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS;
	if ( binding->state_slot_count > 2u && keep > binding->state_slot_count - 2u )
		keep = binding->state_slot_count - 2u;
	return keep;
}

static void KvTrimStateStore(SparkStageKvBinding *binding, uint32_t keep_limit)
{
	if ( binding->recurrent.lane_bytes < SPARK_STAGE_KV_STATE_TRIM_MIN_BYTES )
		return;
	for ( uint32_t i = 0u; i < SPARK_STAGE_KV_RESTORE_SLOTS; ++i ) {
		if ( binding->restores[i].state != SPARK_STAGE_KV_RESTORE_FREE )
			return;
	}
	while ( binding->state_store.backing_page_count > keep_limit ) {
		if ( SparkKvPageCacheDemoteState(&binding->page_cache, 0, 0u) != SPARK_STATUS_OK )
			break;
	}
}

static void *KvCopySliceMain(void *context)
{
	SparkStageKvCopySlice *slice = (SparkStageKvCopySlice *)context;
	memcpy(slice->destination, slice->source, slice->bytes);
	return 0;
}

static void KvParallelCopy(uint8_t *destination, const uint8_t *source, uint64_t bytes)
{
	if ( bytes < SPARK_STAGE_KV_STAGED_MAP_MIN_BYTES ) {
		memcpy(destination, source, (size_t)bytes);
		return;
	}
	pthread_t threads[SPARK_STAGE_KV_COPY_THREADS - 1u];
	SparkStageKvCopySlice slices[SPARK_STAGE_KV_COPY_THREADS];
	const uint64_t stride = (bytes + SPARK_STAGE_KV_COPY_THREADS - 1u) / SPARK_STAGE_KV_COPY_THREADS;
	for ( uint32_t i = 0u; i < SPARK_STAGE_KV_COPY_THREADS; ++i ) {
		const uint64_t begin = (uint64_t)i * stride;
		const uint64_t rem = begin < bytes ? bytes - begin : 0u;
		slices[i].destination = destination + begin;
		slices[i].source = source + begin;
		slices[i].bytes = (size_t)(rem < stride ? rem : stride);
	}
	uint32_t started = 0u;
	for ( uint32_t i = 1u; i < SPARK_STAGE_KV_COPY_THREADS && slices[i].bytes != 0u; ++i ) {
		if ( pthread_create(&threads[started], 0, KvCopySliceMain, &slices[i]) != 0 )
			memcpy(slices[i].destination, slices[i].source, slices[i].bytes);
		else
			started++;
	}
	if ( slices[0].bytes != 0u )
		memcpy(slices[0].destination, slices[0].source, slices[0].bytes);
	for ( uint32_t i = 0u; i < started; ++i )
		(void)pthread_join(threads[i], 0);
}

static SparkStatus KvPinBatchUnlocked(SparkStageKvBinding *binding, SparkDeviceBuffer *fresh,
	uint32_t missing_count, uint32_t site, uint64_t *held)
{
	uint32_t allocated = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	KvBindUnlock(binding, site, *held);
	for ( uint32_t i = 0u; i < missing_count && status == SPARK_STATUS_OK; ++i ) {
		status = KvBindPin(binding, &fresh[i], binding->recurrent.lane_bytes);
		if ( status == SPARK_STATUS_OK )
			allocated++;
	}
	if ( status != SPARK_STATUS_OK )
		KvFreeBuffers(fresh, allocated);
	(void)KvBindLock(binding, held);
	return status;
}

static void KvFreeExtrasUnlocked(SparkStageKvBinding *binding, SparkDeviceBuffer *extra,
	uint32_t extra_count, uint32_t site, uint64_t *held)
{
	if ( extra_count == 0u )
		return;
	KvBindUnlock(binding, site, *held);
	KvFreeBuffers(extra, extra_count);
	(void)KvBindLock(binding, held);
}

static SparkStatus KvAcquireStagedBounce(SparkStageKvBinding *binding, uint32_t need,
	uint32_t site, uint64_t *held, SparkDeviceBuffer *out)
{
	SparkDeviceBuffer fresh[SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS];
	SparkDeviceBuffer extra[SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS];
	uint32_t missing[SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS];
	uint32_t missing_count = 0u;
	uint32_t extra_count = 0u;
	if ( need > SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS )
		need = SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS;
	for ( uint32_t i = 0u; i < need; ++i ) {
		if ( binding->staged_bounce[i].host == 0 )
			missing[missing_count++] = i;
	}
	if ( missing_count != 0u ) {
		const SparkStatus st = KvPinBatchUnlocked(binding, fresh, missing_count, site, held);
		if ( st != SPARK_STATUS_OK )
			SPARK_RETURN(st);
		for ( uint32_t i = 0u; i < missing_count; ++i ) {
			const uint32_t slot = missing[i];
			if ( binding->staged_bounce[slot].host == 0 )
				binding->staged_bounce[slot] = fresh[i];
			else
				extra[extra_count++] = fresh[i];
		}
		KvFreeExtrasUnlocked(binding, extra, extra_count, site, held);
	}
	for ( uint32_t i = 0u; i < need; ++i )
		out[i] = binding->staged_bounce[i];
	return SPARK_STATUS_OK;
}

static uint32_t KvStateSlotEvictable(const SparkStageKvBinding *b, uint32_t slot)
{
	if ( b->lane_state_slots[slot].host == 0 || b->lane_state_in_use[slot] != 0u )
		return 0u;
	if ( b->lanes[slot].phase != SPARK_KV_LANE_TRANSACTION_EMPTY || b->lane_state_flags[slot] != 0u )
		return 0u;
	if ( b->lane_staged_pages[slot] != SPARK_KV_CACHE_NO_BLOCK )
		return 0u;
	return atomic_load_explicit(&b->lane_bound[slot], memory_order_acquire) == 0u ? 1u : 0u;
}

static uint32_t KvFindStateVictim(const SparkStageKvBinding *b)
{
	uint32_t victim = b->resident_sequence_capacity;
	for ( uint32_t slot = 0u; slot < b->resident_sequence_capacity; ++slot ) {
		if ( KvStateSlotEvictable(b, slot) == 0u )
			continue;
		if ( victim == b->resident_sequence_capacity ||
			b->lane_state_use_epoch[slot] < b->lane_state_use_epoch[victim] )
			victim = slot;
	}
	return victim;
}

static uint32_t KvTrimLaneStates(SparkStageKvBinding *binding, uint32_t keep_limit,
	SparkDeviceBuffer *doomed, uint32_t capacity)
{
	uint32_t count = 0u;
	if ( binding->recurrent.lane_bytes == 0u || binding->lane_state_slots == 0 )
		return 0u;
	while ( binding->lane_state_allocated_count > keep_limit && count < capacity ) {
		const uint32_t victim = KvFindStateVictim(binding);
		if ( victim == binding->resident_sequence_capacity )
			break;
		KvLaneForgets(binding, victim);
		doomed[count++] = binding->lane_state_slots[victim];
		memset(&binding->lane_state_slots[victim], 0, sizeof(binding->lane_state_slots[victim]));
		binding->lane_state_use_epoch[victim] = 0u;
		binding->lane_state_allocated_count--;
	}
	return count;
}

static void KvReleaseStatesUse(SparkStageKvBinding *binding, const uint32_t *slots, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		binding->lane_state_in_use[slots[i]]--;
}

static uint32_t KvMarkMissingStates(SparkStageKvBinding *b, const uint32_t *slots,
	uint32_t count, uint32_t missing[SPARK_STAGE_KV_RESTORE_SLOTS])
{
	uint32_t missing_count = 0u;
	for ( uint32_t i = 0u; i < count; ++i ) {
		const uint32_t slot = slots[i];
		b->lane_state_in_use[slot]++;
		b->lane_state_use_epoch[slot] = ++b->lane_state_epoch;
		if ( b->lane_state_slots[slot].host != 0 )
			continue;
		uint32_t scan = 0u;
		while ( scan < missing_count && missing[scan] != slot )
			scan++;
		if ( scan == missing_count )
			missing[missing_count++] = slot;
	}
	return missing_count;
}

static SparkStatus KvAcquireLaneStates(SparkStageKvBinding *binding, const uint32_t *slots,
	uint32_t count, uint32_t site, uint64_t *held)
{
	SparkDeviceBuffer fresh[SPARK_STAGE_KV_RESTORE_SLOTS];
	SparkDeviceBuffer extra[SPARK_STAGE_KV_RESTORE_SLOTS];
	uint32_t missing[SPARK_STAGE_KV_RESTORE_SLOTS];
	uint32_t extra_count = 0u;
	const uint32_t missing_count = KvMarkMissingStates(binding, slots, count, missing);
	if ( missing_count == 0u )
		return SPARK_STATUS_OK;
	const SparkStatus st = KvPinBatchUnlocked(binding, fresh, missing_count, site, held);
	if ( st != SPARK_STATUS_OK ) {
		KvReleaseStatesUse(binding, slots, count);
		SPARK_RETURN(st);
	}
	for ( uint32_t i = 0u; i < missing_count; ++i ) {
		const uint32_t slot = missing[i];
		if ( binding->lane_state_slots[slot].host == 0 ) {
			binding->lane_state_slots[slot] = fresh[i];
			binding->lane_state_allocated_count++;
		} else {
			extra[extra_count++] = fresh[i];
		}
	}
	KvFreeExtrasUnlocked(binding, extra, extra_count, site, held);
	return SPARK_STATUS_OK;
}

static uint32_t KvTerminalMutablePage(const SparkKvPageCacheSequence *seq)
{
	return seq->mutable_page_count <= 1u
		? seq->mutable_logical_page_index
		: seq->mutable_following_pages[seq->mutable_page_count - 2u];
}

static void KvClearSlotStates(SparkStageKvBinding *binding, const uint32_t *slots,
	uint32_t count, uint8_t mask)
{
	if ( binding->recurrent.lane_bytes == 0u )
		return;
	for ( uint32_t i = 0u; i < count; ++i ) {
		if ( slots[i] < binding->resident_sequence_capacity )
			binding->lane_state_flags[slots[i]] &= (uint8_t)~mask;
	}
}

static void KvClearLaneStates(SparkStageKvBinding *binding,
	const SparkModelDriverCacheLane *lanes, uint32_t count, uint8_t mask)
{
	if ( binding->recurrent.lane_bytes == 0u )
		return;
	for ( uint32_t i = 0u; i < count; ++i ) {
		const uint32_t slot = lanes[i].resident_sequence_slot;
		if ( slot < binding->resident_sequence_capacity )
			binding->lane_state_flags[slot] &= (uint8_t)~mask;
	}
}

static void KvAbortPrepared(SparkStageKvBinding *binding,
	const SparkModelDriverAdmissionRequest *request)
{
	SparkModelDriverAdmissionRequest abort_req = *request;
	abort_req.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT;
	(void)SparkKvLaneTransactionsAdmit(&binding->transactions, &abort_req);
	KvClearLaneStates(binding, request->cache_lanes, request->cache_lane_count, 0xffu);
}

static uint32_t KvCowPageValid(const SparkStageKvBinding *b, uint32_t slot)
{
	const SparkKvLaneTransaction *owner = &b->lanes[slot];
	const uint32_t cow_idx = owner->lane.sequence_position / b->block_token_count;
	const uint32_t mut = b->page_cache.sequences[slot].mutable_logical_page_index;
	if ( owner->lane.sequence_position % b->block_token_count == 0u )
		return 0u;
	if ( mut >= b->logical_page_count || cow_idx >= owner->page_count )
		return 0u;
	if ( b->logical_pages[(uint64_t)slot * b->pages_per_sequence + cow_idx] != mut )
		return 0u;
	return b->blocks[mut].residency_reference_count != 0u ? 1u : 0u;
}

static const char *KvRestoreBadReason(const SparkStageKvBinding *b, uint32_t slot, uint32_t *page_out)
{
	const SparkKvLaneTransaction *owner = &b->lanes[slot];
	const SparkKvPageCache *cache = &b->page_cache;
	const uint32_t entry = cache->sequences[slot].terminal_entry_index;
	if ( entry >= cache->entry_capacity || cache->entries[entry].reference_count == 0u )
		return "entry";
	if ( cache->entries[entry].token_count != owner->lane.sequence_position ||
		cache->sequences[slot].sequence_id != owner->lane.sequence_id )
		return "entry";
	const uint32_t page = cache->entries[entry].logical_page_index;
	if ( page >= b->logical_page_count || b->blocks[page].reference_count == 0u )
		return "page";
	if ( b->blocks[page].residency_reference_count == 0u && KvCowPageValid(b, slot) == 0u )
		return "copy-on-write";
	*page_out = page;
	return 0;
}

static void KvLaneHolds(SparkStageKvBinding *b, const SparkStageKvStateJob *job)
{
	uint8_t *dst = b->lane_held_digests + (size_t)job->slot * SPARK_KV_PAGE_STORE_DIGEST_BYTES;
	b->lane_held_pages[job->slot] = SPARK_KV_CACHE_NO_BLOCK;
	if ( SparkKvPageStoreRecordDigest(&b->state_store, job->page, job->generation, dst) != SPARK_STATUS_OK )
		return;
	b->lane_held_generations[job->slot] = job->generation;
	b->lane_held_pages[job->slot] = job->page;
}

static uint32_t KvLaneHeld(SparkStageKvBinding *b, const SparkStageKvStateJob *job)
{
	uint8_t stored[SPARK_KV_PAGE_STORE_DIGEST_BYTES];
	if ( b->lane_held_pages[job->slot] != job->page || b->lane_held_generations[job->slot] != job->generation )
		return 0u;
	if ( SparkKvPageStoreRecordDigest(&b->state_store, job->page, job->generation, stored) != SPARK_STATUS_OK )
		return 0u;
	const uint8_t *held = b->lane_held_digests + (size_t)job->slot * SPARK_KV_PAGE_STORE_DIGEST_BYTES;
	return memcmp(stored, held, sizeof(stored)) == 0 ? 1u : 0u;
}

static SparkStatus KvStateRead(SparkStageKvBinding *b, const SparkStageKvStateJob *job)
{
	const uintptr_t dst = (uintptr_t)KvLaneState(b, job->slot);
	SparkStatus st = SparkKvPageStoreReadback(&b->state_store, job->page, job->generation,
		dst, b->recurrent.lane_bytes);
	while ( st == SPARK_STATUS_BUSY ) {
		const SparkStatus wait = SparkKvPageStoreWaitForTransfers(&b->state_store);
		if ( wait != SPARK_STATUS_OK )
			SPARK_RETURN(wait);
		st = SparkKvPageStoreReadback(&b->state_store, job->page, job->generation,
			dst, b->recurrent.lane_bytes);
	}
	SPARK_RETURN(st);
}

static SparkStatus KvStateWriteFrom(SparkStageKvBinding *b, const SparkStageKvStateJob *job,
	const uint8_t *source)
{
	SparkStatus st = SparkKvPageStoreWriteback(&b->state_store, job->page, job->slot,
		job->generation, (uintptr_t)source, b->recurrent.lane_bytes, 0u, 0u);
	while ( st == SPARK_STATUS_BUSY ) {
		const SparkStatus wait = SparkKvPageStoreWaitForTransfers(&b->state_store);
		if ( wait != SPARK_STATUS_OK )
			SPARK_RETURN(wait);
		st = SparkKvPageStoreWriteback(&b->state_store, job->page, job->slot,
			job->generation, (uintptr_t)source, b->recurrent.lane_bytes, 0u, 0u);
	}
	if ( st == SPARK_STATUS_CAPACITY_EXCEEDED )
		return st;
	SPARK_RETURN(st);
}

static uint32_t KvCollectRestores(SparkStageKvBinding *b,
	const SparkModelDriverAdmissionRequest *req, SparkStageKvStateJob *jobs,
	const char **reason_out, uint32_t *slot_out)
{
	uint32_t count = 0u;
	*reason_out = 0;
	for ( uint32_t i = 0u; i < req->cache_lane_count; ++i ) {
		const uint32_t slot = req->cache_lanes[i].resident_sequence_slot;
		if ( SparkKvLaneTransactionPrefixRestorePending(&b->lanes[slot]) == 0u ||
			(b->lane_state_flags[slot] & SPARK_STAGE_KV_LANE_STATE_RESTORE_READY) != 0u )
			continue;
		uint32_t page = 0u;
		const char *reason = KvRestoreBadReason(b, slot, &page);
		if ( reason != 0 ) {
			*reason_out = reason;
			*slot_out = slot;
			return count;
		}
		jobs[count++] = (SparkStageKvStateJob){ slot, page, b->blocks[page].generation, SPARK_STATUS_OK, 0u };
		b->lane_state_flags[slot] |= SPARK_STAGE_KV_LANE_STATE_LOADING;
	}
	return count;
}

static SparkStatus KvApplyRestores(SparkStageKvBinding *b,
	const SparkModelDriverAdmissionRequest *req, const SparkStageKvStateJob *jobs, uint32_t count)
{
	SparkStatus failure = SPARK_STATUS_OK;
	uint32_t misses = 0u;
	for ( uint32_t i = 0u; i < count; ++i ) {
		const SparkStageKvStateJob *job = &jobs[i];
		const uint32_t stale = b->lanes[job->slot].phase != SPARK_KV_LANE_TRANSACTION_PREPARED ||
			b->blocks[job->page].generation != job->generation ? 1u : 0u;
		const SparkStatus rd = stale != 0u ? SPARK_STATUS_VALIDATION_FAILED : job->status;
		b->lane_state_flags[job->slot] &= (uint8_t)~SPARK_STAGE_KV_LANE_STATE_LOADING;
		if ( rd == SPARK_STATUS_OK ) {
			b->lane_state_flags[job->slot] |= SPARK_STAGE_KV_LANE_STATE_RESTORE_READY;
			atomic_fetch_add(&b->recurrent_restores, 1u);
			atomic_fetch_add(&b->recurrent_restore_bytes, b->recurrent.lane_bytes);
		} else if ( rd == SPARK_STATUS_NOT_FOUND || rd == SPARK_STATUS_IO_ERROR ) {
			misses++;
			fprintf(stderr, "%s kv binding state restore miss slot=%u sequence=%" PRIu64 " page=%u "
				"status=%u: the prefix is recomputed\n", b->module_tag, job->slot,
				b->lanes[job->slot].lane.sequence_id, job->page, (uint32_t)rd);
		} else if ( failure == SPARK_STATUS_OK ) {
			failure = rd;
		}
	}
	if ( misses == 0u && failure == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	KvAbortPrepared(b, req);
	if ( failure != SPARK_STATUS_OK )
		SPARK_RETURN(failure);
	SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
}

static void KvSwapHeldSlots(SparkStageKvBinding *b, uint32_t slot, uint32_t donor)
{
	const SparkDeviceBuffer tmp_buf = b->lane_state_slots[slot];
	const uint32_t tmp_page = b->lane_held_pages[slot];
	const uint64_t tmp_gen = b->lane_held_generations[slot];
	const uint64_t tmp_epoch = b->lane_state_use_epoch[slot];
	uint8_t tmp_dig[SPARK_KV_PAGE_STORE_DIGEST_BYTES];
	uint8_t *dig_s = b->lane_held_digests + (size_t)slot * SPARK_KV_PAGE_STORE_DIGEST_BYTES;
	uint8_t *dig_d = b->lane_held_digests + (size_t)donor * SPARK_KV_PAGE_STORE_DIGEST_BYTES;
	memcpy(tmp_dig, dig_s, sizeof(tmp_dig));
	b->lane_state_slots[slot] = b->lane_state_slots[donor];
	b->lane_held_pages[slot] = b->lane_held_pages[donor];
	b->lane_held_generations[slot] = b->lane_held_generations[donor];
	b->lane_state_use_epoch[slot] = b->lane_state_use_epoch[donor];
	memcpy(dig_s, dig_d, sizeof(tmp_dig));
	b->lane_state_slots[donor] = tmp_buf;
	b->lane_held_pages[donor] = tmp_page;
	b->lane_held_generations[donor] = tmp_gen;
	b->lane_state_use_epoch[donor] = tmp_epoch;
	memcpy(dig_d, tmp_dig, sizeof(tmp_dig));
}

static uint32_t KvDonorMatchesJob(const SparkStageKvBinding *b, uint32_t donor,
	const SparkStageKvStateJob *jobs, uint32_t count, uint32_t idx)
{
	if ( donor == jobs[idx].slot || KvStateSlotEvictable(b, donor) == 0u )
		return 0u;
	if ( b->lane_held_pages[donor] != jobs[idx].page ||
		b->lane_held_generations[donor] != jobs[idx].generation )
		return 0u;
	for ( uint32_t c = 0u; c < count; ++c ) {
		if ( jobs[c].slot == donor )
			return 0u;
	}
	return 1u;
}

static void KvAdoptHeldLanes(SparkStageKvBinding *b, const SparkStageKvStateJob *jobs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i ) {
		const uint32_t slot = jobs[i].slot;
		if ( b->lane_state_in_use[slot] != 0u )
			continue;
		if ( b->lane_state_slots[slot].host != 0 && b->lane_held_pages[slot] == jobs[i].page &&
			b->lane_held_generations[slot] == jobs[i].generation )
			continue;
		for ( uint32_t d = 0u; d < b->resident_sequence_capacity; ++d ) {
			if ( KvDonorMatchesJob(b, d, jobs, count, i) != 0u ) {
				KvSwapHeldSlots(b, slot, d);
				break;
			}
		}
	}
}

static uint32_t KvFindPriorRestore(const SparkStageKvStateJob *jobs, uint32_t idx)
{
	for ( uint32_t p = 0u; p < idx; ++p ) {
		if ( jobs[p].status == SPARK_STATUS_OK && jobs[p].page == jobs[idx].page &&
			jobs[p].generation == jobs[idx].generation )
			return p;
	}
	return idx;
}

static uint64_t KvMarkHeldRestores(SparkStageKvBinding *b, SparkStageKvStateJob *jobs, uint32_t count)
{
	uint64_t mask = 0ull;
	for ( uint32_t i = 0u; i < count; ++i ) {
		if ( KvLaneHeld(b, &jobs[i]) != 0u ) {
			mask |= (UINT64_C(1) << i);
			jobs[i].status = SPARK_STATUS_OK;
			atomic_fetch_add(&b->recurrent_restore_skips, 1u);
		} else {
			KvLaneForgets(b, jobs[i].slot);
		}
	}
	return mask;
}

static void KvExecRestoreReads(SparkStageKvBinding *b, SparkStageKvStateJob *jobs,
	uint32_t count, uint64_t reset, uint64_t *held)
{
	const uint64_t held_mask = KvMarkHeldRestores(b, jobs, count);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_ADMIT, *held);
	const uint64_t start = SparkMonotonicNs();
	for ( uint32_t i = 0u; i < count; ++i ) {
		if ( (held_mask & (UINT64_C(1) << i)) != 0ull )
			continue;
		const uint32_t prior = KvFindPriorRestore(jobs, i);
		if ( prior < i ) {
			KvParallelCopy(KvLaneState(b, jobs[i].slot), KvLaneState(b, jobs[prior].slot),
				b->recurrent.lane_bytes);
			jobs[i].status = SPARK_STATUS_OK;
		} else {
			jobs[i].status = KvStateRead(b, &jobs[i]);
		}
	}
	atomic_fetch_add(&b->recurrent_restore_ns, SparkMonotonicNs() - start);
	(void)KvBindLock(b, held);
	for ( uint32_t i = 0u; b->reset_generation == reset && i < count; ++i ) {
		if ( (held_mask & (UINT64_C(1) << i)) == 0ull && jobs[i].status == SPARK_STATUS_OK )
			KvLaneHolds(b, &jobs[i]);
	}
}

static SparkStatus KvRunRestoreBatch(SparkStageKvBinding *b,
	const SparkModelDriverAdmissionRequest *req, SparkStageKvStateJob *jobs,
	uint32_t count, uint64_t *held)
{
	const uint64_t reset = b->reset_generation;
	uint32_t restore_slots[SPARK_STAGE_KV_RESTORE_SLOTS] = {0};
	KvAdoptHeldLanes(b, jobs, count);
	for ( uint32_t i = 0u; i < count; ++i )
		restore_slots[i] = jobs[i].slot;
	const SparkStatus st = KvAcquireLaneStates(b, restore_slots, count,
		SPARK_STAGE_KV_LOCK_SITE_ADMIT, held);
	if ( st != SPARK_STATUS_OK ) {
		for ( uint32_t i = 0u; i < count; ++i )
			b->lane_state_flags[jobs[i].slot] &= (uint8_t)~SPARK_STAGE_KV_LANE_STATE_LOADING;
		KvAbortPrepared(b, req);
		SPARK_RETURN(st);
	}
	if ( b->reset_generation == reset )
		KvExecRestoreReads(b, jobs, count, reset, held);
	KvReleaseStatesUse(b, restore_slots, count);
	if ( b->reset_generation != reset ) {
		for ( uint32_t i = 0u; i < count; ++i ) {
			b->lane_state_flags[jobs[i].slot] = 0u;
			KvLaneForgets(b, jobs[i].slot);
		}
		fprintf(stderr, "%s kv binding refused: state restore for request %" PRIu64 " raced a reset\n",
			b->module_tag, req->request_id);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	return KvApplyRestores(b, req, jobs, count);
}

static SparkStatus KvBindRecurrentAdmit(SparkStageKvBinding *b,
	const SparkModelDriverAdmissionRequest *req, uint64_t *held)
{
	if ( req->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT ||
		(req->frame_flags & SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE) != 0u ) {
		KvClearLaneStates(b, req->cache_lanes, req->cache_lane_count, 0xffu);
		for ( uint32_t i = 0u; i < req->cache_lane_count; ++i ) {
			const uint32_t slot = req->cache_lanes[i].resident_sequence_slot;
			if ( slot < b->resident_sequence_capacity ) {
				b->lane_staged_pages[slot] = SPARK_KV_CACHE_NO_BLOCK;
				KvReclaimStagedSlot(b, slot);
			}
		}
		return SPARK_STATUS_OK;
	}
	if ( req->admission_flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE )
		return SPARK_STATUS_OK;
	SparkStageKvStateJob stack_jobs[SPARK_STAGE_KV_RESTORE_SLOTS];
	if ( req->cache_lane_count > SPARK_STAGE_KV_RESTORE_SLOTS &&
		(req->cache_lane_count > b->resident_sequence_capacity || b->restore_jobs_scratch == 0) ) {
		KvAbortPrepared(b, req);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	SparkStageKvStateJob *jobs = req->cache_lane_count <= SPARK_STAGE_KV_RESTORE_SLOTS
		? stack_jobs : (SparkStageKvStateJob *)b->restore_jobs_scratch;
	if ( req->cache_lane_count != 0u )
		memset(jobs, 0, (size_t)req->cache_lane_count * sizeof(*jobs));
	const char *reason = 0;
	uint32_t bad_slot = 0u;
	const uint32_t count = KvCollectRestores(b, req, jobs, &reason, &bad_slot);
	if ( reason != 0 ) {
		KvAbortPrepared(b, req);
		fprintf(stderr, "%s kv binding refused: restore slot=%u sequence=%" PRIu64 " has inconsistent "
			"prefix metadata (%s)\n", b->module_tag, bad_slot,
			b->page_cache.sequences[bad_slot].sequence_id, reason);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	const SparkStatus st = count == 0u ? SPARK_STATUS_OK : KvRunRestoreBatch(b, req, jobs, count, held);
	SPARK_RETURN(st);
}

static SparkStatus KvBindCopyLanes(SparkStageKvBinding *b, uint32_t direction,
	const uint32_t *slots, uint32_t count, SparkDeviceQueue *queue)
{
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count && st == SPARK_STATUS_OK; ++i ) {
		void *dev = (void *)(uintptr_t)b->lane_state_slots[slots[i]].device;
		st = b->recurrent.copy(b->recurrent.context, direction, slots[i],
			dev, b->recurrent.lane_bytes, queue);
	}
	SPARK_RETURN(st);
}

static SparkStatus KvSelectReadyRestores(SparkStageKvBinding *b, const uint32_t *resident_slots,
	uint32_t lane_count, uint32_t *slots, uint32_t *count_out)
{
	uint32_t count = 0u;
	for ( uint32_t i = 0u; i < lane_count; ++i ) {
		const uint32_t slot = resident_slots[i];
		if ( slot >= b->resident_sequence_capacity )
			return SPARK_STATUS_INVALID_ARGUMENT;
		if ( (b->lane_state_flags[slot] & SPARK_STAGE_KV_LANE_STATE_RESTORE_READY) != 0u ) {
			b->lane_state_flags[slot] &= (uint8_t)~SPARK_STAGE_KV_LANE_STATE_RESTORE_READY;
			slots[count++] = slot;
		} else if ( b->lanes[slot].phase == SPARK_KV_LANE_TRANSACTION_EXECUTING &&
			SparkKvLaneTransactionPrefixRestorePending(&b->lanes[slot]) != 0u ) {
			return SPARK_STATUS_VALIDATION_FAILED;
		}
	}
	*count_out = count;
	return SPARK_STATUS_OK;
}

static SparkStatus KvRecRestoreImpl(SparkStageKvBinding *b, const uint32_t *resident_slots,
	uint32_t lane_count, SparkDeviceQueue *queue)
{
	if ( b == 0 || resident_slots == 0 || b->mutex_initialized == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( b->recurrent.lane_bytes == 0u || lane_count == 0u )
		return SPARK_STATUS_OK;
	if ( lane_count > SPARK_STAGE_KV_RESTORE_SLOTS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t slots[SPARK_STAGE_KV_RESTORE_SLOTS];
	uint32_t count = 0u;
	uint32_t acquired = 0u;
	uint64_t held = 0u;
	(void)KvBindLock(b, &held);
	SparkStatus st = KvSelectReadyRestores(b, resident_slots, lane_count, slots, &count);
	if ( st == SPARK_STATUS_OK && count != 0u ) {
		st = KvAcquireLaneStates(b, slots, count, SPARK_STAGE_KV_LOCK_SITE_CLAIM, &held);
		acquired = st == SPARK_STATUS_OK ? 1u : 0u;
	}
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_CLAIM, held);
	if ( st == SPARK_STATUS_OK && count != 0u )
		st = KvBindCopyLanes(b, SPARK_STAGE_KV_RECURRENT_FROM_BUFFER, slots, count, queue);
	if ( acquired != 0u ) {
		(void)KvBindLock(b, &held);
		KvReleaseStatesUse(b, slots, count);
		KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_CLAIM, held);
	}
	SPARK_RETURN(st);
}

static uint32_t KvResetIsNewImpl(SparkStageKvBinding *binding, uint64_t generation)
{
	uint64_t held = 0u;
	if ( binding == 0 || binding->mutex_initialized == 0u )
		return 0u;
	(void)KvBindLock(binding, &held);
	const uint32_t fresh = generation > binding->reset_generation ? 1u : 0u;
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_RESET, held);
	return fresh;
}

static void KvTakeRecCountersImpl(SparkStageKvBinding *binding, SparkStageKvRecurrentCounters *counters)
{
	if ( counters == 0 )
		return;
	memset(counters, 0, sizeof(*counters));
	if ( binding == 0 )
		return;
	counters->restores = atomic_exchange(&binding->recurrent_restores, 0u);
	counters->restore_skips = atomic_exchange(&binding->recurrent_restore_skips, 0u);
	counters->restore_bytes = atomic_exchange(&binding->recurrent_restore_bytes, 0u);
	counters->restore_ns = atomic_exchange(&binding->recurrent_restore_ns, 0u);
	counters->captures = atomic_exchange(&binding->recurrent_captures, 0u);
	counters->capture_bytes = atomic_exchange(&binding->recurrent_capture_bytes, 0u);
	counters->capture_ns = atomic_exchange(&binding->recurrent_capture_ns, 0u);
}

#endif
