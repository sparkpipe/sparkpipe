#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "stage_kv_async.h"

static uint32_t KvFinishAsyncValid(const SparkStageKvBinding *b, uint32_t dispatch_slot,
	const SparkStageKvBindingCompletion *c)
{
	if ( !b || !c || !b->sync_initialized || dispatch_slot >= b->pipeline_slot_count )
		return 0u;
	if ( !c->lane_count || c->lane_count > b->resident_sequence_capacity )
		return 0u;
	if ( !c->resident_slots || !c->bound || !c->sequence_ids )
		return 0u;
	return c->next_positions && c->finished_function ;
}

static SparkStatus KvBindFinishAsync(SparkStageKvBinding *binding, uint32_t dispatch_slot,
	const SparkStageKvBindingCompletion *completion)
{
	uint64_t entry_ns = SparkMonotonicNs();
	if ( !KvFinishAsyncValid(binding, dispatch_slot, completion) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( pthread_mutex_lock(&binding->completion_mutex) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( binding->completion_stop ) {
		pthread_mutex_unlock(&binding->completion_mutex);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkStageKvBindingCompletionRecord *rec = &binding->completion_records[dispatch_slot];
	if ( rec->state != SPARK_STAGE_KV_COMPLETION_FREE ) {
		uint32_t state = rec->state;
		pthread_mutex_unlock(&binding->completion_mutex);
		fprintf(stderr, "%s kv binding completion refused slot=%u state=%u\n",
			binding->module_tag, dispatch_slot, state);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	rec->lane_count = completion->lane_count;
	rec->extra_tokens = completion->extra_tokens;
	rec->verify = completion->verify;
	rec->status = completion->status;
	memcpy(rec->resident_slots, completion->resident_slots, (size_t)completion->lane_count * sizeof(uint32_t));
	memcpy(rec->bound, completion->bound, (size_t)completion->lane_count * sizeof(uint8_t));
	memcpy(rec->sequence_ids, completion->sequence_ids, (size_t)completion->lane_count * sizeof(uint64_t));
	memcpy(rec->next_positions, completion->next_positions, (size_t)completion->lane_count * sizeof(uint64_t));
	rec->finished_function = completion->finished_function;
	rec->finished_context = completion->finished_context;
	rec->queued_ns = SparkMonotonicNs();
	rec->state = SPARK_STAGE_KV_COMPLETION_QUEUED;
	uint32_t tail = (binding->completion_head + binding->completion_count) % binding->pipeline_slot_count;
	binding->completion_queue[tail] = dispatch_slot;
	binding->completion_count++;
	uint64_t elapsed = SparkMonotonicNs() - entry_ns;
	binding->counters.entry_count++;
	binding->counters.entry_total_ns += elapsed;
	if ( elapsed > binding->counters.entry_max_ns )
		binding->counters.entry_max_ns = elapsed;
	pthread_cond_signal(&binding->completion_ready);
	pthread_mutex_unlock(&binding->completion_mutex);
	return SPARK_STATUS_OK;
}

static void KvLogLockCounters(const SparkStageKvBinding *b)
{
	const SparkStageKvBindingCounters *c = &b->counters;
	for ( uint32_t site = 0u; site < SPARK_STAGE_KV_LOCK_SITE_COUNT; ++site ) {
		const double mean_us = c->lock_sites[site].count
			? (double)c->lock_sites[site].total_ns / (double)c->lock_sites[site].count / 1000.0 : 0.0;
		fprintf(stderr, "%s kv binding lock site=%s count=%" PRIu64 " mean_us=%.1f max_us=%.1f\n",
			b->module_tag, SparkStageKvLockSiteNames[site], c->lock_sites[site].count,
			mean_us, (double)c->lock_sites[site].max_ns / 1000.0);
	}
	const double q_mean = c->completion_count
		? (double)c->completion_queue_total_ns / (double)c->completion_count / 1000.0 : 0.0;
	fprintf(stderr, "%s kv binding completions=%" PRIu64 " entry_max_us=%.1f queue_mean_us=%.1f "
		"queue_max_us=%.1f copy_on_write=%" PRIu64 "\n", b->module_tag, c->completion_count,
		(double)c->entry_max_ns / 1000.0, q_mean, (double)c->completion_queue_max_ns / 1000.0,
		b->copier.copy_count);
}

static void KvBindLogCounters(const SparkStageKvBinding *b)
{
	SparkKvPageStore sample;
	uint32_t ok = !SparkKvPageStoreSample(&b->page_store, &sample);
	KvLogLockCounters(b);
	fprintf(stderr, "%s kv binding arena evicted=%" PRIu64 " park_failures=%" PRIu64 " "
		"park_backing_full=%" PRIu64 " park_stalls=%" PRIu64 " store_writes=%" PRIu64 " "
		"store_reads=%" PRIu64 " backing_pages=%u backing_reclaims=%" PRIu64 " "
		"backing_full=%" PRIu64 " backing_full_queued=%" PRIu64 " degraded=%u "
		"degraded_entries=%" PRIu64 " degraded_discards=%" PRIu64 " park_stall_queued=%" PRIu64 " "
		"unread_discards=%" PRIu64 " unread_returns=%" PRIu64 "\n",
		b->module_tag, b->arena.resident_evicted_block_count, b->arena.park_failure_count,
		b->arena.park_backing_full_count, b->arena.park_stall_count,
		ok ? sample.write_count : UINT64_C(0), ok ? sample.read_count : UINT64_C(0),
		ok ? sample.backing_page_count : 0u, b->page_cache.backing_reclaim_count,
		b->page_cache.backing_full_count, b->page_cache.backing_full_queued_count,
		b->arena.park_degraded, b->arena.park_degraded_count, b->page_cache.degraded_discard_count,
		b->page_cache.park_stall_queued_count, b->page_cache.unread_discard_count,
		b->page_cache.unread_return_count);
	if ( b->shared_page_count ) {
		fprintf(stderr, "%s kv binding shared window pages=%u allocated=%" PRIu64 " "
			"published=%" PRIu64 " imports=%" PRIu64 " imported_pages=%" PRIu64 " "
			"import_misses=%" PRIu64 " shared_blocks=%u\n", b->module_tag, b->shared_page_count,
			b->page_cache.shared_allocated_count, b->page_cache.shared_published_count,
			b->page_cache.shared_import_count, b->page_cache.shared_imported_page_count,
			b->page_cache.shared_import_miss_count, b->arena.shared_block_count);
	}
	fprintf(stderr, "%s kv binding restore worker jobs=%" PRIu64 " hints=%" PRIu64 " "
		"hinted_jobs=%" PRIu64 " pending_answers=%" PRIu64 " imported_pages=%" PRIu64 "\n",
		b->module_tag, b->restore_jobs, b->restore_hints, b->restore_hinted_jobs,
		b->restore_pending_answers, b->restore_imported_pages);
}

static void KvBindSaveAtDestroy(SparkStageKvBinding *b)
{
	uint32_t saved = 0u, unsaved = 0u, ineligible = 0u;
	if ( !b->mutex_initialized || !b->page_cache.snapshot || !b->save_started )
		return;
	SparkStatus st = KvSaveAllImpl(b,
		SparkMonotonicNs() + SPARK_STAGE_KV_DESTROY_SAVE_TIMEOUT_NS, &saved, &unsaved, &ineligible);
	fprintf(stderr, "%s kv snapshot store close saved_entries=%u unsaved_entries=%u "
		"ineligible_entries=%u used_bytes=%" PRIu64 " files=%" PRIu64 " save_failures=%" PRIu64 " "
		"write_failures=%" PRIu64 " resaved=%" PRIu64 " save_deferred=%" PRIu64 " "
		"evicted_unsaved=%" PRIu64 " demotions_queued=%" PRIu64 " park_saves_queued=%" PRIu64 " "
		"evictions=%" PRIu64 " quota_refusals=%" PRIu64 " quota_honored_bytes=%" PRIu64 " status=%s\n",
		b->module_tag, saved, unsaved, ineligible, b->snapshot_store.used_bytes,
		b->snapshot_store.file_count, b->snapshot.save_failure_count, b->snapshot.write_failed_count,
		b->snapshot.write_resaved_count, b->snapshot.save_deferred_count,
		b->snapshot.evicted_unsaved_count, b->snapshot.demote_queued_count,
		b->snapshot.park_save_queued_count, b->snapshot_store.eviction_count,
		b->snapshot_store.quota_refusal_count, b->snapshot_store.quota_honored_bytes,
		SparkStatusToString(st));
}

static void KvCloseStoresAndPool(SparkStageKvBinding *b)
{
	if ( b->state_store.abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION ) {
		SparkKvPageStore sample;
		uint32_t pages = !SparkKvPageStoreSample(&b->state_store, &sample)
			? sample.backing_page_count : 0u;
		fprintf(stderr, "%s kv binding states records=%u slots=%u superseded=%" PRIu64 " "
			"pressure_demoted=%" PRIu64 " spill_queued=%" PRIu64 " checkpoint_persists=%" PRIu64 " "
			"dropped_unsaved=%" PRIu64 " rekeyed=%" PRIu64 " pinned_skips=%" PRIu64 " "
			"dedup_lost=%" PRIu64 " promoted=%" PRIu64 " staged_drops=%" PRIu64 "\n",
			b->module_tag, pages, b->state_slot_count, b->page_cache.state_superseded_count,
			b->page_cache.state_pressure_demoted_count, b->page_cache.state_spill_queued_count,
			b->page_cache.checkpoint_persist_count, b->page_cache.state_dropped_unsaved_count,
			b->page_cache.state_rekeyed_count, b->page_cache.state_pinned_skip_count,
			b->page_cache.stateful_dedup_lost_count, b->page_cache.state_promoted_count,
			(uint64_t)atomic_load(&b->recurrent_staged_drops));
		SparkKvPageStoreDestroy(&b->state_store);
	}
	if ( b->page_store.abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION )
		SparkKvPageStoreDestroy(&b->page_store);
	if ( b->backing_slot != SPARK_KV_LEDGER_NO_SLOT )
		SparkKvLedgerLeave(&b->ledger, b->backing_slot);
	b->backing_slot = SPARK_KV_LEDGER_NO_SLOT;
	if ( b->copier_initialized )
		SparkKvDeviceCopierDrain(&b->copier);
	if ( b->pool.bytes || b->kv_pool.mapped_count || b->copy_queue )
		SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER);
	if ( b->copier_initialized )
		SparkKvDeviceCopierDestroy(&b->copier);
	if ( b->copy_queue )
		SparkDeviceQueueDestroy(b->copy_queue);
	KvBindSealPool(b);
	if ( b->kv_pool.chunk_capacity ) {
		fprintf(stderr, "%s kv binding pool chunks=%u/%u pages=%u/%u grows=%" PRIu64 " "
			"shrinks=%" PRIu64 " vacated_pages=%" PRIu64 "\n", b->module_tag,
			b->kv_pool.mapped_count, b->kv_pool.chunk_capacity, b->arena.resident_block_capacity,
			b->physical_page_count, b->pool_grow_count, b->pool_shrink_count, b->pool_vacated_pages);
	}
	KvBindRelease(&b->pool);
	SparkWeightdKvPoolUnmap(&b->kv_pool);
	SparkWeightdKvSharedUnmap(&b->kv_shared);
	SparkWeightdKvFreeAddress(b->kv_reservation, b->kv_reservation_bytes);
}

static void kv_binding_mem_free(SparkStageKvBinding *b)
{
	void *const ptrs[] = {
		b->shared_generations, b->shared_chain_slots, b->shared_chain_generations,
		b->shared_chunk_offsets, b->kv_pool_chunk_need, b->snapshot_links, b->snapshot_pending,
		b->snapshot_state, b->lane_staged_in_map, b->lane_state_slots, b->lane_state_use_epoch,
		b->lane_state_in_use, b->state_staging, b->lane_state_flags, b->lane_held_digests,
		b->lane_held_pages, b->lane_held_generations, b->lane_staged_pages,
		b->lane_staged_generations, b->lane_staged_sequences, b->save_order, b->unread,
		b->restore_job.links, b->restore_job.state, b->blocks,
		b->resident_slot_logical_block_indices, b->entries, b->sequences, b->hash_bucket_heads,
		b->entry_indices_by_logical_page, b->lanes, b->logical_pages, b->page_table_shadow,
		b->lane_bound, b->lane_sequence_ids, b->lane_next_positions,
		b->continuity_touched_scratch, b->write_jobs_scratch, b->restore_jobs_scratch
	};
	if ( b->lane_state_slots )
		KvFreeBuffers(b->lane_state_slots, b->resident_sequence_capacity);
	KvFreeBuffers(b->staged_bounce, SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS);
	if ( b->staged_map )
		(void)munmap(b->staged_map, (size_t)b->staged_map_bytes);
	KvBindRelease(&b->snapshot_page);
	KvBindRelease(&b->restore_page);
	kv_completions_free(b);
	KvBindRelease(&b->physical_page_buffer);
	KvBindRelease(&b->staging);
	KvBindRelease(&b->bounce);
	for ( uint32_t i = 0u; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i )
		free(ptrs[i]);
}

static void KvDestroyBindingSync(SparkStageKvBinding *b)
{
	if ( b->bounce_initialized )
		pthread_mutex_destroy(&b->bounce_mutex);
	if ( b->mutex_initialized )
		pthread_mutex_destroy(&b->mutex);
	if ( b->sync_initialized ) {
		pthread_mutex_destroy(&b->completion_mutex);
		pthread_cond_destroy(&b->completion_ready);
		pthread_cond_destroy(&b->completion_idle);
		pthread_cond_destroy(&b->save_ready);
		pthread_cond_destroy(&b->save_idle);
	}
	if ( b->restore_ready_initialized )
		pthread_cond_destroy(&b->restore_ready);
	if ( b->pool_wake_initialized )
		pthread_cond_destroy(&b->pool_wake);
}

static void KvBindCleanup(SparkStageKvBinding *b, uint32_t save_on_close)
{
	if ( !b )
		return;
	if ( save_on_close )
		KvBindSaveAtDestroy(b);
	SparkStageKvBindingStop(b);
	if ( b->page_cache.snapshot ) {
		uint64_t before = b->page_cache.snapshot->save_cancelled_count;
		SparkKvPageCacheSaveCancelAll(&b->page_cache);
		if ( b->page_cache.snapshot->save_cancelled_count != before )
			fprintf(stderr, "KV-SNAPSHOT pending saves cancelled count=%" PRIu64 "\n",
				b->page_cache.snapshot->save_cancelled_count - before);
	}
	if ( save_on_close && b->module_tag && b->mutex_initialized )
		KvBindLogCounters(b);
	KvCloseStoresAndPool(b);
	if ( b->snapshot_store.runtime )
		SparkKvSnapshotStoreClose(&b->snapshot_store);
	SparkKvLedgerClose(&b->ledger);
	kv_binding_mem_free(b);
	KvDestroyBindingSync(b);
	memset(b, 0, sizeof(*b));
}

void SparkStageKvBindingDestroy(SparkStageKvBinding *binding)
{
	KvBindCleanup(binding, 1u);
}

static void KvReleaseRestoreHolds(SparkStageKvBinding *b, SparkStatus st, uint64_t restore_held)
{
	if ( !restore_held || st == SPARK_STATUS_PENDING )
		return;
	if ( st == SPARK_STATUS_BUSY || st == SPARK_STATUS_EVICT_DENIED )
		return;
	for ( uint32_t i = 0u; i < SPARK_STAGE_KV_RESTORE_SLOTS; ++i ) {
		if ( (restore_held & (UINT64_C(1) << i)) != 0u &&
			b->restores[i].state == SPARK_STAGE_KV_RESTORE_DONE )
			b->restores[i].state = SPARK_STAGE_KV_RESTORE_FREE;
	}
}

static uint32_t KvFinishAdmitLocked(SparkStageKvBinding *b,
	const SparkModelDriverAdmissionRequest *req, SparkDeviceBuffer *doomed)
{
	uint32_t doomed_count = 0u;
	b->control_generation = req->control_generation;
	uint32_t releasing = req->frame_flags & SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE;
	if ( releasing ) {
		for ( uint32_t i = 0u; i < req->cache_lane_count; ++i )
			atomic_store_explicit(&b->lane_bound[req->cache_lanes[i].resident_sequence_slot],
				0u, memory_order_release);
		KvTrimStateStore(b, KvStateKeepLimit(b));
	}
	if ( releasing || req->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT ) {
		doomed_count = KvTrimLaneStates(b, SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS,
			doomed, SPARK_STAGE_KV_RESTORE_SLOTS);
		doomed_count += KvTrimStagedBounce(b, 0u, doomed + doomed_count,
			SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS);
	}
	return doomed_count;
}

SparkStatus SparkStageKvBindingAdmit(SparkStageKvBinding *binding,
	const SparkModelDriverAdmissionRequest *request, SparkModelDriverAdmissionDecision *decision)
{
	SparkDeviceBuffer doomed[SPARK_STAGE_KV_RESTORE_SLOTS + SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS];
	uint32_t doomed_count = 0u;
	uint64_t held = 0u, restore_held = 0u;
	if ( !binding || !request || !decision || !binding->mutex_initialized )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_HINT )
		return KvBindHint(binding, request, decision);
	if ( request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PROBE )
		return KvBindProbe(binding, request, decision);
	SparkStatus st = KvBindLock(binding, &held);
	if ( st )
		SPARK_RETURN(st);
	st = binding->control_generation && binding->control_generation != request->control_generation
		? SPARK_STATUS_VALIDATION_FAILED : KvBindRestoreGate(binding, request, &restore_held);
	if ( !st && (request->frame_flags & SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE) &&
		binding->recurrent.lane_bytes )
		KvCommitStaged(binding, request, &held);
	if ( !st )
		st = SparkKvLaneTransactionsAdmit(&binding->transactions, request);
	if ( !st && binding->recurrent.lane_bytes )
		st = KvBindRecurrentAdmit(binding, request, &held);
	KvReleaseRestoreHolds(binding, st, restore_held);
	if ( !st )
		doomed_count = KvFinishAdmitLocked(binding, request, doomed);
	KvBindWakeSaver(binding);
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_ADMIT, held);
	KvFreeBuffers(doomed, doomed_count);
	if ( st == SPARK_STATUS_PENDING )
		return st;
	if ( st )
		SPARK_RETURN(st);
	decision->accepted = 1u;
	decision->rejection_reason = SPARK_MODEL_DRIVER_ADMISSION_ACCEPTED;
	decision->driver_dispatch_slot = (uint32_t)(request->request_id % binding->pipeline_slot_count);
	decision->driver_dispatch_generation = request->control_generation;
	decision->driver_dispatch_cookie0 = request->transaction_id;
	decision->driver_dispatch_cookie1 = request->submission_id;
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageKvBindingReset(SparkStageKvBinding *binding, uint64_t generation)
{
	SparkDeviceBuffer doomed[SPARK_STAGE_KV_RESTORE_SLOTS + SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS];
	uint64_t held = 0u;
	uint32_t doomed_count = 0u;
	if ( !binding || !binding->mutex_initialized )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = KvBindLock(binding, &held);
	if ( st )
		SPARK_RETURN(st);
	st = generation > binding->reset_generation
		? SparkKvLaneTransactionsReset(&binding->transactions) : SPARK_STATUS_VALIDATION_FAILED;
	if ( !st ) {
		memset(binding->page_table_shadow, 0xff,
			(size_t)binding->resident_sequence_capacity * binding->pages_per_sequence * sizeof(uint32_t));
		for ( uint32_t i = 0u; i < binding->resident_sequence_capacity; ++i ) {
			atomic_store_explicit(&binding->lane_bound[i], 0u, memory_order_release);
			atomic_store_explicit(&binding->lane_sequence_ids[i], 0u, memory_order_release);
			atomic_store_explicit(&binding->lane_next_positions[i], 0u, memory_order_release);
		}
		binding->reset_generation = generation;
		binding->control_generation = 0u;
		if ( binding->recurrent.lane_bytes ) {
			memset(binding->lane_state_flags, 0, binding->resident_sequence_capacity);
			memset(binding->lane_staged_pages, 0xff,
				(size_t)binding->resident_sequence_capacity * sizeof(*binding->lane_staged_pages));
			KvReclaimAllStaged(binding);
			doomed_count = KvTrimLaneStates(binding, 0u, doomed, SPARK_STAGE_KV_RESTORE_SLOTS);
			doomed_count += KvTrimStagedBounce(binding, 1u, doomed + doomed_count,
				SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS);
		}
	}
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_RESET, held);
	KvFreeBuffers(doomed, doomed_count);
	SPARK_RETURN(st);
}

static SparkStatus KvBindClaimAll(atomic_uint *states, uint32_t capacity, uint32_t *indices)
{
	for ( uint32_t i = 0u; i < capacity; ++i )
		indices[i] = i;
	return SparkStageModuleIndexSetClaim(states, capacity, indices, capacity);
}

static SparkStatus KvExecClaimedReset(SparkStageKvBinding *b, const SparkStageKvResetArgs *a,
	uint32_t *slots, uint32_t *lanes)
{
	SparkStatus drain = KvBindDeviceStatus(b->module_tag,
		SparkDeviceQueueWait(a->queue, SPARK_DEVICE_WAIT_FOREVER), "kv_reset_stream_drain");
	if ( !drain )
		drain = KvBindDeviceStatus(b->module_tag,
			SparkDeviceQueueWait(b->copy_queue, SPARK_DEVICE_WAIT_FOREVER), "kv_reset_copy_stream_drain");
	if ( drain ) {
		fprintf(stderr, "%s reset: execution stream failed; lanes and slots stay claimed\n", b->module_tag);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	SparkStatus st = SparkStageKvBindingReset(b, a->request->control_generation);
	SparkStageModuleIndexSetRelease(a->lane_states, b->resident_sequence_capacity,
		lanes, b->resident_sequence_capacity);
	SparkStageModuleIndexSetRelease(a->slot_states, b->pipeline_slot_count,
		slots, b->pipeline_slot_count);
	return st;
}

SparkStatus SparkStageKvAdmitReset(SparkStageKvBinding *b, const SparkStageKvResetArgs *a)
{
	if ( !b || !a || !a->request || !a->decision )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !a->slot_states || !a->lane_states )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkModelDriverInitializeAdmissionDecision(a->decision);
	if ( !SparkModelDriverAdmissionRequestIsValid(a->request) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t slots[SPARK_STAGE_KV_MAX_CLAIM_SLOTS], lanes[SPARK_STAGE_KV_MAX_CLAIM_SLOTS];
	if ( b->pipeline_slot_count > SPARK_STAGE_KV_MAX_CLAIM_SLOTS ||
		b->resident_sequence_capacity > SPARK_STAGE_KV_MAX_CLAIM_SLOTS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkStatus st = KvBindClaimAll(a->slot_states, b->pipeline_slot_count, slots);
	if ( !st ) {
		st = KvBindClaimAll(a->lane_states, b->resident_sequence_capacity, lanes);
		if ( st )
			SparkStageModuleIndexSetRelease(a->slot_states, b->pipeline_slot_count,
				slots, b->pipeline_slot_count);
		else
			st = KvExecClaimedReset(b, a, slots, lanes);
	}
	if ( st == SPARK_STATUS_IO_ERROR )
		SPARK_RETURN(st);
	if ( !st ) {
		a->decision->accepted = 1u;
		a->decision->rejection_reason = SPARK_MODEL_DRIVER_ADMISSION_ACCEPTED;
	}
	SPARK_RETURN(st);
}

static SparkStatus KvLoadContinuity(const SparkStageKvBinding *b, const SparkStageKvContinuityArgs *a)
{
	for ( uint32_t lane = 0u; lane < a->active_count; ++lane ) {
		uint32_t slot = a->row_resident_slots[lane];
		if ( slot >= b->resident_sequence_capacity )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		a->bound[lane] = atomic_load_explicit(&b->lane_bound[slot], memory_order_acquire);
		a->sequence_ids[lane] = atomic_load_explicit(&b->lane_sequence_ids[slot], memory_order_acquire);
		a->next_positions[lane] = atomic_load_explicit(&b->lane_next_positions[slot], memory_order_acquire);
		const SparkKvLaneTransaction *owner = &b->lanes[slot];
		uint32_t mflags = __atomic_load_n(&owner->mutation_flags, __ATOMIC_ACQUIRE), lflags = __atomic_load_n(&
			owner->lane.flags, __ATOMIC_ACQUIRE);
		uint64_t rpos = __atomic_load_n(&owner->lane.sequence_position, __ATOMIC_ACQUIRE);
		if ( !(mflags & SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE) ||
			!(lflags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX) || !rpos )
			continue;
		uint32_t phase = __atomic_load_n(&owner->phase, __ATOMIC_ACQUIRE);
		uint64_t rseq = __atomic_load_n(&owner->lane.sequence_id, __ATOMIC_ACQUIRE);
		if ( phase != SPARK_KV_LANE_TRANSACTION_COMMITTED ||
			rseq != a->row_sequence_ids[lane] || rpos != a->row_positions[lane] )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		a->bound[lane] = 1u;
		a->sequence_ids[lane] = rseq;
		a->next_positions[lane] = rpos;
	}
	return SPARK_STATUS_OK;
}

static uint32_t KvContextRowValid(const SparkStageKvBinding *b, const SparkStageKvContinuityArgs *a,
	uint32_t row, uint32_t lane, uint8_t was_touched)
{
	uint64_t pos = a->row_positions[row], ctx = a->lane_contexts[lane];
	if ( !pos || !a->bound[lane] || a->sequence_ids[lane] != a->row_sequence_ids[row] )
		return 0u;
	if ( ctx >= b->max_sequence_positions || pos >= ctx )
		return 0u;
	if ( !was_touched )
		return pos == a->next_positions[lane] ;
	return pos > a->next_positions[lane] ;
}

static SparkStatus KvStepRowContinuity(const SparkStageKvBinding *b, const SparkStageKvContinuityArgs *a,
	uint32_t row, uint8_t *touched)
{
	uint32_t lane = 0u, slot = a->row_resident_slots[row];
	SparkStatus st = SparkStageModuleIndexClaimOrdinal(a->lane_states,
		b->resident_sequence_capacity, slot, &lane);
	if ( st || lane >= a->active_count ||
		a->row_resident_slots[lane] != slot || a->row_positions[row] >= b->max_sequence_positions )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	uint64_t pos = a->row_positions[row];
	if ( !pos && !touched[lane] ) {
		a->bound[lane] = 1u;
		a->sequence_ids[lane] = a->row_sequence_ids[row];
	} else if ( a->lane_contexts && a->lane_contexts[lane] ) {
		if ( !KvContextRowValid(b, a, row, lane, touched[lane]) )
			return SPARK_STATUS_SCHEMA_ERROR;
		touched[lane] = 1u;
		return SPARK_STATUS_OK;
	} else if ( !pos || !a->bound[lane] ||
		a->sequence_ids[lane] != a->row_sequence_ids[row] || pos != a->next_positions[lane] ) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	a->next_positions[lane] = pos + 1u;
	touched[lane] = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus KvRowContinuity(const SparkStageKvBinding *b, const SparkStageKvContinuityArgs *a)
{
	uint8_t stack_touched[SPARK_STAGE_KV_RESTORE_SLOTS];
	uint32_t need = a->active_count ? a->active_count : 1u;
	if ( need > SPARK_STAGE_KV_RESTORE_SLOTS &&
		(need > b->resident_sequence_capacity || !b->continuity_touched_scratch) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	uint8_t *touched = need <= SPARK_STAGE_KV_RESTORE_SLOTS ? stack_touched : b->continuity_touched_scratch;
	memset(touched, 0, need);
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t row = 0u; row < a->row_count && !st; ++row )
		st = KvStepRowContinuity(b, a, row, touched);
	for ( uint32_t l = 0u; !st && a->lane_contexts && l < a->active_count; ++l ) {
		if ( a->lane_contexts[l] && touched[l] )
			a->next_positions[l] = a->lane_contexts[l];
	}
	SPARK_RETURN(st);
}

SparkStatus SparkStageKvCheckContinuity(SparkStageKvBinding *b, const SparkStageKvContinuityArgs *a)
{
	if ( !b || !a || a->row_count < a->active_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const void *const ptrs[] = {
		a->lane_states, a->row_resident_slots, a->row_sequence_ids,
		a->row_positions, a->bound, a->sequence_ids, a->next_positions
	};
	if ( !KvAllNonNull(ptrs, 7u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint64_t held = 0u;
	SparkStatus st = KvBindLock(b, &held);
	if ( st )
		SPARK_RETURN(st);
	st = KvLoadContinuity(b, a);
	if ( !st )
		st = KvRowContinuity(b, a);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_CONTINUITY, held);
	SPARK_RETURN(st);
}

static uint32_t KvClaimLaneMatches(const SparkStageKvClaimArgs *a, uint32_t lane)
{
	const SparkModelDriverCacheLane *cl = &a->frame->cache_lanes[lane];
	if ( cl->resident_sequence_slot != a->row_resident_slots[lane] ||
		cl->sequence_id != a->row_sequence_ids[lane] )
		return 0u;
	if ( cl->sequence_position != a->row_positions[lane] ||
		cl->context_token_count != a->next_positions[lane] )
		return 0u;
	uint32_t fv = (a->frame->flags & SPARK_MODEL_DRIVER_FRAME_FLAG_VERIFY), lv = cl->flags &
		SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
	return !fv == !lv;
}

SparkStatus SparkStageKvClaimLanes(SparkStageKvBinding *b, const SparkStageKvClaimArgs *a)
{
	if ( !b || !a || !a->frame )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !a->frame->cache_lanes || a->frame->cache_lane_count != a->active_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !(a->frame->flags & SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID) ||
		a->frame->driver_dispatch_slot != (uint32_t)(a->frame->request_id % b->pipeline_slot_count) )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	for ( uint32_t lane = 0u; lane < a->active_count; ++lane ) {
		if ( !KvClaimLaneMatches(a, lane) )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	uint64_t held = 0u;
	SparkStatus st = KvBindLock(b, &held);
	if ( st )
		SPARK_RETURN(st);
	st = SparkKvLaneTransactionsClaim(&b->transactions, a->frame);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_CLAIM, held);
	SPARK_RETURN(st);
}

static SparkStatus KvUploadTablesImpl(SparkStageKvBinding *b, const uint32_t *resident_slots,
	uint32_t lane_count, SparkDeviceQueue *queue)
{
	if ( !b || !resident_slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < lane_count; ++i ) {
		uint32_t resident = resident_slots[i];
		uint32_t pcnt = resident < b->resident_sequence_capacity
			? __atomic_load_n(&b->lanes[resident].page_count, __ATOMIC_ACQUIRE) : 0u;
		if ( resident >= b->resident_sequence_capacity || pcnt > b->pages_per_sequence )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		uint64_t off = (uint64_t)resident * b->pages_per_sequence, bytes = (uint64_t)pcnt * sizeof(uint32_t);
		if ( memcmp(b->page_table_shadow + off, b->physical_pages + off, (size_t)bytes) == 0 )
			continue;
		const SparkDeviceRange host = { &b->physical_page_buffer, off * sizeof(uint32_t) };
		SparkStatus st = SparkDeviceCopy(queue,
			KvBindPoolRange(b, (uintptr_t)(b->page_table + off)), host, bytes);
		if ( st )
			return KvBindDeviceStatus(b->module_tag, st, "kv_page_table_upload");
		memcpy(b->page_table_shadow + off, b->physical_pages + off, (size_t)bytes);
	}
	return SPARK_STATUS_OK;
}

static uint32_t KvInitPoolCfgValid(const SparkStageKvConfiguration *c)
{
	if ( (!c->recurrent.lane_bytes) != (!c->recurrent.copy) ||
		(!c->recurrent.lane_bytes && c->recurrent.context) )
		return 0u;
	if ( c->pool_source != SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD &&
		c->pool_source != SPARK_STAGE_KV_POOL_SOURCE_DEVICE )
		return 0u;
	uint32_t has_sock = c->weightd_socket_path && c->weightd_socket_path[0] != '\0' ? 1u : 0u;
	return (c->pool_source == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD ? 1u : 0u) == has_sock ? 1u : 0u;
}

static uint32_t KvInitConfigValid(const SparkStageKvBinding *b, const SparkStageKvConfiguration *c)
{
	if ( !b || !c || !c->module_tag || !c->block_token_count )
		return 0u;
	if ( !c->region_count || c->region_count > SPARK_STAGE_KV_MAX_REGIONS )
		return 0u;
	if ( !c->resident_sequence_capacity || !c->max_sequence_positions )
		return 0u;
	if ( !c->pipeline_slot_count || !c->physical_page_count )
		return 0u;
	return KvInitPoolCfgValid(c);
}

static void KvSeedBindingFields(SparkStageKvBinding *b, const SparkStageKvConfiguration *c)
{
	memset(b, 0, sizeof(*b));
	b->recurrent = c->recurrent;
	b->module_tag = c->module_tag;
	b->block_token_count = c->block_token_count;
	b->region_count = c->region_count;
	b->logical_page_count = c->logical_page_count;
	b->physical_page_count = c->physical_page_count;
	b->resident_sequence_capacity = c->resident_sequence_capacity;
	b->max_sequence_positions = c->max_sequence_positions;
	b->pipeline_slot_count = c->pipeline_slot_count;
	b->pool_source = c->pool_source;
	b->weightd_socket_path = c->weightd_socket_path;
	b->context_shard = c->context_shard;
	b->backing_slot = SPARK_KV_LEDGER_NO_SLOT;
	b->ledger.descriptor = -1;
}

static SparkStatus KvInitPoolAndHost(SparkStageKvBinding *b, const SparkStageKvConfiguration *c)
{
	SparkStatus st = KvBindGeometry(b, c);
	if ( !st && b->pool_source == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD )
		st = KvBindAttachShared(b, c);
	if ( st )
		return st;
	uint64_t lane_entries = (uint64_t)b->resident_sequence_capacity * b->pages_per_sequence;
	st = b->pool_source == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD
		? kv_pool_attach_init(b, c, lane_entries) : KvBindAllocPool(b, lane_entries);
	if ( !st )
		st = KvBindOpenCopyQueue(b, lane_entries);
	if ( !st )
		st = kv_host_alloc(b, lane_entries);
	if ( !st && b->recurrent.lane_bytes )
		st = kv_states_alloc(b);
	return st;
}

static SparkStatus KvInitBackendStores(SparkStageKvBinding *b, const SparkStageKvConfiguration *c)
{
	SparkKvModelTable table;
	b->transactions = (SparkKvLaneTransactions){
		.cache = &b->page_cache,
		.lanes = b->lanes,
		.logical_pages = b->logical_pages,
		.physical_pages = b->physical_pages,
		.page_capacity = b->pages_per_sequence,
	};
	KvBindFillTable(b, c, &table);
	SparkStatus st = KvBindReserveBacking(b, c);
	if ( !st )
		st = SparkKvBackendInitialize(&table, &b->arena, &b->page_cache, &b->page_store);
	if ( !st ) {
		b->arena.resident_block_capacity = KvBindPoolPageLimit(b, b->kv_pool.mapped_count);
		KvBindLogCapacity(b, "attach");
	}
	if ( !st && b->shared_page_count )
		st = kv_shared_cache_init(b);
	if ( !st && b->recurrent.lane_bytes )
		st = KvBindAttachStates(b, c);
	if ( !st )
		KvBindAttachWriteMeter(b);
	if ( !st )
		st = kv_unread_init(b);
	return st;
}

static SparkStatus KvStartWorkersAndSnap(SparkStageKvBinding *b, const SparkStageKvConfiguration *c)
{
	if ( pthread_mutex_init(&b->mutex, 0) )
		return SPARK_STATUS_INTERNAL_ERROR;
	b->mutex_initialized = 1u;
	SparkStatus st = KvBindOpenSnapshot(b, c);
	if ( !st && b->pool_source == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD )
		st = KvBindAdoptPool(b);
	if ( !st )
		st = KvBindStartAsync(b);
	if ( !st && b->pool_source == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD )
		st = KvBindStartPool(b);
	return st;
}

SparkStatus SparkStageKvBindingInitialize(SparkStageKvBinding *b, const SparkStageKvConfiguration *c)
{
	if ( !KvInitConfigValid(b, c) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = KvBindRefuse(c);
	if ( st )
		SPARK_RETURN(st);
	KvSeedBindingFields(b, c);
	st = SparkKvLedgerOpen(&b->ledger, c->ledger_path, 0u);
	if ( st ) {
		fprintf(stderr, "%s kv binding refused: the node KV ledger %s does not open, status=%s\n",
			b->module_tag, c->ledger_path, SparkStatusToString(st));
		SPARK_RETURN(st);
	}
	st = KvInitPoolAndHost(b, c);
	if ( !st )
		st = KvInitBackendStores(b, c);
	if ( !st )
		st = KvStartWorkersAndSnap(b, c);
	if ( st ) {
		KvBindCleanup(b, 0u);
		SPARK_RETURN(st);
	}
	fprintf(stderr, "%s kv binding logical_pages=%u physical_pages=%u pages_per_sequence=%u "
		"page_bytes=%" PRIu64 " regions=%u context_shard=%u/%u layout=%s\n",
		b->module_tag, b->logical_page_count, b->physical_page_count, b->pages_per_sequence,
		b->page_bytes, b->region_count, b->context_shard.degree > 1u ? b->context_shard.rank : 0u,
		b->context_shard.degree > 1u ? b->context_shard.degree : 1u, b->layout_hex);
	return SPARK_STATUS_OK;
}

extern __typeof__(KvPoolMinChunks) SparkStageKvPoolMinimumChunks
	__attribute__((alias("KvPoolMinChunks")));
extern __typeof__(KvUploadTablesImpl) SparkStageKvBindingUploadPageTables
	__attribute__((alias("KvUploadTablesImpl")));
extern __typeof__(KvBindFinishAsync) SparkStageKvBindingFinishAsync
	__attribute__((alias("KvBindFinishAsync")));
extern __typeof__(KvFinishWaitImpl) SparkStageKvBindingFinishWait
	__attribute__((alias("KvFinishWaitImpl")));
extern __typeof__(KvRecRestoreImpl) SparkStageKvBindingRecurrentRestore
	__attribute__((alias("KvRecRestoreImpl")));
extern __typeof__(KvRecCaptureImpl) SparkStageKvBindingRecurrentCapture
	__attribute__((alias("KvRecCaptureImpl")));
extern __typeof__(KvResetIsNewImpl) SparkStageKvBindingResetIsNew
	__attribute__((alias("KvResetIsNewImpl")));
extern __typeof__(KvTakeRecCountersImpl) SparkStageKvBindingTakeRecurrentCounters
	__attribute__((alias("KvTakeRecCountersImpl")));
extern __typeof__(KvFenceExecImpl) SparkStageKvBindingFenceExecution
	__attribute__((alias("KvFenceExecImpl")));
extern __typeof__(KvSampleCountersImpl) SparkStageKvBindingSampleCounters
	__attribute__((alias("KvSampleCountersImpl")));
extern __typeof__(KvPublishFrameImpl) SparkStageKvBindingPublishFrame
	__attribute__((alias("KvPublishFrameImpl")));
extern __typeof__(KvResidentCountImpl) SparkStageKvBindingResidentCount
	__attribute__((alias("KvResidentCountImpl")));
extern __typeof__(KvHoldSavesImpl) SparkStageKvBindingHoldSaves
	__attribute__((alias("KvHoldSavesImpl")));
extern __typeof__(KvBindHoldPoolGrowth) SparkStageKvBindingHoldPoolGrowth
	__attribute__((alias("KvBindHoldPoolGrowth")));
extern __typeof__(KvSaveAllImpl) SparkStageKvBindingSaveAll
	__attribute__((alias("KvSaveAllImpl")));
extern __typeof__(KvStoreCountersImpl) SparkStageKvBindingKvStoreCounters
	__attribute__((alias("KvStoreCountersImpl")));
