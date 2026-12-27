#ifndef SPARKPIPE_STAGE_KV_ASYNC_H
#define SPARKPIPE_STAGE_KV_ASYNC_H

#include "stage_kv_capture.h"

static void KvFinishWaitDone(void *context, SparkStatus status)
{
	SparkStageKvFinishWaiter *waiter = (SparkStageKvFinishWaiter *)context;
	(void)pthread_mutex_lock(&waiter->mutex);
	waiter->status = status;
	waiter->done = 1u;
	(void)pthread_cond_signal(&waiter->condition);
	(void)pthread_mutex_unlock(&waiter->mutex);
}

static SparkStatus KvFinishWaitImpl(SparkStageKvBinding *binding, uint32_t dispatch_slot,
	const SparkStageKvBindingCompletion *completion)
{
	if ( completion == 0 || completion->finished_function != 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageKvFinishWaiter waiter;
	memset(&waiter, 0, sizeof(waiter));
	if ( pthread_mutex_init(&waiter.mutex, 0) != 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( pthread_cond_init(&waiter.condition, 0) != 0 ) {
		(void)pthread_mutex_destroy(&waiter.mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStageKvBindingCompletion queued = *completion;
	queued.finished_function = KvFinishWaitDone;
	queued.finished_context = &waiter;
	SparkStatus st = SparkStageKvBindingFinishAsync(binding, dispatch_slot, &queued);
	if ( st == SPARK_STATUS_OK ) {
		(void)pthread_mutex_lock(&waiter.mutex);
		while ( waiter.done == 0u )
			(void)pthread_cond_wait(&waiter.condition, &waiter.mutex);
		st = waiter.status;
		(void)pthread_mutex_unlock(&waiter.mutex);
	}
	(void)pthread_cond_destroy(&waiter.condition);
	(void)pthread_mutex_destroy(&waiter.mutex);
	SPARK_RETURN(st);
}

static SparkStatus KvApplyCompletion(SparkStageKvBinding *b,
	const SparkStageKvBindingCompletionRecord *rec, SparkStatus status)
{
	const SparkStatus res = rec->verify != 0u
		? SparkKvLaneTransactionsFinishVerify(&b->transactions, rec->resident_slots,
			rec->lane_count, status, rec->next_positions)
		: SparkKvLaneTransactionsFinish(&b->transactions, rec->resident_slots,
			rec->lane_count, status, rec->extra_tokens);
	for ( uint32_t i = 0u; i < rec->lane_count; ++i ) {
		const uint32_t resident = rec->resident_slots[i];
		if ( resident >= b->resident_sequence_capacity )
			continue;
		atomic_store_explicit(&b->lane_bound[resident],
			res == SPARK_STATUS_OK ? rec->bound[i] : 0u, memory_order_release);
		if ( rec->verify != 0u && b->lane_staged_pages != 0 ) {
			b->lane_staged_pages[resident] = SPARK_KV_CACHE_NO_BLOCK;
			KvReclaimStagedSlot(b, resident);
		}
		if ( res == SPARK_STATUS_OK ) {
			atomic_store_explicit(&b->lane_sequence_ids[resident], rec->sequence_ids[i], memory_order_release);
			atomic_store_explicit(&b->lane_next_positions[resident], rec->next_positions[i], memory_order_release);
		} else {
			memset(b->page_table_shadow + (uint64_t)resident * b->pages_per_sequence,
				0xff, (size_t)b->pages_per_sequence * sizeof(uint32_t));
		}
	}
	return res;
}

static uint32_t KvResidentCountImpl(const SparkStageKvBinding *binding)
{
	uint32_t count = 0u;
	if ( binding == 0 || binding->lane_bound == 0 )
		return 0u;
	for ( uint32_t i = 0u; i < binding->resident_sequence_capacity; ++i )
		count += atomic_load_explicit(&binding->lane_bound[i], memory_order_acquire) != 0u ? 1u : 0u;
	return count;
}

static SparkStatus KvRunCompletionRecord(SparkStageKvBinding *b,
	const SparkStageKvBindingCompletionRecord *rec)
{
	uint64_t held = 0u;
	uint32_t raced = 0u;
	if ( KvBindLock(b, &held) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	const KvWriteStatesReq wreq = {
		rec->resident_slots, rec->lane_count, rec->status,
		SPARK_STAGE_KV_LOCK_SITE_FINISH, &held, &raced
	};
	SparkStatus res = KvBindWriteStates(b, &wreq);
	if ( raced == 0u ) {
		res = KvApplyCompletion(b, rec, res);
		KvPersistCheckpoints(b, rec->resident_slots, rec->lane_count, res);
	}
	KvClearSlotStates(b, rec->resident_slots, rec->lane_count,
		SPARK_STAGE_KV_LANE_STATE_CAPTURED | SPARK_STAGE_KV_LANE_STATE_RESTORE_READY);
	KvBindWakeSaver(b);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_FINISH, held);
	return res;
}

static void *KvBindCompletionMain(void *context)
{
	SparkStageKvBinding *b = (SparkStageKvBinding *)context;
	for (;;) {
		(void)pthread_mutex_lock(&b->completion_mutex);
		while ( b->completion_count == 0u && b->completion_stop == 0u )
			(void)pthread_cond_wait(&b->completion_ready, &b->completion_mutex);
		if ( b->completion_count == 0u ) {
			(void)pthread_mutex_unlock(&b->completion_mutex);
			break;
		}
		const uint32_t slot = b->completion_queue[b->completion_head];
		b->completion_head = (b->completion_head + 1u) % b->pipeline_slot_count;
		b->completion_count--;
		b->completion_running = 1u;
		(void)pthread_mutex_unlock(&b->completion_mutex);
		SparkStageKvBindingCompletionRecord *rec = &b->completion_records[slot];
		const SparkStatus res = KvRunCompletionRecord(b, rec);
		const SparkStageKvBindingFinishedFunction fn = rec->finished_function;
		void *fn_ctx = rec->finished_context;
		(void)pthread_mutex_lock(&b->completion_mutex);
		const uint64_t waited = SparkMonotonicNs() - rec->queued_ns;
		b->counters.completion_count++;
		b->counters.completion_queue_total_ns += waited;
		if ( waited > b->counters.completion_queue_max_ns )
			b->counters.completion_queue_max_ns = waited;
		rec->state = SPARK_STAGE_KV_COMPLETION_FREE;
		(void)pthread_mutex_unlock(&b->completion_mutex);
		fn(fn_ctx, res);
		(void)pthread_mutex_lock(&b->completion_mutex);
		b->completion_running = 0u;
		if ( b->completion_count == 0u )
			(void)pthread_cond_broadcast(&b->completion_idle);
		(void)pthread_mutex_unlock(&b->completion_mutex);
	}
	return 0;
}

static SparkStatus KvHoldSavesImpl(SparkStageKvBinding *binding, uint32_t hold)
{
	uint64_t held = 0u;
	if ( binding == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStatus st = KvBindLock(binding, &held);
	if ( st != SPARK_STATUS_OK )
		SPARK_RETURN(st);
	binding->save_held = hold != 0u ? 1u : 0u;
	if ( binding->save_held == 0u )
		(void)pthread_cond_broadcast(&binding->save_ready);
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, held);
	return SPARK_STATUS_OK;
}

static void KvBindSaveWait(SparkStageKvBinding *binding, uint64_t *held)
{
	struct timespec wake;
	KvBindAccount(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, *held);
	KvBindDeadline(SPARK_STAGE_KV_SAVE_IDLE_WAKE_NS, &wake);
	(void)pthread_cond_timedwait(&binding->save_ready, &binding->mutex, &wake);
	*held = SparkMonotonicNs();
}

static void KvBindSaveOne(SparkStageKvBinding *binding, uint64_t *held)
{
	SparkKvPageCacheSaveWork work;
	SparkStatus st = SparkKvPageCacheSaveTake(&binding->page_cache, &work);
	if ( st == SPARK_STATUS_BUSY ) {
		KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, *held);
		(void)SparkKvSnapshotFlush(binding->page_cache.snapshot->store);
		(void)KvBindLock(binding, held);
		st = SparkKvPageCacheSaveTake(&binding->page_cache, &work);
		if ( st == SPARK_STATUS_BUSY ) {
			if ( binding->save_stop == 0u )
				KvBindSaveWait(binding, held);
			return;
		}
	}
	if ( st != SPARK_STATUS_OK )
		return;
	binding->save_running = 1u;
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, *held);
	const SparkStatus copy = SparkKvPageCacheSaveCopy(&binding->page_cache, &work);
	(void)KvBindLock(binding, held);
	if ( SparkKvPageCacheSaveFinish(&binding->page_cache, &work, copy) == SPARK_STATUS_OK )
		binding->counters.save_worker_page_count++;
	else
		binding->counters.save_worker_failure_count++;
	binding->save_running = 0u;
}

static void *KvBindSaveMain(void *context)
{
	SparkStageKvBinding *b = (SparkStageKvBinding *)context;
	uint64_t held = 0u;
	(void)KvBindLock(b, &held);
	for (;;) {
		while ( b->save_stop == 0u &&
			(b->page_cache.snapshot == 0 || SparkKvPageCacheSavePending(&b->page_cache) == 0u ||
			b->save_held != 0u) ) {
			(void)pthread_cond_broadcast(&b->save_idle);
			KvBindSaveWait(b, &held);
		}
		if ( b->save_stop != 0u )
			break;
		KvBindSaveOne(b, &held);
	}
	(void)pthread_cond_broadcast(&b->save_idle);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_SAVE, held);
	return 0;
}

static SparkStatus KvFenceExecImpl(SparkStageKvBinding *binding, SparkDeviceQueue *queue)
{
	if ( binding == 0 || binding->copier_initialized == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SparkKvDeviceCopierFence(&binding->copier, queue);
}

SparkStatus SparkStageKvBindingQuiesce(SparkStageKvBinding *binding, uint64_t timeout_ns)
{
	struct timespec deadline;
	int32_t waited = 0;
	if ( binding == 0 || binding->sync_initialized == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	KvBindDeadline(timeout_ns, &deadline);
	(void)pthread_mutex_lock(&binding->completion_mutex);
	while ( waited == 0 && (binding->completion_count != 0u || binding->completion_running != 0u) )
		waited = (int32_t)pthread_cond_timedwait(&binding->completion_idle,
			&binding->completion_mutex, &deadline);
	const uint32_t queued = binding->completion_count;
	const uint32_t completing = binding->completion_running;
	(void)pthread_mutex_unlock(&binding->completion_mutex);
	(void)pthread_mutex_lock(&binding->mutex);
	while ( waited == 0 && binding->save_running != 0u )
		waited = (int32_t)pthread_cond_timedwait(&binding->save_idle, &binding->mutex, &deadline);
	const uint32_t saving = binding->save_running;
	(void)pthread_mutex_unlock(&binding->mutex);
	if ( queued != 0u || completing != 0u || saving != 0u ) {
		fprintf(stderr, "%s kv binding quiesce timeout queued=%u completing=%u saving=%u\n",
			binding->module_tag, queued, completing, saving);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	return SPARK_STATUS_OK;
}

static void KvJoinWorker(pthread_mutex_t *mtx, uint32_t *stop_flag, pthread_cond_t *cond,
	uint32_t *started, pthread_t thread)
{
	(void)pthread_mutex_lock(mtx);
	*stop_flag = 1u;
	if ( cond != 0 )
		(void)pthread_cond_broadcast(cond);
	(void)pthread_mutex_unlock(mtx);
	if ( *started != 0u )
		(void)pthread_join(thread, 0);
	*started = 0u;
}

void SparkStageKvBindingStop(SparkStageKvBinding *binding)
{
	if ( binding == 0 || binding->sync_initialized == 0u )
		return;
	KvJoinWorker(&binding->mutex, &binding->pool_stop,
		binding->pool_wake_initialized != 0u ? &binding->pool_wake : 0,
		&binding->pool_started, binding->pool_thread);
	KvJoinWorker(&binding->completion_mutex, &binding->completion_stop,
		&binding->completion_ready, &binding->completion_started, binding->completion_thread);
	KvJoinWorker(&binding->mutex, &binding->save_stop,
		&binding->save_ready, &binding->save_started, binding->save_thread);
	KvJoinWorker(&binding->mutex, &binding->restore_stop,
		binding->restore_ready_initialized != 0u ? &binding->restore_ready : 0,
		&binding->restore_started, binding->restore_thread);
	binding->transactions.restore_async = 0u;
}

static SparkStatus KvSnapshotFailed(SparkStageKvBinding *binding)
{
	SparkKvSnapshotStore sample;
	return SparkKvSnapshotStoreSample(&binding->snapshot_store, &sample) == SPARK_STATUS_OK
		? sample.failed_status : SPARK_STATUS_OK;
}

static SparkStatus KvBindSaveDrain(SparkStageKvBinding *binding, uint64_t deadline_ns)
{
	struct timespec wake;
	SparkStatus st = SPARK_STATUS_OK;
	(void)pthread_mutex_lock(&binding->mutex);
	while ( SparkKvPageCacheSavePending(&binding->page_cache) != 0u || binding->save_running != 0u ) {
		const SparkStatus failed = KvSnapshotFailed(binding);
		if ( failed != SPARK_STATUS_OK ) {
			st = failed;
			break;
		}
		if ( SparkMonotonicNs() >= deadline_ns ) {
			st = SPARK_STATUS_BUSY;
			break;
		}
		(void)pthread_cond_signal(&binding->save_ready);
		KvBindDeadline(10000000u, &wake);
		(void)pthread_cond_timedwait(&binding->save_idle, &binding->mutex, &wake);
	}
	(void)pthread_mutex_unlock(&binding->mutex);
	SPARK_RETURN(st);
}

static SparkStatus KvSaveAllLoop(SparkStageKvBinding *b, uint64_t deadline_ns,
	uint32_t *unsaved, uint32_t *ineligible, SparkStatus *drain_out)
{
	SparkStatus st = SPARK_STATUS_OK;
	while ( st == SPARK_STATUS_OK && *unsaved != 0u ) {
		uint32_t marked = 0u;
		uint32_t deferred = 0u;
		uint32_t skipped = 0u;
		(void)pthread_mutex_lock(&b->mutex);
		st = SparkKvPageCacheMarkAllUnsaved(&b->page_cache, b->save_order,
			b->logical_page_count, &marked, &deferred, &skipped);
		KvBindWakeSaver(b);
		(void)pthread_mutex_unlock(&b->mutex);
		if ( st != SPARK_STATUS_OK )
			break;
		*drain_out = KvBindSaveDrain(b, deadline_ns);
		(void)pthread_mutex_lock(&b->mutex);
		st = SparkKvPageCacheCountUnsaved(&b->page_cache, unsaved, ineligible);
		(void)pthread_mutex_unlock(&b->mutex);
		if ( *drain_out != SPARK_STATUS_OK || SparkMonotonicNs() >= deadline_ns )
			break;
		if ( KvSnapshotFailed(b) != SPARK_STATUS_OK || (marked == 0u && deferred == 0u) )
			break;
	}
	return st;
}

static SparkStatus KvSaveAllImpl(SparkStageKvBinding *b, uint64_t deadline_ns,
	uint32_t *saved_out, uint32_t *unsaved_out, uint32_t *ineligible_out)
{
	if ( b == 0 || b->mutex_initialized == 0u || b->page_cache.snapshot == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( saved_out == 0 || unsaved_out == 0 || ineligible_out == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t unsaved_start = 0u;
	uint32_t ineligible = 0u;
	SparkStatus drain = SPARK_STATUS_OK;
	(void)pthread_mutex_lock(&b->mutex);
	SparkKvPageCachePersistAllStates(&b->page_cache);
	SparkStatus st = SparkKvPageCacheCountUnsaved(&b->page_cache, &unsaved_start, &ineligible);
	(void)pthread_mutex_unlock(&b->mutex);
	uint32_t unsaved = unsaved_start;
	if ( st == SPARK_STATUS_OK )
		st = KvSaveAllLoop(b, deadline_ns, &unsaved, &ineligible, &drain);
	(void)SparkKvSnapshotFlush(&b->snapshot_store);
	if ( st == SPARK_STATUS_OK )
		st = SparkKvSnapshotSyncDisk(&b->snapshot_store);
	*saved_out = unsaved_start >= unsaved ? unsaved_start - unsaved : 0u;
	*unsaved_out = unsaved;
	*ineligible_out = ineligible;
	if ( st != SPARK_STATUS_OK )
		SPARK_RETURN(st);
	if ( unsaved == 0u )
		return SPARK_STATUS_OK;
	const SparkStatus failed = KvSnapshotFailed(b);
	if ( failed != SPARK_STATUS_OK )
		SPARK_RETURN(failed);
	if ( drain != SPARK_STATUS_OK )
		SPARK_RETURN(drain);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

static void KvFillPoolCounters(SparkStageKvBinding *b, SparkModelDriverKvStoreCounters *c)
{
	SparkKvPageStore store_sample;
	c->pool_resident_pages = b->arena.resident_block_count;
	c->pool_physical_pages = b->arena.resident_block_capacity;
	c->pool_logical_pages = b->logical_page_count;
	c->pool_retained_pages = b->arena.retained_block_count;
	c->pool_evicted_entries = b->page_cache.evicted_entry_count;
	c->pool_resident_evictions = b->arena.resident_evicted_block_count;
	if ( SparkKvPageStoreSample(&b->page_store, &store_sample) == SPARK_STATUS_OK ) {
		c->spill_write_bytes = store_sample.write_bytes;
		c->spill_read_bytes = store_sample.read_bytes;
		c->spill_digest_mismatches = store_sample.read_digest_mismatch_count;
		c->spill_read_errors = store_sample.read_error_count;
	}
	c->pool_device_bytes = b->pool_mapped_bytes;
	c->pool_generation = b->kv_pool.pool_generation;
	c->pool_reattached = b->kv_pool.reattached;
	c->pool_adopted_pages = b->kv_pool_adopted_pages;
	c->write_alerting = SparkKvWriteMeterAlerting(&b->write_meter, SparkMonotonicNs());
	c->write_bytes = __atomic_load_n(&b->write_meter.written_bytes, __ATOMIC_ACQUIRE);
	c->write_bytes_this_hour = __atomic_load_n(&b->write_meter.window_bytes, __ATOMIC_ACQUIRE);
	c->write_bytes_previous_hour = __atomic_load_n(&b->write_meter.previous_window_bytes, __ATOMIC_ACQUIRE);
	c->write_alerts = __atomic_load_n(&b->write_meter.alert_count, __ATOMIC_ACQUIRE);
}

static void KvFillSnapCounters(SparkStageKvBinding *b, const SparkKvPageCacheSnapshot *snap,
	SparkModelDriverKvStoreCounters *c)
{
	SparkKvSnapshotStore sample;
	uint64_t matching = 0u;
	uint64_t foreign = 0u;
	c->save_count = snap->save_count;
	c->save_page_count = snap->save_page_count;
	c->save_ns = snap->save_ns;
	c->save_failure_count = snap->save_failure_count;
	c->save_deferred_count = snap->save_deferred_count + snap->save_skipped_count;
	c->restore_count = snap->restore_count;
	c->restore_page_count = snap->restore_page_count;
	c->restore_ns = snap->restore_ns;
	c->restore_miss_count = snap->restore_miss_count;
	c->restore_corrupt_count = snap->restore_corrupt_count;
	c->restore_read_error_count = snap->restore_read_error_count;
	c->restore_failure_count = snap->restore_failure_count;
	if ( SparkKvSnapshotStoreSample(&b->snapshot_store, &sample) == SPARK_STATUS_OK ) {
		c->store_failed_status = (uint32_t)sample.failed_status;
		c->store_used_bytes = sample.used_bytes;
		c->store_maximum_bytes = sample.quota_bytes;
		c->store_file_count = sample.file_count;
		c->store_checksum_failure_count = sample.checksum_failure_count;
		c->store_removed_temporary_count = sample.removed_temporary_count;
		c->store_eviction_count = sample.eviction_count;
		c->store_write_failure_count = sample.write_failure_count;
		c->store_queue_full_count = sample.queue_full_count;
		c->store_queued_count = sample.queued_count;
	}
	if ( SparkKvSnapshotCountLayout(&b->snapshot_store, b->layout_sha256, &matching, &foreign) == SPARK_STATUS_OK )
		c->store_foreign_layout_file_count = foreign;
	c->attached = 1u;
}

static void KvStoreCountersImpl(SparkStageKvBinding *binding, SparkModelDriverKvStoreCounters *counters)
{
	if ( counters == 0 )
		return;
	memset(counters, 0, sizeof(*counters));
	if ( binding == 0 || binding->mutex_initialized == 0u )
		return;
	(void)pthread_mutex_lock(&binding->mutex);
	KvFillPoolCounters(binding, counters);
	if ( binding->page_cache.snapshot != 0 )
		KvFillSnapCounters(binding, binding->page_cache.snapshot, counters);
	(void)pthread_mutex_unlock(&binding->mutex);
}

static SparkStatus KvSampleCountersImpl(SparkStageKvBinding *binding, SparkStageKvBindingCounters *counters)
{
	if ( binding == 0 || counters == 0 || binding->sync_initialized == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageKvBindingCounters sample;
	(void)pthread_mutex_lock(&binding->completion_mutex);
	sample = binding->counters;
	(void)pthread_mutex_unlock(&binding->completion_mutex);
	(void)pthread_mutex_lock(&binding->mutex);
	memcpy(sample.lock_sites, binding->counters.lock_sites, sizeof(sample.lock_sites));
	sample.save_worker_page_count = binding->counters.save_worker_page_count;
	sample.save_worker_failure_count = binding->counters.save_worker_failure_count;
	sample.copy_on_write_count = binding->copier.copy_count;
	sample.copy_on_write_bytes = binding->copier.copy_bytes;
	(void)pthread_mutex_unlock(&binding->mutex);
	*counters = sample;
	return SPARK_STATUS_OK;
}

#endif
