#ifndef SPARKPIPE_STAGE_KV_ASYNC_H
#define SPARKPIPE_STAGE_KV_ASYNC_H

#include "stage_kv_capture.h"

static void KvFinishWaitDone(void *context, SparkStatus status)
{
	SparkStageKvFinishWaiter *waiter = (SparkStageKvFinishWaiter *)context;
	pthread_mutex_lock(&waiter->mutex);
	waiter->status = status;
	waiter->done = 1u;
	pthread_cond_signal(&waiter->condition);
	pthread_mutex_unlock(&waiter->mutex);
}

SparkStatus SparkStageKvBindingFinishWait(SparkStageKvBinding *binding, uint32_t dispatch_slot,
	const SparkStageKvBindingCompletion *completion)
{
	if ( !completion || completion->finished_function )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageKvFinishWaiter waiter;
	memset(&waiter, 0, sizeof(waiter));
	if ( pthread_mutex_init(&waiter.mutex, 0) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( KvCondInit(&waiter.condition) ) {
		pthread_mutex_destroy(&waiter.mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStageKvBindingCompletion queued = *completion;
	queued.finished_function = KvFinishWaitDone;
	queued.finished_context = &waiter;
	SparkStatus st = SparkStageKvBindingFinishAsync(binding, dispatch_slot, &queued);
	if ( !st ) {
		pthread_mutex_lock(&waiter.mutex);
		while ( !waiter.done )
			pthread_cond_wait(&waiter.condition, &waiter.mutex);
		st = waiter.status;
		pthread_mutex_unlock(&waiter.mutex);
	}
	pthread_cond_destroy(&waiter.condition);
	pthread_mutex_destroy(&waiter.mutex);
	SPARK_RETURN(st);
}

static SparkStatus KvApplyCompletion(SparkStageKvBinding *b,
	const SparkStageKvBindingCompletionRecord *rec, SparkStatus status)
{
	SparkStatus res = rec->verify
		? SparkKvLaneTransactionsFinishVerify(&b->transactions, rec->resident_slots,
			rec->lane_count, status, rec->next_positions)
		: SparkKvLaneTransactionsFinish(&b->transactions, rec->resident_slots,
			rec->lane_count, status, rec->extra_tokens);
	for ( uint32_t i = 0u; i < rec->lane_count; ++i ) {
		uint32_t resident = rec->resident_slots[i];
		if ( resident >= b->resident_sequence_capacity )
			continue;
		atomic_store_explicit(&b->lane_bound[resident],
			!res ? rec->bound[i] : 0u, memory_order_release);
		if ( rec->verify && b->lane_staged_pages ) {
			b->lane_staged_pages[resident] = SPARK_KV_CACHE_NO_BLOCK;
			KvReclaimStagedSlot(b, resident);
		}
		if ( !res ) {
			atomic_store_explicit(&b->lane_sequence_ids[resident], rec->sequence_ids[i], memory_order_release);
			atomic_store_explicit(&b->lane_next_positions[resident], rec->next_positions[i], memory_order_release);
		} else {
			memset(b->page_table_shadow + (uint64_t)resident * b->pages_per_sequence,
				0xff, (size_t)b->pages_per_sequence * sizeof(uint32_t));
		}
	}
	return res;
}

uint32_t SparkStageKvBindingResidentCount(const SparkStageKvBinding *binding)
{
	uint32_t count = 0u;
	if ( !binding || !binding->lane_bound )
		return 0u;
	for ( uint32_t i = 0u; i < binding->resident_sequence_capacity; ++i )
		count += atomic_load_explicit(&binding->lane_bound[i], memory_order_acquire);
	return count;
}

static SparkStatus KvRunCompletionRecord(SparkStageKvBinding *b,
	const SparkStageKvBindingCompletionRecord *rec)
{
	uint64_t held = 0u;
	uint32_t raced = 0u;
	if ( KvBindLock(b, &held) )
		return SPARK_STATUS_INTERNAL_ERROR;
	const KvWriteStatesReq wreq = {
		rec->resident_slots, rec->lane_count, rec->status,
		SPARK_STAGE_KV_LOCK_SITE_FINISH, &held, &raced
	};
	SparkStatus res = KvBindWriteStates(b, &wreq);
	if ( !raced ) {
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
		pthread_mutex_lock(&b->completion_mutex);
		while ( !b->completion_count && !b->completion_stop )
			pthread_cond_wait(&b->completion_ready, &b->completion_mutex);
		if ( !b->completion_count ) {
			pthread_mutex_unlock(&b->completion_mutex);
			break;
		}
		uint32_t slot = b->completion_queue[b->completion_head];
		b->completion_head = (b->completion_head + 1u) % b->pipeline_slot_count;
		b->completion_count--;
		b->completion_running = 1u;
		pthread_mutex_unlock(&b->completion_mutex);
		SparkStageKvBindingCompletionRecord *rec = &b->completion_records[slot];
		SparkStatus res = KvRunCompletionRecord(b, rec);
		const SparkStageKvBindingFinishedFunction fn = rec->finished_function;
		void *fn_ctx = rec->finished_context;
		pthread_mutex_lock(&b->completion_mutex);
		uint64_t waited = SparkMonotonicNs() - rec->queued_ns;
		b->counters.completion_count++;
		b->counters.completion_queue_total_ns += waited;
		if ( waited > b->counters.completion_queue_max_ns )
			b->counters.completion_queue_max_ns = waited;
		rec->state = SPARK_STAGE_KV_COMPLETION_FREE;
		pthread_mutex_unlock(&b->completion_mutex);
		fn(fn_ctx, res);
		pthread_mutex_lock(&b->completion_mutex);
		b->completion_running = 0u;
		if ( !b->completion_count )
			pthread_cond_broadcast(&b->completion_idle);
		pthread_mutex_unlock(&b->completion_mutex);
	}
	return 0;
}

SparkStatus SparkStageKvBindingHoldSaves(SparkStageKvBinding *binding, uint32_t hold)
{
	uint64_t held = 0u;
	if ( !binding )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = KvBindLock(binding, &held);
	if ( st )
		SPARK_RETURN(st);
	binding->save_held = hold ? 1u : 0u;
	if ( !binding->save_held )
		pthread_cond_broadcast(&binding->save_ready);
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, held);
	return SPARK_STATUS_OK;
}

static void KvBindSaveWait(SparkStageKvBinding *binding, uint64_t *held)
{
	struct timespec wake;
	KvBindAccount(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, *held);
	KvBindDeadline(SPARK_STAGE_KV_SAVE_IDLE_WAKE_NS, &wake);
	pthread_cond_timedwait(&binding->save_ready, &binding->mutex, &wake);
	*held = SparkMonotonicNs();
}

static void KvBindSaveOne(SparkStageKvBinding *binding, uint64_t *held)
{
	SparkKvPageCacheSaveWork work;
	SparkStatus st = SparkKvPageCacheSaveTake(&binding->page_cache, &work);
	if ( st == SPARK_STATUS_BUSY ) {
		KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, *held);
		SparkKvSnapshotFlush(binding->page_cache.snapshot->store);
		KvBindLock(binding, held);
		st = SparkKvPageCacheSaveTake(&binding->page_cache, &work);
		if ( st == SPARK_STATUS_BUSY ) {
			if ( !binding->save_stop )
				KvBindSaveWait(binding, held);
			return;
		}
	}
	if ( st )
		return;
	binding->save_running = 1u;
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_SAVE, *held);
	SparkStatus copy = SparkKvPageCacheSaveCopy(&binding->page_cache, &work);
	KvBindLock(binding, held);
	if ( !SparkKvPageCacheSaveFinish(&binding->page_cache, &work, copy) )
		binding->counters.save_worker_page_count++;
	else
		binding->counters.save_worker_failure_count++;
	binding->save_running = 0u;
	pthread_cond_broadcast(&binding->save_idle);
}

static void *KvBindSaveMain(void *context)
{
	SparkStageKvBinding *b = (SparkStageKvBinding *)context;
	uint64_t held = 0u;
	KvBindLock(b, &held);
	for (;;) {
		while ( !b->save_stop &&
			(!b->page_cache.snapshot || !SparkKvPageCacheSavePending(&b->page_cache) ||
			b->save_held) ) {
			pthread_cond_broadcast(&b->save_idle);
			KvBindSaveWait(b, &held);
		}
		if ( b->save_stop )
			break;
		KvBindSaveOne(b, &held);
	}
	pthread_cond_broadcast(&b->save_idle);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_SAVE, held);
	return 0;
}

SparkStatus SparkStageKvBindingFenceExecution(SparkStageKvBinding *binding, SparkDeviceQueue *queue)
{
	if ( !binding || !binding->copier_initialized )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SparkKvDeviceCopierFence(&binding->copier, queue);
}

SparkStatus SparkStageKvBindingQuiesce(SparkStageKvBinding *binding, uint64_t timeout_ns)
{
	struct timespec deadline;
	int32_t waited = 0;
	if ( !binding || !binding->sync_initialized )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	KvBindDeadline(timeout_ns, &deadline);
	pthread_mutex_lock(&binding->completion_mutex);
	while ( !waited && (binding->completion_count || binding->completion_running) )
		waited = (int32_t)pthread_cond_timedwait(&binding->completion_idle,
			&binding->completion_mutex, &deadline);
	uint32_t queued = binding->completion_count, completing = binding->completion_running;
	pthread_mutex_unlock(&binding->completion_mutex);
	pthread_mutex_lock(&binding->mutex);
	while ( !waited && binding->save_running )
		waited = (int32_t)pthread_cond_timedwait(&binding->save_idle, &binding->mutex, &deadline);
	uint32_t saving = binding->save_running;
	pthread_mutex_unlock(&binding->mutex);
	if ( queued || completing || saving ) {
		fprintf(stderr, "%s kv binding quiesce timeout queued=%u completing=%u saving=%u\n",
			binding->module_tag, queued, completing, saving);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	return SPARK_STATUS_OK;
}

static void KvJoinWorker(pthread_mutex_t *mtx, uint32_t *stop_flag, pthread_cond_t *cond,
	uint32_t *started, pthread_t thread)
{
	pthread_mutex_lock(mtx);
	*stop_flag = 1u;
	if ( cond )
		pthread_cond_broadcast(cond);
	pthread_mutex_unlock(mtx);
	if ( *started )
		pthread_join(thread, 0);
	*started = 0u;
}

void SparkStageKvBindingStop(SparkStageKvBinding *binding)
{
	if ( !binding || !binding->sync_initialized )
		return;
	KvJoinWorker(&binding->mutex, &binding->pool_stop,
		binding->pool_wake_initialized ? &binding->pool_wake : 0,
		&binding->pool_started, binding->pool_thread);
	KvJoinWorker(&binding->completion_mutex, &binding->completion_stop,
		&binding->completion_ready, &binding->completion_started, binding->completion_thread);
	KvJoinWorker(&binding->mutex, &binding->save_stop,
		&binding->save_ready, &binding->save_started, binding->save_thread);
	KvJoinWorker(&binding->mutex, &binding->restore_stop,
		binding->restore_ready_initialized ? &binding->restore_ready : 0,
		&binding->restore_started, binding->restore_thread);
	binding->transactions.restore_async = 0u;
}

static SparkStatus KvSnapshotFailed(SparkStageKvBinding *binding)
{
	SparkKvSnapshotStore sample;
	return !SparkKvSnapshotStoreSample(&binding->snapshot_store, &sample)
		? sample.failed_status : SPARK_STATUS_OK;
}

static SparkStatus KvBindSaveDrain(SparkStageKvBinding *binding, uint64_t deadline_ns)
{
	struct timespec wake;
	SparkStatus st = SPARK_STATUS_OK;
	pthread_mutex_lock(&binding->mutex);
	while ( SparkKvPageCacheSavePending(&binding->page_cache) || binding->save_running ) {
		SparkStatus failed = KvSnapshotFailed(binding);
		if ( failed ) {
			st = failed;
			break;
		}
		if ( SparkMonotonicNs() >= deadline_ns ) {
			st = SPARK_STATUS_BUSY;
			break;
		}
		pthread_cond_signal(&binding->save_ready);
		KvBindDeadline(10000000u, &wake);
		pthread_cond_timedwait(&binding->save_idle, &binding->mutex, &wake);
	}
	pthread_mutex_unlock(&binding->mutex);
	SPARK_RETURN(st);
}

static SparkStatus KvSaveAllLoop(SparkStageKvBinding *b, uint64_t deadline_ns,
	uint32_t *unsaved, uint32_t *ineligible, SparkStatus *drain_out)
{
	SparkStatus st = SPARK_STATUS_OK;
	while ( !st && *unsaved ) {
		uint32_t marked = 0u, deferred = 0u, skipped = 0u;
		pthread_mutex_lock(&b->mutex);
		st = SparkKvPageCacheMarkAllUnsaved(&b->page_cache, b->save_order,
			b->logical_page_count, &marked, &deferred, &skipped);
		KvBindWakeSaver(b);
		pthread_mutex_unlock(&b->mutex);
		if ( st )
			break;
		*drain_out = KvBindSaveDrain(b, deadline_ns);
		pthread_mutex_lock(&b->mutex);
		st = SparkKvPageCacheCountUnsaved(&b->page_cache, unsaved, ineligible);
		pthread_mutex_unlock(&b->mutex);
		if ( *drain_out || SparkMonotonicNs() >= deadline_ns )
			break;
		if ( KvSnapshotFailed(b) || (!marked && !deferred) )
			break;
	}
	return st;
}

SparkStatus SparkStageKvBindingSaveAll(SparkStageKvBinding *b, uint64_t deadline_ns,
	uint32_t *saved_out, uint32_t *unsaved_out, uint32_t *ineligible_out)
{
	if ( !b || !b->mutex_initialized || !b->page_cache.snapshot )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !saved_out || !unsaved_out || !ineligible_out )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t unsaved_start = 0u, ineligible = 0u;
	SparkStatus drain = SPARK_STATUS_OK;
	pthread_mutex_lock(&b->mutex);
	SparkKvPageCachePersistAllStates(&b->page_cache);
	SparkStatus st = SparkKvPageCacheCountUnsaved(&b->page_cache, &unsaved_start, &ineligible);
	pthread_mutex_unlock(&b->mutex);
	uint32_t unsaved = unsaved_start;
	if ( !st )
		st = KvSaveAllLoop(b, deadline_ns, &unsaved, &ineligible, &drain);
	SparkKvSnapshotFlush(&b->snapshot_store);
	if ( !st )
		st = SparkKvSnapshotSyncDisk(&b->snapshot_store);
	*saved_out = unsaved_start >= unsaved ? unsaved_start - unsaved : 0u;
	*unsaved_out = unsaved;
	*ineligible_out = ineligible;
	if ( st )
		SPARK_RETURN(st);
	if ( !unsaved )
		return SPARK_STATUS_OK;
	SparkStatus failed = KvSnapshotFailed(b);
	if ( failed )
		SPARK_RETURN(failed);
	if ( drain )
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
	if ( !SparkKvPageStoreSample(&b->page_store, &store_sample) ) {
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
	uint64_t matching = 0u, foreign = 0u;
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
	if ( !SparkKvSnapshotStoreSample(&b->snapshot_store, &sample) ) {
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
	if ( !SparkKvSnapshotCountLayout(&b->snapshot_store, b->layout_sha256, &matching, &foreign) )
		c->store_foreign_layout_file_count = foreign;
	c->attached = 1u;
}

void SparkStageKvBindingKvStoreCounters(SparkStageKvBinding *binding, SparkModelDriverKvStoreCounters *counters)
{
	if ( !counters )
		return;
	memset(counters, 0, sizeof(*counters));
	if ( !binding || !binding->mutex_initialized )
		return;
	pthread_mutex_lock(&binding->mutex);
	KvFillPoolCounters(binding, counters);
	if ( binding->page_cache.snapshot )
		KvFillSnapCounters(binding, binding->page_cache.snapshot, counters);
	pthread_mutex_unlock(&binding->mutex);
}

SparkStatus SparkStageKvBindingSampleCounters(SparkStageKvBinding *binding, SparkStageKvBindingCounters *counters)
{
	if ( !binding || !counters || !binding->sync_initialized )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageKvBindingCounters sample = {0};
	pthread_mutex_lock(&binding->completion_mutex);
	memcpy(&sample.entry_count, &binding->counters.entry_count, 6u * sizeof(uint64_t));
	pthread_mutex_unlock(&binding->completion_mutex);
	pthread_mutex_lock(&binding->mutex);
	memcpy(sample.lock_sites, binding->counters.lock_sites, sizeof(sample.lock_sites));
	sample.save_worker_page_count = binding->counters.save_worker_page_count;
	sample.save_worker_failure_count = binding->counters.save_worker_failure_count;
	sample.copy_on_write_count = binding->copier.copy_count;
	sample.copy_on_write_bytes = binding->copier.copy_bytes;
	pthread_mutex_unlock(&binding->mutex);
	*counters = sample;
	return SPARK_STATUS_OK;
}

#endif
