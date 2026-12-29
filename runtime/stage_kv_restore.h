#ifndef SPARKPIPE_STAGE_KV_RESTORE_H
#define SPARKPIPE_STAGE_KV_RESTORE_H

#include "stage_kv_snapshot.h"

static void *KvBindCompletionMain(void *context);
static void *KvBindSaveMain(void *context);

_Static_assert(SPARK_STAGE_KV_RESTORE_SLOTS <= 64u, "restore slots are held in a 64-bit mask");

static SparkStageKvRestoreSlot *KvBindRestoreFind(SparkStageKvBinding *binding,
	const SparkModelDriverCacheIdentity *identity, uint32_t token_count)
{
	for ( uint32_t index = 0u; index < SPARK_STAGE_KV_RESTORE_SLOTS; ++index ) {
		if ( binding->restores[index].state != SPARK_STAGE_KV_RESTORE_FREE &&
			binding->restores[index].token_count == token_count &&
			memcmp(&binding->restores[index].identity, identity, sizeof(*identity)) == 0 )
			return &binding->restores[index];
	}
	return 0;
}

static SparkStageKvRestoreSlot *KvBindRestoreFree(SparkStageKvBinding *binding, uint64_t held)
{
	SparkStageKvRestoreSlot *oldest = 0;
	for ( uint32_t index = 0u; index < SPARK_STAGE_KV_RESTORE_SLOTS; ++index ) {
		if ( binding->restores[index].state == SPARK_STAGE_KV_RESTORE_FREE )
			return &binding->restores[index];
		uint32_t unheld = (held & (UINT64_C(1) << index)) == 0u ? 1u : 0u;
		if ( binding->restores[index].state == SPARK_STAGE_KV_RESTORE_DONE && unheld &&
			(!oldest || binding->restores[index].done_ns < oldest->done_ns) )
			oldest = &binding->restores[index];
	}
	return oldest;
}

static uint32_t KvSnapshotCanRestore(const SparkStageKvBinding *binding,
	const SparkModelDriverCacheIdentity *identity, uint32_t token_count)
{
	SparkKvSnapshotKey key;
	if ( !binding->page_cache.snapshot || !binding->page_cache.snapshot->store )
		return 0u;
	if ( !identity || !token_count )
		return 0u;
	memset(&key, 0, sizeof(key));
	memcpy(key.layout_sha256, binding->page_cache.snapshot->layout_sha256, sizeof(key.layout_sha256));
	memcpy(key.identity_sha256, identity->sha256, sizeof(key.identity_sha256));
	key.token_count = token_count;
	if ( binding->page_cache.state_store ) {
		key.file_kind = SPARK_KV_SNAPSHOT_FILE_STATE;
		if ( !SparkKvSnapshotStored(binding->page_cache.snapshot->store, &key) )
			return 0u;
		if ( SparkKvPageCacheHasEntry(&binding->page_cache, identity, token_count) )
			return 1u;
	}
	key.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
	return SparkKvSnapshotStored(binding->page_cache.snapshot->store, &key);
}

static uint32_t KvBindRestoreWanted(SparkStageKvBinding *binding,
	const SparkModelDriverCacheLane *lane, uint64_t *held)
{
	if ( !(lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX) || !lane->prefix_token_count )
		return 0u;
	if ( binding->page_cache.sequences[lane->resident_sequence_slot].sequence_id == lane->sequence_id )
		return 0u;
	SparkStageKvRestoreSlot *slot = KvBindRestoreFind(binding, &lane->prefix_identity, lane->prefix_token_count);
	if ( slot )
		*held |= UINT64_C(1) << (uint32_t)(slot - binding->restores);
	if ( slot && slot->state == SPARK_STAGE_KV_RESTORE_DONE )
		return 0u;
	if ( SparkKvPageCachePrefixReady(&binding->page_cache, &lane->prefix_identity, lane->prefix_token_count) ||
		!SparkKvPageCacheImportShared(&binding->page_cache, &lane->prefix_identity,
			lane->prefix_token_count) )
		return 0u;
	if ( slot )
		return 1u;
	if ( !KvSnapshotCanRestore(binding, &lane->prefix_identity, lane->prefix_token_count) ) {
		binding->snapshot.restore_miss_count++;
		return 0u;
	}
	SparkStageKvRestoreSlot *free_slot = KvBindRestoreFree(binding, *held);
	if ( !free_slot )
		return 1u;
	memset(free_slot, 0, sizeof(*free_slot));
	free_slot->identity = lane->prefix_identity;
	free_slot->token_count = lane->prefix_token_count;
	free_slot->state = SPARK_STAGE_KV_RESTORE_QUEUED;
	*held |= UINT64_C(1) << (uint32_t)(free_slot - binding->restores);
	binding->restore_jobs++;
	pthread_cond_signal(&binding->restore_ready);
	return 1u;
}

static void KvBindRestoreQueue(SparkStageKvBinding *binding,
	const SparkModelDriverCacheIdentity *identity, uint32_t token_count)
{
	if ( SparkKvPageCachePrefixReady(&binding->page_cache, identity, token_count) ||
		KvBindRestoreFind(binding, identity, token_count) )
		return;
	if ( !SparkKvPageCacheImportShared(&binding->page_cache, identity, token_count) ||
		!KvSnapshotCanRestore(binding, identity, token_count) )
		return;
	SparkStageKvRestoreSlot *slot = KvBindRestoreFree(binding, 0u);
	if ( !slot )
		return;
	memset(slot, 0, sizeof(*slot));
	slot->identity = *identity;
	slot->token_count = token_count;
	slot->state = SPARK_STAGE_KV_RESTORE_QUEUED;
	binding->restore_jobs++;
	binding->restore_hinted_jobs++;
	pthread_cond_signal(&binding->restore_ready);
}

static SparkStatus KvBindHint(SparkStageKvBinding *binding,
	const SparkModelDriverAdmissionRequest *request, SparkModelDriverAdmissionDecision *decision)
{
	uint64_t held;
	SparkModelDriverInitializeAdmissionDecision(decision);
	if ( !SparkModelDriverAdmissionRequestIsValid(request) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = KvBindLock(binding, &held);
	if ( status )
		SPARK_RETURN(status);
	binding->restore_hints++;
	if ( binding->page_cache.snapshot && binding->restore_started ) {
		for ( uint32_t lane = 0u; lane < request->cache_lane_count; ++lane )
			KvBindRestoreQueue(binding, &request->cache_lanes[lane].prefix_identity,
				request->cache_lanes[lane].prefix_token_count);
	}
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_RESTORE, held);
	decision->accepted = 1u;
	decision->rejection_reason = SPARK_MODEL_DRIVER_ADMISSION_ACCEPTED;
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindProbe(SparkStageKvBinding *binding,
	const SparkModelDriverAdmissionRequest *request, SparkModelDriverAdmissionDecision *decision)
{
	SparkModelDriverCacheProbe probe;
	uint64_t held;
	SparkModelDriverInitializeAdmissionDecision(decision);
	if ( !SparkModelDriverAdmissionRequestIsValid(request) || request->cache_lane_count != 1u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = KvBindLock(binding, &held);
	if ( status )
		SPARK_RETURN(status);
	SparkKvPageCacheProbePrefix(&binding->page_cache, &request->cache_lanes[0].prefix_identity,
		request->cache_lanes[0].prefix_token_count, &probe);
	KvBindUnlock(binding, SPARK_STAGE_KV_LOCK_SITE_RESTORE, held);
	decision->accepted = 1u;
	decision->rejection_reason = SPARK_MODEL_DRIVER_ADMISSION_ACCEPTED;
	SparkModelDriverStoreCacheProbe(decision, &probe);
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindRestoreGate(SparkStageKvBinding *binding,
	const SparkModelDriverAdmissionRequest *request, uint64_t *restore_held_out)
{
	uint64_t held = 0u;
	uint32_t waiting = 0u;
	*restore_held_out = 0u;
	if ( request->admission_flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE ||
		!binding->page_cache.snapshot || !binding->restore_started )
		return SPARK_STATUS_OK;
	for ( uint32_t lane = 0u; lane < request->cache_lane_count; ++lane ) {
		uint32_t slot = request->cache_lanes[lane].resident_sequence_slot;
		if ( binding->transactions.lanes[slot].phase == SPARK_KV_LANE_TRANSACTION_EMPTY )
			waiting += KvBindRestoreWanted(binding, &request->cache_lanes[lane], &held);
	}
	*restore_held_out = held;
	if ( !waiting )
		return SPARK_STATUS_OK;
	binding->restore_pending_answers++;
	return SPARK_STATUS_PENDING;
}

static SparkStatus KvBindRestoreRun(SparkStageKvBinding *binding, SparkStageKvRestoreSlot *slot)
{
	SparkKvPageCacheRestoreJob *job = &binding->restore_job;
	SparkStatus status = SparkKvPageCacheRestoreBegin(&binding->page_cache, job,
		&slot->identity, slot->token_count);
	if ( status != SPARK_STATUS_PENDING )
		return status;
	pthread_mutex_unlock(&binding->mutex);
	status = SparkKvPageCacheRestoreReadChain(&binding->page_cache, job);
	pthread_mutex_lock(&binding->mutex);
	while ( !status ) {
		status = SparkKvPageCacheRestoreAdvance(&binding->page_cache, job);
		if ( status || job->need == SPARK_KV_PAGE_CACHE_RESTORE_DONE ||
			binding->restore_stop )
			break;
		pthread_mutex_unlock(&binding->mutex);
		status = SparkKvPageCacheRestoreRead(&binding->page_cache, job);
		pthread_mutex_lock(&binding->mutex);
		if ( !status )
			status = SparkKvPageCacheRestoreApply(&binding->page_cache, job);
	}
	__atomic_fetch_add(&binding->restore_imported_pages, job->imported_pages, __ATOMIC_RELEASE);
	return SparkKvPageCacheRestoreFinish(&binding->page_cache, job, status);
}

static void *KvBindRestoreMain(void *context)
{
	SparkStageKvBinding *binding = (SparkStageKvBinding *)context;
	pthread_mutex_lock(&binding->mutex);
	while ( !binding->restore_stop ) {
		SparkStageKvRestoreSlot *slot = 0;
		for ( uint32_t index = 0u; !slot && index < SPARK_STAGE_KV_RESTORE_SLOTS; ++index ) {
			if ( binding->restores[index].state == SPARK_STAGE_KV_RESTORE_QUEUED )
				slot = &binding->restores[index];
		}
		if ( !slot ) {
			pthread_cond_wait(&binding->restore_ready, &binding->mutex);
			continue;
		}
		slot->state = SPARK_STAGE_KV_RESTORE_RUNNING;
		slot->status = KvBindRestoreRun(binding, slot);
		slot->done_ns = SparkMonotonicNs();
		slot->state = SPARK_STAGE_KV_RESTORE_DONE;
	}
	pthread_mutex_unlock(&binding->mutex);
	return 0;
}

static SparkStatus kv_restore_init(SparkStageKvBinding *binding)
{
	binding->restore_job.links = calloc(binding->pages_per_sequence,
		sizeof(*binding->restore_job.links));
	if ( !KvBindPin(binding, &binding->restore_page, binding->page_bytes) )
		binding->restore_job.page = (uint8_t *)binding->restore_page.host;
	if ( binding->page_cache.state_store )
		binding->restore_job.state = malloc((size_t)binding->page_cache.state_store->page_bytes);
	uint32_t bad_state = binding->page_cache.state_store && !binding->restore_job.state ? 1u : 0u;
	if ( !binding->restore_job.links || !binding->restore_job.page || bad_state )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( pthread_cond_init(&binding->restore_ready, 0) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	binding->restore_ready_initialized = 1u;
	binding->transactions.restore_async = 1u;
	if ( pthread_create(&binding->restore_thread, 0, KvBindRestoreMain, binding) ) {
		binding->transactions.restore_async = 0u;
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	binding->restore_started = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindInitSyncPrims(SparkStageKvBinding *b)
{
	if ( pthread_mutex_init(&b->completion_mutex, 0) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( pthread_cond_init(&b->completion_ready, 0) ) {
		pthread_mutex_destroy(&b->completion_mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( pthread_cond_init(&b->completion_idle, 0) ) {
		pthread_cond_destroy(&b->completion_ready);
		pthread_mutex_destroy(&b->completion_mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( pthread_cond_init(&b->save_ready, 0) ) {
		pthread_cond_destroy(&b->completion_idle);
		pthread_cond_destroy(&b->completion_ready);
		pthread_mutex_destroy(&b->completion_mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( pthread_cond_init(&b->save_idle, 0) ) {
		pthread_cond_destroy(&b->save_ready);
		pthread_cond_destroy(&b->completion_idle);
		pthread_cond_destroy(&b->completion_ready);
		pthread_mutex_destroy(&b->completion_mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	b->sync_initialized = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindStartAsync(SparkStageKvBinding *binding)
{
	SparkStatus status = KvBindAttachCopier(binding);
	if ( !status )
		status = kv_completions_alloc(binding);
	if ( !status )
		status = KvBindInitSyncPrims(binding);
	if ( status )
		SPARK_RETURN(status);
	if ( pthread_create(&binding->completion_thread, 0, KvBindCompletionMain, binding) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	binding->completion_started = 1u;
	if ( pthread_create(&binding->save_thread, 0, KvBindSaveMain, binding) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	binding->save_started = 1u;
	status = kv_restore_init(binding);
	if ( status )
		SPARK_RETURN(status);
	fprintf(stderr, "%s kv binding async completion_records=%u copy_on_write=device copy_queue=own restore=worker\n",
		binding->module_tag, binding->pipeline_slot_count);
	return SPARK_STATUS_OK;
}

#endif
