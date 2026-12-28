#ifndef SPARKPIPE_KV_PAGE_STORE_WORKER_H
#define SPARKPIPE_KV_PAGE_STORE_WORKER_H

#include "kv_page_store_io.h"

static uint32_t kvps_find_queued_job(SparkKvPageStoreWorker *worker)
{
	uint32_t cap = worker->store->transfer_capacity;
	uint32_t idx;
	for (idx = 0u; idx < cap; idx++) {
		uint32_t job_idx = (worker->next_job_index + idx) % cap;
		if (worker->jobs[job_idx].state == SPARK_KV_PAGE_STORE_JOB_QUEUED)
			return job_idx;
	}
	return cap;
}

static SparkStatus kvps_release_slot(
	SparkKvPageStoreWorker *worker, uint32_t page, uint32_t slot)
{
	SparkKvPageStore *store = worker->store;
	if (page >= store->logical_page_capacity || slot >= worker->backing_slot_capacity ||
		store->backing_page_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (worker->backing_slots_by_logical_page[page] != slot ||
		worker->logical_pages_by_backing_slot[slot] != page)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	worker->backing_slots_by_logical_page[page] = SPARK_KV_CACHE_NO_BLOCK;
	worker->logical_pages_by_backing_slot[slot] = SPARK_KV_CACHE_NO_BLOCK;
	store->valid_pages[page] = SPARK_KV_PAGE_STORE_PAGE_INVALID;
	store->generations[page] = 0u;
	store->backing_page_count--;
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
	if ((store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u &&
		store->page_bytes >= SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) {
		worker->slot_reclaim_pending[slot] = 1u;
		(void)pthread_cond_broadcast(&worker->condition);
	}
#endif
	return SPARK_STATUS_OK;
}

static inline void kvps_forget_write_fail(SparkKvPageStore *store, uint32_t page)
{
	if (store->valid_pages[page] != SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED)
		return;
	store->valid_pages[page] = SPARK_KV_PAGE_STORE_PAGE_INVALID;
	store->generations[page] = 0u;
}

static uint32_t kvps_find_free_slot(
	SparkKvPageStoreWorker *worker, uint32_t *reclaiming_out)
{
	uint32_t idx;
	uint32_t pending = SPARK_KV_CACHE_NO_BLOCK;
	*reclaiming_out = 0u;
	for (idx = 0u; idx < worker->backing_slot_capacity; idx++) {
		if (worker->logical_pages_by_backing_slot[idx] != SPARK_KV_CACHE_NO_BLOCK)
			continue;
		if (worker->slot_reclaim_pending[idx] == 0u)
			return idx;
		if (worker->slot_reclaim_pending[idx] == 1u && pending == SPARK_KV_CACHE_NO_BLOCK)
			pending = idx;
		else if (worker->slot_reclaim_pending[idx] == 2u)
			*reclaiming_out = 1u;
	}
	if (pending != SPARK_KV_CACHE_NO_BLOCK) {
		worker->slot_reclaim_pending[pending] = 0u;
		return pending;
	}
	return SPARK_KV_CACHE_NO_BLOCK;
}

static uint32_t kvps_find_reclaim_slot(const SparkKvPageStoreWorker *worker)
{
	uint32_t idx;
	for (idx = 0u; idx < worker->backing_slot_capacity; idx++) {
		if (worker->logical_pages_by_backing_slot[idx] == SPARK_KV_CACHE_NO_BLOCK &&
			worker->slot_reclaim_pending[idx] == 1u)
			return idx;
	}
	return worker->backing_slot_capacity;
}

static uint32_t kvps_other_reader_busy(
	const SparkKvPageStoreWorker *worker, const SparkKvPageStoreJob *job)
{
	uint32_t cap = worker->store->transfer_capacity;
	uint32_t idx;
	for (idx = 0u; idx < cap; idx++) {
		const SparkKvPageStoreJob *other = &worker->jobs[idx];
		uint32_t live = other->state == SPARK_KV_PAGE_STORE_JOB_QUEUED ||
			other->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE;
		if (other == job || live == 0u ||
			other->direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE)
			continue;
		if (other->logical_page_index == job->logical_page_index &&
			other->backing_slot_index == job->backing_slot_index)
			return 1u;
	}
	return 0u;
}

static void kvps_record_superseded(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job)
{
	SparkKvPageStore *store = worker->store;
	if (job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) {
		if (job->reserves_backing_page != 0u)
			(void)kvps_release_slot(worker, job->logical_page_index, job->backing_slot_index);
		job->terminal_status = SPARK_STATUS_NOT_FOUND;
		return;
	}
	if (kvps_other_reader_busy(worker, job) == 0u &&
		job->logical_page_index < store->logical_page_capacity &&
		worker->backing_slots_by_logical_page[job->logical_page_index] ==
			job->backing_slot_index) {
		(void)kvps_release_slot(worker, job->logical_page_index, job->backing_slot_index);
	}
	job->terminal_status = SPARK_STATUS_NOT_FOUND;
}

static void kvps_record_storage_failure(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job, SparkStatus status)
{
	SparkKvPageStore *store = worker->store;
	const char *reason = status == SPARK_STATUS_HASH_MISMATCH
		? "failed its digest" : "could not be read";
	if (status == SPARK_STATUS_HASH_MISMATCH)
		store->read_digest_mismatch_count++;
	else
		store->read_error_count++;
	fprintf(stderr,
		"kv page store: logical page %u slot %u %s; "
		"the page is dropped and its prefix recomputed\n",
		job->logical_page_index, job->backing_slot_index, reason);
	if (job->logical_page_index < store->logical_page_capacity &&
		worker->backing_slots_by_logical_page[job->logical_page_index] ==
			job->backing_slot_index) {
		(void)kvps_release_slot(worker, job->logical_page_index, job->backing_slot_index);
	}
	job->terminal_status = SPARK_STATUS_NOT_FOUND;
}

static void kvps_record_job(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job, SparkStatus status)
{
	SparkKvPageStore *store = worker->store;
	job->terminal_status = status;
	if (job->superseded != 0u) {
		kvps_record_superseded(worker, job);
	} else if (job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) {
		if (status == SPARK_STATUS_OK) {
			uint8_t *dst = worker->slot_digests +
				(uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES;
			memcpy(dst, job->digest, sizeof(job->digest));
			store->generations[job->logical_page_index] = job->generation;
			store->valid_pages[job->logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_VALID;
			store->write_count++;
			store->write_bytes += store->page_bytes;
		} else if (job->reserves_backing_page != 0u) {
			(void)kvps_release_slot(worker, job->logical_page_index, job->backing_slot_index);
			store->valid_pages[job->logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED;
			store->generations[job->logical_page_index] = job->generation;
		}
	} else if (status == SPARK_STATUS_OK) {
		store->read_count++;
		store->read_bytes += store->page_bytes;
	} else if (job->storage_failed != 0u) {
		kvps_record_storage_failure(worker, job, status);
	}
	job->state = SPARK_KV_PAGE_STORE_JOB_COMPLETE;
}

static void kvps_punch_reclaim_slot(SparkKvPageStoreWorker *worker, uint32_t slot)
{
	worker->slot_reclaim_pending[slot] = 2u;
	(void)pthread_mutex_unlock(&worker->mutex);
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
	(void)fallocate(worker->store->file_descriptor,
		FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
		(off_t)((uint64_t)slot * worker->store->page_bytes),
		(off_t)worker->store->page_bytes);
#endif
	(void)pthread_mutex_lock(&worker->mutex);
	worker->slot_reclaim_pending[slot] = 0u;
	(void)pthread_cond_broadcast(&worker->condition);
	(void)pthread_mutex_unlock(&worker->mutex);
}

static void *kvps_worker_main(void *context)
{
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)context;
	for (;;) {
		uint32_t cap;
		uint32_t job_idx;
		uint32_t reclaim;
		SparkKvPageStoreJob *job;
		SparkStatus status;
		(void)pthread_mutex_lock(&worker->mutex);
		cap = worker->store->transfer_capacity;
		job_idx = kvps_find_queued_job(worker);
		reclaim = job_idx == cap
			? kvps_find_reclaim_slot(worker) : worker->backing_slot_capacity;
		while (worker->stop == 0u && job_idx == cap &&
			reclaim == worker->backing_slot_capacity) {
			(void)pthread_cond_wait(&worker->condition, &worker->mutex);
			job_idx = kvps_find_queued_job(worker);
			reclaim = job_idx == cap
				? kvps_find_reclaim_slot(worker) : worker->backing_slot_capacity;
		}
		if (worker->stop != 0u) {
			(void)pthread_mutex_unlock(&worker->mutex);
			break;
		}
		if (job_idx == cap) {
			kvps_punch_reclaim_slot(worker, reclaim);
			continue;
		}
		job = &worker->jobs[job_idx];
		job->state = SPARK_KV_PAGE_STORE_JOB_ACTIVE;
		worker->next_job_index = (job_idx + 1u) % cap;
		(void)pthread_mutex_unlock(&worker->mutex);
		status = kvps_exec_job(worker->store, job);
		(void)pthread_mutex_lock(&worker->mutex);
		kvps_record_job(worker, job, status);
		(void)pthread_cond_broadcast(&worker->condition);
		(void)pthread_mutex_unlock(&worker->mutex);
	}
	return 0;
}

static void kvps_stop_pool(SparkKvPageStoreWorker *worker)
{
	uint32_t idx;
	if (worker->pool_sync_initialized == 0u)
		return;
	if (worker->pool_helper_count != 0u) {
		(void)pthread_mutex_lock(&worker->pool_mutex);
		worker->pool_stop = 1u;
		(void)pthread_cond_broadcast(&worker->pool_work);
		(void)pthread_mutex_unlock(&worker->pool_mutex);
		for (idx = 0u; idx < worker->pool_helper_count; idx++)
			(void)pthread_join(worker->helpers[idx], 0);
	}
	(void)pthread_cond_destroy(&worker->pool_done);
	(void)pthread_cond_destroy(&worker->pool_work);
	(void)pthread_mutex_destroy(&worker->pool_mutex);
}

static void kvps_destroy_slab(SparkKvPageStore *store)
{
	SparkKvPageStoreWorker *worker = store != 0
		? (SparkKvPageStoreWorker *)store->worker_state : 0;
	if (worker == 0)
		return;
	if (worker->thread_started != 0u) {
		(void)pthread_mutex_lock(&worker->mutex);
		worker->stop = 1u;
		(void)pthread_cond_broadcast(&worker->condition);
		(void)pthread_mutex_unlock(&worker->mutex);
		(void)pthread_join(worker->thread, 0);
	}
	kvps_stop_pool(worker);
	if (worker->mapped_base != 0)
		(void)munmap(worker->mapped_base, (size_t)worker->mapped_bytes);
	if (worker->condition_initialized != 0u)
		(void)pthread_cond_destroy(&worker->condition);
	if (worker->mutex_initialized != 0u)
		(void)pthread_mutex_destroy(&worker->mutex);
	store->worker_state = 0;
	if (worker->owns_slab != 0u) {
		store->generations = 0;
		store->valid_pages = 0;
		free(worker);
	}
}

static SparkStatus kvps_init_slab(SparkKvPageStore *store)
{
	KvpsSlabLayout layout;
	uint8_t *raw;
	SparkKvPageStoreWorker *worker;
	size_t lcap_bytes;
	size_t scap_bytes;
	if (kvps_plan_slab(store, &layout) == 0u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	raw = (uint8_t *)calloc(1u, layout.total_bytes);
	if (raw == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker = (SparkKvPageStoreWorker *)raw;
	worker->owns_slab = 1u;
	worker->store = store;
	worker->backing_slot_capacity = layout.slot_cap;
	store->worker_state = worker;
	store->generations = (uint64_t *)(raw + layout.off_gen);
	store->valid_pages = raw + layout.off_valid;
	worker->jobs = (SparkKvPageStoreJob *)(raw + layout.off_jobs);
	worker->backing_slots_by_logical_page = (uint32_t *)(raw + layout.off_bslots);
	worker->logical_pages_by_backing_slot = (uint32_t *)(raw + layout.off_lpages);
	worker->slot_digests = raw + layout.off_digests;
	worker->slot_reclaim_pending = raw + layout.off_reclaim;
	lcap_bytes = (size_t)store->logical_page_capacity * sizeof(uint32_t);
	scap_bytes = (size_t)worker->backing_slot_capacity * sizeof(uint32_t);
	memset(worker->backing_slots_by_logical_page, 0xff, lcap_bytes);
	memset(worker->logical_pages_by_backing_slot, 0xff, scap_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus kvps_start_worker(SparkKvPageStore *store)
{
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_init(&worker->mutex, 0) != 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->mutex_initialized = 1u;
	if ((store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u) {
		uint64_t mapped_bytes = (uint64_t)worker->backing_slot_capacity * store->page_bytes;
		worker->mapped_base = KvPageMapWarm(
			store->file_descriptor, mapped_bytes, store->page_bytes);
		if (worker->mapped_base != 0) {
			worker->mapped_bytes = mapped_bytes;
			if (store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES)
				kvps_pool_ensure(worker);
		}
	}
	if (pthread_cond_init(&worker->condition, 0) != 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->condition_initialized = 1u;
	if (pthread_create(&worker->thread, 0, kvps_worker_main, worker) != 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->thread_started = 1u;
	return SPARK_STATUS_OK;
}

static SparkKvPageStoreJob *kvps_find_job(
	SparkKvPageStoreWorker *worker, uint32_t direction,
	uint32_t logical_page_index, uint64_t generation)
{
	uint32_t cap = worker->store->transfer_capacity;
	uint32_t idx;
	for (idx = 0u; idx < cap; idx++) {
		SparkKvPageStoreJob *job = &worker->jobs[idx];
		if (job->state != SPARK_KV_PAGE_STORE_JOB_FREE && job->direction == direction &&
			job->logical_page_index == logical_page_index && job->generation == generation)
			return job;
	}
	return 0;
}

static SparkKvPageStoreJob *kvps_find_free_job(SparkKvPageStoreWorker *worker)
{
	uint32_t cap = worker->store->transfer_capacity;
	uint32_t idx;
	for (idx = 0u; idx < cap; idx++) {
		if (worker->jobs[idx].state == SPARK_KV_PAGE_STORE_JOB_FREE)
			return &worker->jobs[idx];
	}
	return 0;
}

static inline void kvps_queue_job(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job)
{
	job->state = SPARK_KV_PAGE_STORE_JOB_QUEUED;
	job->terminal_status = SPARK_STATUS_BUSY;
	(void)pthread_cond_broadcast(&worker->condition);
}

static SparkStatus kvps_can_invalidate(
	SparkKvPageStoreWorker *worker, uint32_t page, uint64_t generation)
{
	SparkKvPageStore *store = worker->store;
	uint32_t idx;
	uint32_t slot;
	for (idx = 0u; idx < store->transfer_capacity; idx++) {
		const SparkKvPageStoreJob *job = &worker->jobs[idx];
		uint32_t retired_write = job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE &&
			job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST;
		if (job->state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			job->logical_page_index == page && retired_write == 0u)
			SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_INVALID ||
		store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED) {
		return worker->backing_slots_by_logical_page[page] == SPARK_KV_CACHE_NO_BLOCK
			? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if (store->valid_pages[page] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[page] != generation)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	slot = worker->backing_slots_by_logical_page[page];
	if (slot >= worker->backing_slot_capacity ||
		worker->logical_pages_by_backing_slot[slot] != page ||
		store->backing_page_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus kvps_invalidate_locked(SparkKvPageStoreWorker *worker, uint32_t page)
{
	uint32_t idx;
	for (idx = 0u; idx < worker->store->transfer_capacity; idx++) {
		SparkKvPageStoreJob *job = &worker->jobs[idx];
		if (job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE &&
			job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST &&
			job->logical_page_index == page)
			memset(job, 0, sizeof(*job));
	}
	kvps_forget_write_fail(worker->store, page);
	if (worker->store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_INVALID)
		return SPARK_STATUS_OK;
	return kvps_release_slot(
		worker, page, worker->backing_slots_by_logical_page[page]);
}

#endif
