#ifndef KV_PAGE_STORE_WORKER_H
#define KV_PAGE_STORE_WORKER_H
static uint32_t page_store_can_direct_mem(const SparkKvPageStore *store,
	const SparkKvPageStoreWorker *worker, const SparkKvPageStoreJob *job, uint32_t allow_read_buf) {
	if (!(store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) || !worker || !worker->mapped_base) return 0u;
	if (allow_read_buf && job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER) return 1u;
	return !store->copy_function && !job->value_bytes && job->key_bytes == store->page_bytes;
}

static void page_store_copy_and_digest(SparkKvPageStore *store, SparkKvPageStoreWorker *worker,
	uint8_t *dst, const uint8_t *src, uint8_t *digest) {
	if (store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES) {
		store_parallel_copy_digest(worker, dst, src, store->page_bytes, digest);
	} else {
		memcpy(dst, src, (size_t)store->page_bytes);
		SparkKvPageStoreDigest(store, dst, digest);
	}
}

static SparkStatus page_store_execute_write(SparkKvPageStore *store, SparkKvPageStoreJob *job) {
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	uint8_t *staging;
	uint64_t offset = (uint64_t)job->backing_slot_index * store->page_bytes;
	SparkStatus status;
	if (page_store_can_direct_mem(store, worker, job, 0u)) {
		if (!job->key_device_address) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		page_store_copy_and_digest(store, worker, worker->mapped_base + offset,
			(const uint8_t *)job->key_device_address, job->digest);
		return SPARK_STATUS_OK;
	}
	staging = (uint8_t *)store->staging_address;
	status = SparkKvPageStoreCopy(store, job->direction, job->key_device_address, staging, job->key_bytes);
	if (!status) status = SparkKvPageStoreCopy(store, job->direction,
		job->value_device_address, staging + job->key_bytes, job->value_bytes);
	if (!status) SparkKvPageStoreDigest(store, staging, job->digest);
	if (!status) status = page_store_write_exact(store, offset, staging, store->page_bytes);
	SPARK_RETURN(status);
}

static SparkStatus page_store_execute_read(SparkKvPageStore *store, SparkKvPageStoreJob *job) {
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	uint8_t *staging, digest[SPARK_SHA256_DIGEST_BYTES];
	uint64_t offset = (uint64_t)job->backing_slot_index * store->page_bytes;
	SparkStatus status;
	if (page_store_can_direct_mem(store, worker, job, 1u)) {
		if (!job->key_device_address) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		page_store_copy_and_digest(store, worker, (uint8_t *)job->key_device_address,
			worker->mapped_base + offset, digest);
		if (memcmp(digest, job->digest, sizeof(digest))) {
			job->storage_failed = 1u;
			SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
		}
		return SPARK_STATUS_OK;
	}
	staging = (uint8_t *)store->staging_address;
	status = page_store_read_exact(store, offset, staging, store->page_bytes);
	if (status) {
		job->storage_failed = 1u;
		SPARK_RETURN(status);
	}
	SparkKvPageStoreDigest(store, staging, digest);
	if (memcmp(digest, job->digest, sizeof(digest))) {
		job->storage_failed = 1u;
		SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	}
	if (job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER) {
		memcpy((void *)job->key_device_address, staging, store->page_bytes);
		return SPARK_STATUS_OK;
	}
	status = SparkKvPageStoreCopy(store, job->direction, job->key_device_address, staging, job->key_bytes);
	if (!status) status = SparkKvPageStoreCopy(store, job->direction,
		job->value_device_address, staging + job->key_bytes, job->value_bytes);
	SPARK_RETURN(status);
}
static SparkStatus page_store_execute_job(SparkKvPageStore *store, SparkKvPageStoreJob *job) {
	if ( job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST ) return page_store_execute_write(store,job);
	if ( job->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE ) return page_store_execute_read(store,job);
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}
static uint32_t store_find_queued_job(SparkKvPageStoreWorker *worker) {
	uint32_t index,job_index;
	for (index=0u; index<worker->store->transfer_capacity; index++) {
		job_index = (worker->next_job_index + index) %
			worker->store->transfer_capacity;
		if ( worker->jobs[job_index].state == SPARK_KV_PAGE_STORE_JOB_QUEUED ) return job_index;
	}
	return worker->store->transfer_capacity;
}
static SparkStatus release_backing_slot_locked(SparkKvPageStoreWorker *worker,
	uint32_t logical_page_index, uint32_t backing_slot_index) {
	SparkKvPageStore *store;
	store = worker->store;
	if (logical_page_index >= store->logical_page_capacity || backing_slot_index >= worker->backing_slot_capacity)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (worker->backing_slots_by_logical_page[logical_page_index] != backing_slot_index ||
		worker->logical_pages_by_backing_slot[backing_slot_index] != logical_page_index || !store->backing_page_count)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	worker->backing_slots_by_logical_page[logical_page_index] = SPARK_KV_CACHE_NO_BLOCK;
	worker->logical_pages_by_backing_slot[backing_slot_index] = SPARK_KV_CACHE_NO_BLOCK;
	store->valid_pages[logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_INVALID;
	store->generations[logical_page_index] = 0u;
	store->backing_page_count--;
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u &&
		store->page_bytes >= SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT ) {
		worker->slot_reclaim_pending[backing_slot_index] = 1u;
		(void)pthread_cond_broadcast(&worker->condition);
	}
#endif
	return SPARK_STATUS_OK;
}
static void forget_write_failure_locked(SparkKvPageStore *store, uint32_t logical_page_index) {
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED ) return;
	store->valid_pages[logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_INVALID;
	store->generations[logical_page_index] = 0u;
}
static uint32_t free_backing_slot_locked(SparkKvPageStoreWorker *worker, uint32_t *reclaiming_out) {
	uint32_t index,pending = SPARK_KV_CACHE_NO_BLOCK;
	*reclaiming_out = 0u;
	for (index=0u; index<worker->backing_slot_capacity; index++) {
		if ( worker->logical_pages_by_backing_slot[index] != SPARK_KV_CACHE_NO_BLOCK ) continue;
		if ( worker->slot_reclaim_pending[index] == 0u ) return index;
		if ( worker->slot_reclaim_pending[index] == 1u && pending == SPARK_KV_CACHE_NO_BLOCK ) pending = index;
		else if ( worker->slot_reclaim_pending[index] == 2u )
			*reclaiming_out = 1u;
	}
	if ( pending != SPARK_KV_CACHE_NO_BLOCK ) {
		worker->slot_reclaim_pending[pending] = 0u;
		return pending;
	}
	return SPARK_KV_CACHE_NO_BLOCK;
}
static uint32_t store_find_reclaim_slot(const SparkKvPageStoreWorker *worker) {
	uint32_t index;
	for (index=0u; index<worker->backing_slot_capacity; index++)
		if ( worker->logical_pages_by_backing_slot[index] == SPARK_KV_CACHE_NO_BLOCK &&
			worker->slot_reclaim_pending[index] == 1u )
			return index;
	return worker->backing_slot_capacity;
}
static void page_store_record_superseded_read(SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job) {
	SparkKvPageStore *store = worker->store;
	uint32_t i, still_reading = 0u;
	for (i = 0u; i < store->transfer_capacity; i++) {
		const SparkKvPageStoreJob *o = &worker->jobs[i];
		if (o == job || o->direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE) continue;
		if (o->state != SPARK_KV_PAGE_STORE_JOB_QUEUED && o->state != SPARK_KV_PAGE_STORE_JOB_ACTIVE) continue;
		if (o->logical_page_index == job->logical_page_index &&
			o->backing_slot_index == job->backing_slot_index) still_reading = 1u;
	}
	if (!still_reading && job->logical_page_index < store->logical_page_capacity &&
		worker->backing_slots_by_logical_page[job->logical_page_index] == job->backing_slot_index)
		(void)release_backing_slot_locked(worker, job->logical_page_index, job->backing_slot_index);
	job->terminal_status = SPARK_STATUS_NOT_FOUND;
}
static void page_store_record_read_failure(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job, SparkStatus status) {
	SparkKvPageStore *store = worker->store;
	if (status == SPARK_STATUS_HASH_MISMATCH) store->read_digest_mismatch_count++;
	else store->read_error_count++;
	fprintf(stderr, "kv page store: logical page %u slot %u %s; the page is dropped and its prefix recomputed\n",
		job->logical_page_index, job->backing_slot_index,
		status == SPARK_STATUS_HASH_MISMATCH ? "failed its digest" : "could not be read");
	if (job->logical_page_index < store->logical_page_capacity &&
		worker->backing_slots_by_logical_page[job->logical_page_index] == job->backing_slot_index)
		(void)release_backing_slot_locked(worker, job->logical_page_index, job->backing_slot_index);
	job->terminal_status = SPARK_STATUS_NOT_FOUND;
}
static void page_store_record_job(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job, SparkStatus status) {
	SparkKvPageStore *store = worker->store;
	job->terminal_status = status;
	if (job->superseded && job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) {
		if (job->reserves_backing_page)
			(void)release_backing_slot_locked(worker, job->logical_page_index, job->backing_slot_index);
		job->terminal_status = SPARK_STATUS_NOT_FOUND;
	} else if (job->superseded && job->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE) {
		page_store_record_superseded_read(worker, job);
	} else if (!status && job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) {
		memcpy(worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,
			job->digest, SPARK_SHA256_DIGEST_BYTES);
		store->generations[job->logical_page_index] = job->generation;
		store->valid_pages[job->logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_VALID;
		store->write_count++;
		store->write_bytes += store->page_bytes;
	} else if (job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST && job->reserves_backing_page) {
		(void)release_backing_slot_locked(worker, job->logical_page_index, job->backing_slot_index);
		store->valid_pages[job->logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED;
		store->generations[job->logical_page_index] = job->generation;
	} else if (!status) {
		store->read_count++;
		store->read_bytes += store->page_bytes;
	} else if (job->storage_failed) {
		page_store_record_read_failure(worker, job, status);
	}
	job->state = SPARK_KV_PAGE_STORE_JOB_COMPLETE;
}
static void *page_store_worker_main(void *context) {
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t job_index,reclaim_slot;
	worker = (SparkKvPageStoreWorker *)context;
	for (;;) {
		(void)pthread_mutex_lock(&worker->mutex);
		job_index = store_find_queued_job(worker);
		reclaim_slot = job_index == worker->store->transfer_capacity ?
			store_find_reclaim_slot(worker) : worker->backing_slot_capacity;
		while ( !worker->stop && job_index == worker->store->transfer_capacity &&
			reclaim_slot == worker->backing_slot_capacity ) {
			(void)pthread_cond_wait(&worker->condition,&worker->mutex);
			job_index = store_find_queued_job(worker);
			reclaim_slot = job_index == worker->store->transfer_capacity ?
				store_find_reclaim_slot(worker) : worker->backing_slot_capacity;
		}
		if ( worker->stop ) {
			(void)pthread_mutex_unlock(&worker->mutex);
			break;
		}
		if ( job_index == worker->store->transfer_capacity ) {
			worker->slot_reclaim_pending[reclaim_slot] = 2u;
			(void)pthread_mutex_unlock(&worker->mutex);
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
			(void)fallocate(worker->store->file_descriptor,FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
				(off_t)((uint64_t)reclaim_slot * worker->store->page_bytes),(off_t)worker->store->page_bytes);
#endif
			(void)pthread_mutex_lock(&worker->mutex);
			worker->slot_reclaim_pending[reclaim_slot] = 0u;
			(void)pthread_cond_broadcast(&worker->condition);
			(void)pthread_mutex_unlock(&worker->mutex);
			continue;
		}
		job = &worker->jobs[job_index];
		job->state = SPARK_KV_PAGE_STORE_JOB_ACTIVE;
		worker->next_job_index = (job_index + 1u) % worker->store->transfer_capacity;
		(void)pthread_mutex_unlock(&worker->mutex);
		status = page_store_execute_job(worker->store,job);
		(void)pthread_mutex_lock(&worker->mutex);
		page_store_record_job(worker,job,status);
		(void)pthread_cond_broadcast(&worker->condition);
		(void)pthread_mutex_unlock(&worker->mutex);
	}
	return 0;
}
static void page_store_worker_destroy(SparkKvPageStore *store) {
	SparkKvPageStoreWorker *worker;
	uint32_t index;
	worker = store ? (SparkKvPageStoreWorker *)store->worker_state : 0;
	if ( !worker ) return;
	if ( worker->thread_started ) {
		(void)pthread_mutex_lock(&worker->mutex);
		worker->stop = 1u;
		(void)pthread_cond_broadcast(&worker->condition);
		(void)pthread_mutex_unlock(&worker->mutex);
		(void)pthread_join(worker->thread,0);
	}
	if ( worker->pool_sync_initialized ) {
		if ( worker->pool_helper_count ) {
			(void)pthread_mutex_lock(&worker->pool_mutex);
			worker->pool_stop = 1u;
			(void)pthread_cond_broadcast(&worker->pool_work);
			(void)pthread_mutex_unlock(&worker->pool_mutex);
			for (index=0u; index<worker->pool_helper_count; index++)
				(void)pthread_join(worker->helpers[index],0);
		}
		(void)pthread_cond_destroy(&worker->pool_done);
		(void)pthread_cond_destroy(&worker->pool_work);
		(void)pthread_mutex_destroy(&worker->pool_mutex);
	}
	if ( worker->mapped_base ) (void)munmap(worker->mapped_base,(size_t)worker->mapped_bytes);
	if ( worker->condition_initialized ) (void)pthread_cond_destroy(&worker->condition);
	if ( worker->mutex_initialized ) (void)pthread_mutex_destroy(&worker->mutex);
	free(worker->jobs);
	free(worker->slot_digests);
	free(worker->slot_reclaim_pending);
	free(worker->logical_pages_by_backing_slot);
	free(worker->backing_slots_by_logical_page);
	free(worker);
	store->worker_state = 0;
}
static SparkKvPageStoreJob *page_store_find_job(SparkKvPageStoreWorker *worker,
	uint32_t direction, uint32_t logical_page_index, uint64_t generation) {
	uint32_t index;
	for (index = 0u; index < worker->store->transfer_capacity; index++) {
		SparkKvPageStoreJob *job = &worker->jobs[index];
		if (job->state == SPARK_KV_PAGE_STORE_JOB_FREE || job->direction != direction) continue;
		if (job->logical_page_index == logical_page_index && job->generation == generation) return job;
	}
	return 0;
}
static SparkKvPageStoreJob *store_find_free_job(SparkKvPageStoreWorker *worker) {
	uint32_t index;
	for (index = 0u; index < worker->store->transfer_capacity; index++) {
		if (worker->jobs[index].state == SPARK_KV_PAGE_STORE_JOB_FREE) return &worker->jobs[index];
	}
	return 0;
}
static SparkStatus kv_check_write_state(
	SparkKvPageStore *store, SparkKvPageStoreWorker *worker, uint32_t page, uint64_t gen, uint32_t *handled) {
	SparkKvPageStoreJob *job = page_store_find_job(worker, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST, page, gen);
	*handled = 1u;
	if (job && job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE) SPARK_FAIL(SPARK_STATUS_BUSY);
	if (job) {
		SparkStatus st = job->terminal_status;
		uint32_t superseded = job->superseded;
		memset(job, 0, sizeof(*job));
		if (!superseded) {
			forget_write_failure_locked(store, page);
			SPARK_RETURN(st);
		}
	}
	if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED) {
		uint64_t prev_gen = store->generations[page];
		forget_write_failure_locked(store, page);
		if (prev_gen == gen) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_VALID) {
		return store->generations[page] == gen && worker->backing_slots_by_logical_page[page] != SPARK_KV_CACHE_NO_BLOCK
			? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_RESERVED) SPARK_FAIL(SPARK_STATUS_BUSY);
	*handled = 0u;
	return SPARK_STATUS_OK;
}
static SparkStatus kv_reserve_write_slot(
	SparkKvPageStore *store, SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job) {
	uint32_t page = job->logical_page_index, reclaiming = 0u;
	if (store->valid_pages[page] != SPARK_KV_PAGE_STORE_PAGE_INVALID) return SPARK_STATUS_OK;
	job->backing_slot_index = free_backing_slot_locked(worker, &reclaiming);
	if (job->backing_slot_index == SPARK_KV_CACHE_NO_BLOCK) {
		memset(job, 0, sizeof(*job));
		return reclaiming ? SPARK_STATUS_BUSY : SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	job->reserves_backing_page = 1u;
	worker->backing_slots_by_logical_page[page] = job->backing_slot_index;
	worker->logical_pages_by_backing_slot[job->backing_slot_index] = page;
	store->valid_pages[page] = SPARK_KV_PAGE_STORE_PAGE_RESERVED;
	store->backing_page_count++;
	return SPARK_STATUS_OK;
}
static SparkStatus page_store_pop_completed(
	SparkKvPageStore *store, SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *out, uint32_t *found) {
	uint32_t index;
	*found = 0u;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (index = 0u; index < store->transfer_capacity; index++) {
		SparkKvPageStoreJob *j = &worker->jobs[index];
		if (j->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE && j->read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER) {
			*out = *j;
			memset(j, 0, sizeof(*j));
			*found = 1u;
			break;
		}
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	return SPARK_STATUS_OK;
}
static void kv_cancel_read_jobs(SparkKvPageStore *store,
	SparkKvPageStoreWorker *worker, uint32_t page, uint64_t gen, uint32_t *active) {
	uint32_t i, cancelled = 0u;
	for (i = 0u; i < store->transfer_capacity; i++) {
		SparkKvPageStoreJob *r = &worker->jobs[i];
		if (r->direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE ||
			r->logical_page_index != page || r->generation != gen) continue;
		if (r->state == SPARK_KV_PAGE_STORE_JOB_QUEUED ||
			(r->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE && r->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER)) {
			if (r->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER) memset(r, 0, sizeof(*r));
			else {
				r->terminal_status = SPARK_STATUS_NOT_FOUND;
				r->state = SPARK_KV_PAGE_STORE_JOB_COMPLETE;
			}
			cancelled = 1u;
		} else if (r->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE) {
			r->superseded = 1u;
			*active = 1u;
		}
	}
	if (cancelled) (void)pthread_cond_broadcast(&worker->condition);
}
#endif
