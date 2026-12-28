#include "kv_page_store_worker.h"

SparkStatus SparkKvPageStoreInitialize(
	SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration)
{
	SparkStatus status;
	if (store == 0 || kvps_config_valid(configuration) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(store, 0, sizeof(*store));
	store->file_descriptor = -1;
	store->abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	store->descriptor_bytes = SPARK_KV_PAGE_STORE_BYTES;
	store->flags = configuration->flags;
	store->logical_page_capacity = configuration->logical_page_capacity;
	store->transfer_capacity = configuration->transfer_capacity;
	store->page_bytes = configuration->page_bytes;
	store->maximum_backing_bytes = configuration->maximum_backing_bytes;
	store->staging_address = configuration->staging_address;
	store->staging_bytes = configuration->staging_bytes;
	store->copy_function = configuration->copy_function;
	store->copy_context = configuration->copy_context;
	status = kvps_init_slab(store);
	if (status == SPARK_STATUS_OK)
		status = kvps_open_backing(store, configuration);
	if (status == SPARK_STATUS_OK)
		status = kvps_start_worker(store);
	if (status != SPARK_STATUS_OK)
		SparkKvPageStoreDestroy(store);
	SPARK_RETURN(status);
}

void SparkKvPageStoreDestroy(SparkKvPageStore *store)
{
	if (store == 0)
		return;
	kvps_destroy_slab(store);
	if (store->file_descriptor >= 0)
		(void)close(store->file_descriptor);
	memset(store, 0, sizeof(*store));
	store->file_descriptor = -1;
}

static uint32_t kvps_worker_busy(
	const SparkKvPageStore *store, const SparkKvPageStoreWorker *worker)
{
	uint32_t idx;
	for (idx = 0u; idx < store->transfer_capacity; idx++) {
		uint32_t st = worker->jobs[idx].state;
		if (st == SPARK_KV_PAGE_STORE_JOB_QUEUED || st == SPARK_KV_PAGE_STORE_JOB_ACTIVE)
			return 1u;
	}
	for (idx = 0u; idx < worker->backing_slot_capacity; idx++) {
		if (worker->slot_reclaim_pending[idx] == 2u)
			return 1u;
	}
	return 0u;
}

SparkStatus SparkKvStoreWait(SparkKvPageStore *store)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_OK;
	if (kvps_store_valid(store) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	while (kvps_worker_busy(store, worker) != 0u) {
		if (pthread_cond_wait(&worker->condition, &worker->mutex) != 0) {
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

static SparkStatus kvps_check_stored_write_state(
	SparkKvPageStore *store, const SparkKvPageStoreWorker *worker,
	const KvpsWriteReq *req, uint32_t *handled_out)
{
	uint32_t page = req->logical_page_index;
	uint8_t state = store->valid_pages[page];
	if (state == SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED) {
		uint32_t same_gen = store->generations[page] == req->generation ? 1u : 0u;
		kvps_forget_write_fail(store, page);
		if (same_gen != 0u) {
			*handled_out = 1u;
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if (state == SPARK_KV_PAGE_STORE_PAGE_VALID) {
		*handled_out = 1u;
		if (store->generations[page] == req->generation &&
			worker->backing_slots_by_logical_page[page] != SPARK_KV_CACHE_NO_BLOCK)
			return SPARK_STATUS_OK;
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (state == SPARK_KV_PAGE_STORE_PAGE_RESERVED) {
		*handled_out = 1u;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvps_poll_existing_write(
	SparkKvPageStore *store, SparkKvPageStoreWorker *worker,
	const KvpsWriteReq *req, uint32_t *handled_out)
{
	uint32_t page = req->logical_page_index;
	SparkKvPageStoreJob *job = kvps_find_job(
		worker, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST, page, req->generation);
	*handled_out = 0u;
	if (job != 0 && job->superseded != 0u && job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE) {
		memset(job, 0, sizeof(*job));
		job = 0;
	}
	if (job != 0) {
		SparkStatus st = job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE
			? job->terminal_status : SPARK_STATUS_BUSY;
		if (job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE) {
			memset(job, 0, sizeof(*job));
			kvps_forget_write_fail(store, page);
		}
		*handled_out = 1u;
		SPARK_RETURN(st);
	}
	return kvps_check_stored_write_state(store, worker, req, &handled_out[0]);
}

static SparkStatus kvps_enqueue_write(
	SparkKvPageStore *store, SparkKvPageStoreWorker *worker, const KvpsWriteReq *req)
{
	uint32_t page = req->logical_page_index;
	SparkKvPageStoreJob *job = kvps_find_free_job(worker);
	if (job == 0)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	job->direction = SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST;
	job->logical_page_index = page;
	job->physical_page_index = req->physical_page_index;
	job->generation = req->generation;
	job->key_device_address = req->key_device_address;
	job->value_device_address = req->value_device_address;
	job->key_bytes = req->key_bytes;
	job->value_bytes = req->value_bytes;
	if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_INVALID) {
		uint32_t reclaiming = 0u;
		job->backing_slot_index = kvps_find_free_slot(worker, &reclaiming);
		if (job->backing_slot_index == SPARK_KV_CACHE_NO_BLOCK) {
			memset(job, 0, sizeof(*job));
			return reclaiming != 0u ? SPARK_STATUS_BUSY : SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		job->reserves_backing_page = 1u;
		worker->backing_slots_by_logical_page[page] = job->backing_slot_index;
		worker->logical_pages_by_backing_slot[job->backing_slot_index] = page;
		store->valid_pages[page] = SPARK_KV_PAGE_STORE_PAGE_RESERVED;
		store->backing_page_count++;
	}
	if (store->write_meter != 0 && (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) == 0u)
		SparkKvWriteMeterRecord(store->write_meter, store->page_bytes, SparkMonotonicNs());
	kvps_queue_job(worker, job);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

static SparkStatus kvps_submit_writeback(SparkKvPageStore *store, const KvpsWriteReq *req)
{
	SparkKvPageStoreWorker *worker;
	uint32_t handled = 0u;
	SparkStatus status;
	if (kvps_store_valid(store) == 0u ||
		req->logical_page_index >= store->logical_page_capacity || req->generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (req->key_bytes > store->page_bytes ||
		req->value_bytes != store->page_bytes - req->key_bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = kvps_poll_existing_write(store, worker, req, &handled);
	if (handled == 0u)
		status = kvps_enqueue_write(store, worker, req);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStoreWriteback(SPARK_KV_STORE_WRITEBACK_PARAMS)
{
	KvpsWriteReq req = {
		.logical_page_index = logical_page_index,
		.physical_page_index = physical_page_index,
		.generation = generation,
		.key_device_address = key_device_address,
		.key_bytes = key_bytes,
		.value_device_address = value_device_address,
		.value_bytes = value_bytes,
	};
	return kvps_submit_writeback((SparkKvPageStore *)context, &req);
}

static SparkStatus kvps_readback_locked(
	SparkKvPageStoreWorker *worker, uint32_t page, uint64_t generation, uintptr_t dst)
{
	SparkKvPageStore *store = worker->store;
	SparkKvPageStoreJob *job = kvps_find_job(
		worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE, page, generation);
	if (job != 0) {
		SparkStatus st;
		if (job->read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER ||
			job->key_device_address != dst ||
			job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE)
			SPARK_FAIL(SPARK_STATUS_BUSY);
		st = job->terminal_status;
		memset(job, 0, sizeof(*job));
		SPARK_RETURN(st);
	}
	if (store->valid_pages[page] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[page] != generation ||
		worker->backing_slots_by_logical_page[page] == SPARK_KV_CACHE_NO_BLOCK)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	job = kvps_find_free_job(worker);
	if (job == 0)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	job->direction = SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE;
	job->read_kind = SPARK_KV_PAGE_STORE_READ_BUFFER;
	job->logical_page_index = page;
	job->generation = generation;
	job->key_device_address = dst;
	job->key_bytes = store->page_bytes;
	job->backing_slot_index = worker->backing_slots_by_logical_page[page];
	memcpy(job->digest,
		worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,
		sizeof(job->digest));
	kvps_queue_job(worker, job);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

SparkStatus SparkKvStoreDigest(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation,
	uint8_t digest[SPARK_KV_PAGE_STORE_DIGEST_BYTES])
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t slot;
	if (kvps_store_valid(store) == 0u ||
		logical_page_index >= store->logical_page_capacity ||
		generation == 0u || digest == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	slot = worker->backing_slots_by_logical_page[logical_page_index];
	if (store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != generation ||
		slot == SPARK_KV_CACHE_NO_BLOCK) {
		status = SPARK_STATUS_NOT_FOUND;
	} else if (kvps_find_job(worker, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,
		logical_page_index, generation) != 0) {
		status = SPARK_STATUS_BUSY;
	} else {
		memcpy(digest,
			worker->slot_digests + (uint64_t)slot * SPARK_SHA256_DIGEST_BYTES,
			SPARK_KV_PAGE_STORE_DIGEST_BYTES);
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	return status;
}

SparkStatus SparkKvPageStoreReadback(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation,
	uintptr_t destination, uint64_t bytes)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	if (kvps_store_valid(store) == 0u ||
		logical_page_index >= store->logical_page_capacity || generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (destination == 0u || bytes != store->page_bytes ||
		bytes > UINTPTR_MAX - destination)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = kvps_readback_locked(worker, logical_page_index, generation, destination);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

static void kvps_build_completed_plan(
	const SparkKvPageStoreJob *job, SparkKvCachePrefetchPlan *plan)
{
	memset(plan, 0, sizeof(*plan));
	plan->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	plan->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES;
	plan->lane_count = 1u;
	plan->requested_logical_block_count = 1u;
	plan->prefetch_block_count = 1u;
	plan->reserved_block_count = 1u;
	plan->lane_block_counts[0u] = 1u;
	plan->blocks[0u] = job->prefetch_block;
}

static SparkStatus kvps_finish_prefetch_plan(
	SparkKvCacheArena *arena, const SparkKvPageStoreJob *completed)
{
	SparkKvCachePrefetchPlan plan;
	SparkStatus status = completed->terminal_status;
	kvps_build_completed_plan(completed, &plan);
	if (status == SPARK_STATUS_OK)
		status = SparkKvCacheArenaMarkPrefetchPlanResident(arena, &plan);
	if (status != SPARK_STATUS_OK)
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena, &plan);
	return status;
}

static SparkStatus kvps_finish_prefetch(
	SparkKvPageStore *store, SparkKvCacheArena *arena,
	uint32_t page, uint64_t generation)
{
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkKvPageStoreJob *job;
	SparkKvPageStoreJob completed;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	job = kvps_find_job(
		worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE, page, generation);
	if (job == 0 || job->read_kind != SPARK_KV_PAGE_STORE_READ_ARENA ||
		job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE) {
		SparkStatus st = job == 0 ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_BUSY;
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_RETURN(st);
	}
	completed = *job;
	memset(job, 0, sizeof(*job));
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(kvps_finish_prefetch_plan(arena, &completed));
}

static void kvps_fill_arena_read_job(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job,
	const SparkKvCacheArena *arena, uint32_t page,
	const SparkKvCachePrefetchBlock *blk)
{
	job->direction = SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE;
	job->read_kind = SPARK_KV_PAGE_STORE_READ_ARENA;
	job->logical_page_index = page;
	job->physical_page_index = blk->resident_slot_index;
	job->generation = blk->generation;
	job->key_device_address = blk->key_device_address;
	job->value_device_address = blk->value_device_address;
	job->key_bytes = arena->key_block_stride_bytes;
	job->value_bytes = arena->value_block_stride_bytes;
	job->backing_slot_index = worker->backing_slots_by_logical_page[page];
	memcpy(job->digest,
		worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,
		sizeof(job->digest));
	job->prefetch_block = *blk;
	kvps_queue_job(worker, job);
}

static SparkStatus kvps_start_prefetch(
	SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t page)
{
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkKvPageStoreJob *job = 0;
	SparkKvCachePrefetchPlan plan;
	SparkStatus result = SPARK_STATUS_BUSY;
	SparkStatus st = SparkKvCacheArenaBuildPrefetchPlan(arena, &page, 1u, 1u, &plan);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (plan.prefetch_block_count != 1u ||
		arena->key_block_stride_bytes > store->page_bytes ||
		arena->value_block_stride_bytes > store->page_bytes - arena->key_block_stride_bytes) {
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena, &plan);
		SPARK_FAIL(plan.prefetch_block_count != 1u
			? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (pthread_mutex_lock(&worker->mutex) != 0) {
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena, &plan);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (store->valid_pages[page] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[page] != plan.blocks[0u].generation ||
		worker->backing_slots_by_logical_page[page] == SPARK_KV_CACHE_NO_BLOCK) {
		result = SPARK_STATUS_NOT_FOUND;
	} else if (kvps_find_job(worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,
		page, plan.blocks[0u].generation) == 0) {
		job = kvps_find_free_job(worker);
	}
	if (job != 0)
		kvps_fill_arena_read_job(worker, job, arena, page, &plan.blocks[0u]);
	(void)pthread_mutex_unlock(&worker->mutex);
	if (job == 0)
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena, &plan);
	SPARK_FAIL(result);
}

static uint32_t kvps_take_completed_arena_job(
	SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *out)
{
	uint32_t cap = worker->store->transfer_capacity;
	uint32_t idx;
	for (idx = 0u; idx < cap; idx++) {
		SparkKvPageStoreJob *job = &worker->jobs[idx];
		if (job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE &&
			job->read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER) {
			*out = *job;
			memset(job, 0, sizeof(*job));
			return 1u;
		}
	}
	return 0u;
}

SparkStatus SparkKvPageStoreProgress(
	SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t maximum_job_count)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus result = SPARK_STATUS_OK;
	uint32_t done = 0u;
	if (kvps_store_valid(store) == 0u || arena == 0 || maximum_job_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	while (done < maximum_job_count) {
		SparkKvPageStoreJob completed;
		uint32_t found;
		if (pthread_mutex_lock(&worker->mutex) != 0)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		found = kvps_take_completed_arena_job(worker, &completed);
		(void)pthread_mutex_unlock(&worker->mutex);
		if (found == 0u)
			break;
		done++;
		if (completed.direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE) {
			SparkStatus st = kvps_finish_prefetch_plan(arena, &completed);
			if (result == SPARK_STATUS_OK && st != SPARK_STATUS_OK)
				result = st;
		}
	}
	return result;
}

SparkStatus SparkKvStoreCheck(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	if (kvps_store_valid(store) == 0u || generation == 0u ||
		logical_page_index >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_RESERVED) {
		status = SPARK_STATUS_BUSY;
	} else if (store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == generation) {
		status = worker->backing_slots_by_logical_page[logical_page_index] !=
			SPARK_KV_CACHE_NO_BLOCK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStoreInvalidate(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	if (kvps_store_valid(store) == 0u || generation == 0u ||
		logical_page_index >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = kvps_can_invalidate(worker, logical_page_index, generation);
	if (status == SPARK_STATUS_OK)
		status = kvps_invalidate_locked(worker, logical_page_index);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

static uint32_t kvps_rekey_ready(
	const SparkKvPageStore *store, const SparkKvPageStoreWorker *worker,
	uint32_t from_page, uint64_t from_gen, uint32_t to_page)
{
	uint32_t slot = worker->backing_slots_by_logical_page[from_page];
	if (store->valid_pages[from_page] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[from_page] != from_gen)
		return 0u;
	if (slot >= worker->backing_slot_capacity ||
		worker->logical_pages_by_backing_slot[slot] != from_page)
		return 0u;
	if (store->valid_pages[to_page] != SPARK_KV_PAGE_STORE_PAGE_INVALID ||
		worker->backing_slots_by_logical_page[to_page] != SPARK_KV_CACHE_NO_BLOCK)
		return 0u;
	return 1u;
}

SparkStatus SparkKvPageStoreRekey(
	SparkKvPageStore *store, uint32_t from_page, uint64_t from_generation,
	uint32_t to_page, uint64_t to_generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	uint32_t idx;
	if (kvps_store_valid(store) == 0u || from_generation == 0u ||
		to_generation == 0u || from_page == to_page)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (from_page >= store->logical_page_capacity ||
		to_page >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (idx = 0u; idx < store->transfer_capacity; idx++) {
		const SparkKvPageStoreJob *job = &worker->jobs[idx];
		if (job->state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			(job->logical_page_index == from_page || job->logical_page_index == to_page))
			status = SPARK_STATUS_BUSY;
	}
	if (status == SPARK_STATUS_NOT_FOUND &&
		kvps_rekey_ready(store, worker, from_page, from_generation, to_page) != 0u) {
		uint32_t slot = worker->backing_slots_by_logical_page[from_page];
		worker->backing_slots_by_logical_page[to_page] = slot;
		worker->logical_pages_by_backing_slot[slot] = to_page;
		worker->backing_slots_by_logical_page[from_page] = SPARK_KV_CACHE_NO_BLOCK;
		store->valid_pages[to_page] = SPARK_KV_PAGE_STORE_PAGE_VALID;
		store->generations[to_page] = to_generation;
		store->valid_pages[from_page] = SPARK_KV_PAGE_STORE_PAGE_INVALID;
		store->generations[from_page] = 0u;
		status = SPARK_STATUS_OK;
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvStoreDropPair(
	SparkKvPageStore *first, SparkKvPageStore *second,
	uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreWorker *left;
	SparkKvPageStoreWorker *right;
	SparkStatus status;
	if (first == second || kvps_store_valid(first) == 0u ||
		kvps_store_valid(second) == 0u || generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (logical_page_index >= first->logical_page_capacity ||
		logical_page_index >= second->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((uintptr_t)first > (uintptr_t)second) {
		SparkKvPageStore *swap = first;
		first = second;
		second = swap;
	}
	left = (SparkKvPageStoreWorker *)first->worker_state;
	right = (SparkKvPageStoreWorker *)second->worker_state;
	if (pthread_mutex_lock(&left->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (pthread_mutex_lock(&right->mutex) != 0) {
		(void)pthread_mutex_unlock(&left->mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = kvps_can_invalidate(left, logical_page_index, generation);
	if (status == SPARK_STATUS_OK)
		status = kvps_can_invalidate(right, logical_page_index, generation);
	if (status == SPARK_STATUS_OK)
		status = kvps_invalidate_locked(left, logical_page_index);
	if (status == SPARK_STATUS_OK)
		status = kvps_invalidate_locked(right, logical_page_index);
	(void)pthread_mutex_unlock(&right->mutex);
	(void)pthread_mutex_unlock(&left->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStorePrefetch(
	SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t logical_page_index)
{
	SparkKvCacheBlockView view;
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t backing_valid = 0u;
	if (kvps_store_valid(store) == 0u || arena == 0 ||
		logical_page_index >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvCacheArenaResolveBlock(arena, logical_page_index, &view);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if ((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u)
		return SPARK_STATUS_OK;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u &&
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == view.generation) {
		backing_valid = worker->backing_slots_by_logical_page[logical_page_index] !=
			SPARK_KV_CACHE_NO_BLOCK ? 1u : 0u;
	}
	job = kvps_find_job(
		worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,
		logical_page_index, view.generation);
	(void)pthread_mutex_unlock(&worker->mutex);
	if (backing_valid == 0u)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (job != 0)
		return kvps_finish_prefetch(store, arena, logical_page_index, view.generation);
	return kvps_start_prefetch(store, arena, logical_page_index);
}

static void kvps_supersede_reads(
	SparkKvPageStoreWorker *worker, uint32_t page, uint64_t generation,
	uint32_t *active_io, uint32_t *cancelled_out)
{
	uint32_t cap = worker->store->transfer_capacity;
	uint32_t idx;
	for (idx = 0u; idx < cap; idx++) {
		SparkKvPageStoreJob *rjob = &worker->jobs[idx];
		uint32_t can_drop;
		if (rjob->direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE ||
			rjob->logical_page_index != page || rjob->generation != generation)
			continue;
		can_drop = rjob->state == SPARK_KV_PAGE_STORE_JOB_QUEUED ||
			(rjob->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE &&
			 rjob->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER);
		if (can_drop != 0u) {
			if (rjob->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER) {
				memset(rjob, 0, sizeof(*rjob));
			} else {
				rjob->terminal_status = SPARK_STATUS_NOT_FOUND;
				rjob->state = SPARK_KV_PAGE_STORE_JOB_COMPLETE;
			}
			*cancelled_out = 1u;
		} else if (rjob->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE) {
			rjob->superseded = 1u;
			*active_io = 1u;
		}
	}
}

static SparkStatus kvps_supersede_write_job(
	SparkKvPageStoreWorker *worker, uint32_t page, uint64_t generation,
	uint32_t *active_io)
{
	SparkStatus status = SPARK_STATUS_OK;
	SparkKvPageStoreJob *job = kvps_find_job(
		worker, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST, page, generation);
	if (job == 0)
		return SPARK_STATUS_OK;
	if (job->state == SPARK_KV_PAGE_STORE_JOB_QUEUED) {
		if (job->reserves_backing_page != 0u)
			status = kvps_release_slot(worker, page, job->backing_slot_index);
		memset(job, 0, sizeof(*job));
		return status;
	}
	if (job->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE) {
		job->superseded = 1u;
		*active_io = 1u;
		return SPARK_STATUS_OK;
	}
	memset(job, 0, sizeof(*job));
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvPageStoreSupersede(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	uint32_t active = 0u;
	uint32_t cancelled = 0u;
	if (kvps_store_valid(store) == 0u || generation == 0u ||
		logical_page_index >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = kvps_supersede_write_job(worker, logical_page_index, generation, &active);
	kvps_supersede_reads(worker, logical_page_index, generation, &active, &cancelled);
	if (cancelled != 0u)
		(void)pthread_cond_broadcast(&worker->condition);
	if (status == SPARK_STATUS_OK && active == 0u &&
		store->generations[logical_page_index] == generation) {
		uint32_t slot = worker->backing_slots_by_logical_page[logical_page_index];
		if (store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
			slot != SPARK_KV_CACHE_NO_BLOCK)
			status = kvps_release_slot(worker, logical_page_index, slot);
		else
			kvps_forget_write_fail(store, logical_page_index);
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvStoreDropIdle(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	uint32_t idx;
	if (kvps_store_valid(store) == 0u || generation == 0u ||
		logical_page_index >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (idx = 0u; idx < store->transfer_capacity; idx++) {
		if (worker->jobs[idx].state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			worker->jobs[idx].logical_page_index == logical_page_index)
			status = SPARK_STATUS_BUSY;
	}
	if (status == SPARK_STATUS_NOT_FOUND &&
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == generation &&
		worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK) {
		status = kvps_release_slot(worker, logical_page_index,
			worker->backing_slots_by_logical_page[logical_page_index]);
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	return status;
}

SparkStatus SparkKvPageStoreSample(
	const SparkKvPageStore *store, SparkKvPageStore *sample)
{
	SparkKvPageStoreWorker *worker;
	if (kvps_store_valid(store) == 0u || sample == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	*sample = *store;
	(void)pthread_mutex_unlock(&worker->mutex);
	sample->worker_state = 0;
	return SPARK_STATUS_OK;
}

static void kvps_sort_u32(uint32_t *items, uint32_t count)
{
	uint32_t i;
	for (i = 1u; i < count; i++) {
		uint32_t key = items[i];
		uint32_t j = i;
		while (j > 0u && items[j - 1u] > key) {
			items[j] = items[j - 1u];
			j--;
		}
		items[j] = key;
	}
}

typedef struct KvpsValidScan {
	uint32_t limit;
	uint32_t stack_cap;
	uint32_t *stack_pages;
	uint32_t *count_out;
} KvpsValidScan;

static uint32_t kvps_can_skip_word(const uint8_t *valid_pages,
	uint32_t page, uint32_t step, uint32_t limit)
{
	uint64_t word = 0u;
	if ((page & 7u) != 0u || page + 8u > limit || step + 8u > limit)
		return 0u;
	memcpy(&word, valid_pages + page, sizeof(word));
	return word == 0u ? 1u : 0u;
}

static SparkStatus kvps_scan_valid_locked(
	const SparkKvPageStore *store, SparkKvPageStoreWorker *worker,
	const KvpsValidScan *scan)
{
	uint32_t start = worker->valid_scan_cursor % scan->limit;
	uint32_t step = 0u;
	uint32_t count = 0u;
	while (step < scan->limit) {
		uint32_t page = (start + step) % scan->limit;
		if (kvps_can_skip_word(store->valid_pages, page, step, scan->limit) != 0u) {
			step += 8u;
			continue;
		}
		if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_VALID) {
			if (scan->stack_cap == 0u)
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			scan->stack_pages[count++] = page;
			if (count == scan->stack_cap) {
				worker->valid_scan_cursor = (page + 1u) % scan->limit;
				kvps_sort_u32(scan->stack_pages, count);
				*scan->count_out = count;
				return SPARK_STATUS_OK;
			}
		}
		step++;
	}
	worker->valid_scan_cursor = 0u;
	if (start != 0u)
		kvps_sort_u32(scan->stack_pages, count);
	*scan->count_out = count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvStoreValidPages(SPARK_KV_STORE_VALID_PAGES_PARAMS)
{
	SparkKvPageStoreWorker *worker;
	KvpsValidScan scan;
	SparkStatus status;
	if (pages_out == 0 || count_out == 0 || (stack_capacity != 0u && stack_pages == 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*pages_out = stack_pages;
	*count_out = 0u;
	if (kvps_store_valid(store) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (limit > store->logical_page_capacity)
		limit = store->logical_page_capacity;
	if (limit == 0u)
		return SPARK_STATUS_OK;
	scan.limit = limit;
	scan.stack_cap = stack_capacity;
	scan.stack_pages = stack_pages;
	scan.count_out = count_out;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex) != 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = kvps_scan_valid_locked(store, worker, &scan);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}
