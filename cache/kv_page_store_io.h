#ifndef SPARKPIPE_KV_PAGE_STORE_IO_H
#define SPARKPIPE_KV_PAGE_STORE_IO_H

#include "kv_page_store_types.h"

typedef struct KvpsStripeSpan {
	uint8_t *dst;
	const uint8_t *src;
	uint64_t bytes;
} KvpsStripeSpan;

static inline uint32_t kvps_direct_io_unsupported(int32_t err)
{
	if (err == EINVAL)
		return 1u;
#ifdef EOPNOTSUPP
	if (err == EOPNOTSUPP)
		return 1u;
#endif
#ifdef ENOTSUP
	if (err == ENOTSUP)
		return 1u;
#endif
	return 0u;
}

static SparkStatus kvps_reserve_backing(
	SparkKvPageStore *store, const char *backing_path)
{
	uint64_t bytes = (store->maximum_backing_bytes / store->page_bytes) * store->page_bytes;
	int32_t err;
#if defined(__linux__)
	err = fallocate(store->file_descriptor, 0, 0, (off_t)bytes) == 0 ? 0 : errno;
#elif defined(__APPLE__)
	fstore_t req;
	memset(&req, 0, sizeof(req));
	req.fst_flags = F_ALLOCATEALL;
	req.fst_posmode = F_PEOFPOSMODE;
	req.fst_length = (off_t)bytes;
	err = fcntl(store->file_descriptor, F_PREALLOCATE, &req) == -1 ? errno : 0;
	if (err == 0 && ftruncate(store->file_descriptor, (off_t)bytes) != 0)
		err = errno;
#else
	err = ENOTSUP;
#endif
	if (err == 0)
		return SPARK_STATUS_OK;
	fprintf(stderr, "kv page store: backing %s cannot reserve %" PRIu64 " bytes: %s\n",
		backing_path, bytes, strerror(err));
	if (err == ENOSPC || err == EFBIG)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

#if !defined(__linux__) || !defined(O_TMPFILE)
static int32_t kvps_open_unnamed_file(const char *directory, const char *stem)
{
	char path[1024];
	int32_t written = snprintf(path, sizeof(path), "%s/%s-XXXXXX", directory, stem);
	int32_t fd;
	if (written < 0 || (size_t)written >= sizeof(path)) {
		errno = ENAMETOOLONG;
		return -1;
	}
	fd = mkstemp(path);
	if (fd >= 0)
		(void)unlink(path);
	return fd;
}
#endif

static SparkStatus kvps_open_memory_backing(
	SparkKvPageStore *store, const SparkKvPageStoreConfiguration *cfg)
{
	uint64_t bytes = (store->maximum_backing_bytes / store->page_bytes) * store->page_bytes;
	int32_t err;
#if defined(__linux__)
	store->file_descriptor = memfd_create(cfg->backing_path, MFD_CLOEXEC);
#else
	store->file_descriptor = kvps_open_unnamed_file("/tmp", "sparkpipe-kv-memory");
#endif
	if (store->file_descriptor < 0) {
		fprintf(stderr, "kv page store: memory backing %s cannot be created: %s\n",
			cfg->backing_path, strerror(errno));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	err = ftruncate(store->file_descriptor, (off_t)bytes) == 0 ? 0 : errno;
	if (err == 0)
		return SPARK_STATUS_OK;
	fprintf(stderr, "kv page store: backing %s cannot size %" PRIu64 " bytes: %s\n",
		cfg->backing_path, bytes, strerror(err));
	if (err == ENOSPC || err == EFBIG)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus kvps_open_backing(
	SparkKvPageStore *store, const SparkKvPageStoreConfiguration *cfg)
{
	int32_t flags = O_RDWR;
	if ((cfg->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u)
		return kvps_open_memory_backing(store, cfg);
#ifdef O_CLOEXEC
	flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
	flags |= O_NOFOLLOW;
#endif
	if ((cfg->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u) {
#ifdef O_DIRECT
		flags |= O_DIRECT;
#else
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
#endif
	}
	if ((cfg->flags & SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE) != 0u) {
		flags |= O_CREAT | O_EXCL;
	} else {
#ifdef O_TMPFILE
		flags |= O_TMPFILE;
#else
		store->file_descriptor = kvps_open_unnamed_file(
			cfg->backing_path, "sparkpipe-kv-backing");
		if (store->file_descriptor < 0)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return kvps_reserve_backing(store, cfg->backing_path);
#endif
	}
	store->file_descriptor = open(cfg->backing_path, flags, 0600);
	if (store->file_descriptor >= 0)
		return kvps_reserve_backing(store, cfg->backing_path);
	if ((cfg->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u &&
		kvps_direct_io_unsupported(errno) != 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus kvps_copy_bytes(
	SparkKvPageStore *store, uint32_t direction, uintptr_t device_address,
	void *host_address, uint64_t bytes)
{
	if (bytes == 0u)
		return SPARK_STATUS_OK;
	if (device_address == 0u || host_address == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (store->copy_function != 0) {
		return store->copy_function(
			store->copy_context, direction, device_address, host_address, bytes);
	}
	if (direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) {
		memcpy(host_address, (const void *)device_address, (size_t)bytes);
		return SPARK_STATUS_OK;
	}
	if (direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE) {
		memcpy((void *)device_address, host_address, (size_t)bytes);
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static inline uint32_t kvps_transfer_aligned(
	uint32_t direct_io, uint64_t offset, const void *payload, uint64_t bytes)
{
	const uint64_t align = SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT;
	if (direct_io == 0u)
		return 1u;
	if ((offset % align) != 0u || ((uintptr_t)payload % align) != 0u)
		return 0u;
	return (bytes % align) == 0u ? 1u : 0u;
}

static SparkStatus kvps_check_io_step(ssize_t done, uint32_t direct)
{
	if (done < 0 && direct != 0u && kvps_direct_io_unsupported(errno) != 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (done <= 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (direct != 0u && ((uint64_t)done % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus kvps_transfer_exact(
	const SparkKvPageStore *store, uint64_t offset, void *payload,
	uint64_t bytes, uint32_t is_write)
{
	uint8_t *cursor = (uint8_t *)payload;
	uint32_t direct = (store->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u ? 1u : 0u;
	if (kvps_transfer_aligned(direct, offset, payload, bytes) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while (bytes != 0u) {
		SparkStatus st;
		ssize_t done = is_write != 0u
			? pwrite(store->file_descriptor, cursor, (size_t)bytes, (off_t)offset)
			: pread(store->file_descriptor, cursor, (size_t)bytes, (off_t)offset);
		if (done < 0 && errno == EINTR)
			continue;
		st = kvps_check_io_step(done, direct);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		cursor += (uint64_t)done;
		offset += (uint64_t)done;
		bytes -= (uint64_t)done;
	}
	return SPARK_STATUS_OK;
}

static void kvps_stripe_range(
	uint64_t bytes, uint32_t stripe, uint64_t *begin_out, uint64_t *length_out)
{
	uint64_t stride = (bytes + SPARK_KV_PAGE_STORE_STRIPE_COUNT - 1u) /
		SPARK_KV_PAGE_STORE_STRIPE_COUNT;
	uint64_t begin = (uint64_t)stripe * stride;
	if (begin >= bytes) {
		*begin_out = bytes;
		*length_out = 0u;
		return;
	}
	*begin_out = begin;
	*length_out = begin + stride < bytes ? stride : bytes - begin;
}

static void kvps_stripe_run(
	const KvpsStripeSpan *span, uint32_t stripe,
	uint8_t digest[SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES])
{
	SparkCk128Context fast;
	uint64_t begin = 0u;
	uint64_t length = 0u;
	uint64_t offset;
	uint64_t chunk;
	kvps_stripe_range(span->bytes, stripe, &begin, &length);
	SparkCk128Initialize(&fast);
	for (offset = 0u; offset < length; offset += chunk) {
		const uint8_t *hash_ptr = span->src + begin + offset;
		chunk = length - offset < SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES
			? length - offset : SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES;
		if (span->dst != 0) {
			uint8_t *dst_ptr = span->dst + begin + offset;
			memcpy(dst_ptr, hash_ptr, (size_t)chunk);
			hash_ptr = dst_ptr;
		}
		SparkCk128Update(&fast, hash_ptr, (size_t)chunk);
	}
	SparkCk128Finalize(&fast, digest);
}

static void kvps_finalize_stripes(
	const SparkKvPageStoreWorker *worker,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkCk128Context fast;
	memset(digest, 0, SPARK_SHA256_DIGEST_BYTES);
	SparkCk128Initialize(&fast);
	SparkCk128Update(&fast, worker->pool_stripe_digests,
		sizeof(worker->pool_stripe_digests));
	SparkCk128Finalize(&fast, digest);
}

static void *kvps_stripe_helper_main(void *context)
{
	SparkKvPageStoreStripeHelper *arg = (SparkKvPageStoreStripeHelper *)context;
	SparkKvPageStoreWorker *worker = arg->worker;
	uint64_t seen = 0u;
	for (;;) {
		KvpsStripeSpan span;
		(void)pthread_mutex_lock(&worker->pool_mutex);
		while (worker->pool_stop == 0u && worker->pool_generation == seen)
			(void)pthread_cond_wait(&worker->pool_work, &worker->pool_mutex);
		if (worker->pool_stop != 0u) {
			(void)pthread_mutex_unlock(&worker->pool_mutex);
			break;
		}
		seen = worker->pool_generation;
		span.dst = worker->pool_dst;
		span.src = worker->pool_src;
		span.bytes = worker->pool_bytes;
		(void)pthread_mutex_unlock(&worker->pool_mutex);
		kvps_stripe_run(&span, arg->stripe, worker->pool_stripe_digests[arg->stripe]);
		(void)pthread_mutex_lock(&worker->pool_mutex);
		worker->pool_completed++;
		if (worker->pool_completed == worker->pool_helper_count)
			(void)pthread_cond_signal(&worker->pool_done);
		(void)pthread_mutex_unlock(&worker->pool_mutex);
	}
	return 0;
}

static void kvps_pool_ensure(SparkKvPageStoreWorker *worker)
{
	uint32_t idx;
	if (worker->pool_sync_initialized != 0u)
		return;
	if (pthread_mutex_init(&worker->pool_mutex, 0) != 0)
		return;
	if (pthread_cond_init(&worker->pool_work, 0) != 0) {
		(void)pthread_mutex_destroy(&worker->pool_mutex);
		return;
	}
	if (pthread_cond_init(&worker->pool_done, 0) != 0) {
		(void)pthread_cond_destroy(&worker->pool_work);
		(void)pthread_mutex_destroy(&worker->pool_mutex);
		return;
	}
	worker->pool_sync_initialized = 1u;
	for (idx = 0u; idx < SPARK_KV_PAGE_STORE_STRIPE_COUNT - 1u; idx++) {
		worker->helper_args[idx].worker = worker;
		worker->helper_args[idx].stripe = idx + 1u;
		if (pthread_create(&worker->helpers[idx], 0,
			kvps_stripe_helper_main, &worker->helper_args[idx]) != 0)
			break;
		worker->pool_helper_count++;
	}
}

static void kvps_parallel_copy_digest(
	SparkKvPageStoreWorker *worker, const KvpsStripeSpan *span,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	uint32_t stripe;
	kvps_pool_ensure(worker);
	if (worker->pool_helper_count == 0u) {
		for (stripe = 0u; stripe < SPARK_KV_PAGE_STORE_STRIPE_COUNT; stripe++)
			kvps_stripe_run(span, stripe, worker->pool_stripe_digests[stripe]);
		kvps_finalize_stripes(worker, digest);
		return;
	}
	(void)pthread_mutex_lock(&worker->pool_mutex);
	worker->pool_dst = span->dst;
	worker->pool_src = span->src;
	worker->pool_bytes = span->bytes;
	worker->pool_completed = 0u;
	worker->pool_generation++;
	(void)pthread_cond_broadcast(&worker->pool_work);
	(void)pthread_mutex_unlock(&worker->pool_mutex);
	kvps_stripe_run(span, 0u, worker->pool_stripe_digests[0]);
	for (stripe = worker->pool_helper_count + 1u;
		stripe < SPARK_KV_PAGE_STORE_STRIPE_COUNT; stripe++)
		kvps_stripe_run(span, stripe, worker->pool_stripe_digests[stripe]);
	(void)pthread_mutex_lock(&worker->pool_mutex);
	while (worker->pool_completed < worker->pool_helper_count)
		(void)pthread_cond_wait(&worker->pool_done, &worker->pool_mutex);
	(void)pthread_mutex_unlock(&worker->pool_mutex);
	kvps_finalize_stripes(worker, digest);
}

static void kvps_page_digest(
	const SparkKvPageStore *store, const uint8_t *page,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	if ((store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u) {
		SparkCk128Context fast;
		if (store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES &&
			store->worker_state != 0) {
			KvpsStripeSpan span = {0, page, store->page_bytes};
			kvps_parallel_copy_digest(
				(SparkKvPageStoreWorker *)store->worker_state, &span, digest);
			return;
		}
		memset(digest, 0, SPARK_SHA256_DIGEST_BYTES);
		SparkCk128Initialize(&fast);
		SparkCk128Update(&fast, page, (size_t)store->page_bytes);
		SparkCk128Finalize(&fast, digest);
		return;
	}
	{
		SparkSha256Context ctx;
		SparkSha256Initialize(&ctx);
		SparkSha256Update(&ctx, page, (size_t)store->page_bytes);
		SparkSha256Finalize(&ctx, digest);
	}
}

static inline uint32_t kvps_can_direct_map_write(
	const SparkKvPageStore *store, const SparkKvPageStoreWorker *worker,
	const SparkKvPageStoreJob *job)
{
	if ((store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) == 0u)
		return 0u;
	if (worker == 0 || worker->mapped_base == 0 || store->copy_function != 0)
		return 0u;
	return job->value_bytes == 0u && job->key_bytes == store->page_bytes ? 1u : 0u;
}

static SparkStatus kvps_exec_write(SparkKvPageStore *store, SparkKvPageStoreJob *job)
{
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	uint64_t offset = (uint64_t)job->backing_slot_index * store->page_bytes;
	uint8_t *staging = (uint8_t *)store->staging_address;
	SparkStatus status;
	if (kvps_can_direct_map_write(store, worker, job) != 0u) {
		uint8_t *slot_ptr = worker->mapped_base + offset;
		if (job->key_device_address == 0u)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES) {
			KvPageWarmSlot(slot_ptr, store->page_bytes);
			KvpsStripeSpan span = {
				slot_ptr, (const uint8_t *)job->key_device_address, store->page_bytes
			};
			kvps_parallel_copy_digest(worker, &span, job->digest);
		} else {
			memcpy(slot_ptr, (const void *)job->key_device_address,
				(size_t)store->page_bytes);
			kvps_page_digest(store, slot_ptr, job->digest);
		}
		return SPARK_STATUS_OK;
	}
	status = kvps_copy_bytes(
		store, job->direction, job->key_device_address, staging, job->key_bytes);
	if (status == SPARK_STATUS_OK) {
		status = kvps_copy_bytes(store, job->direction,
			job->value_device_address, staging + job->key_bytes, job->value_bytes);
	}
	if (status == SPARK_STATUS_OK)
		kvps_page_digest(store, staging, job->digest);
	if (status == SPARK_STATUS_OK)
		status = kvps_transfer_exact(store, offset, staging, store->page_bytes, 1u);
	SPARK_RETURN(status);
}

static SparkStatus kvps_stage_read_and_verify(
	SparkKvPageStore *store, SparkKvPageStoreJob *job, uint8_t *staging)
{
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	uint64_t offset = (uint64_t)job->backing_slot_index * store->page_bytes;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	if ((store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u &&
		worker != 0 && worker->mapped_base != 0) {
		const uint8_t *slot_ptr = worker->mapped_base + offset;
		if (store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES) {
			KvpsStripeSpan span = {staging, slot_ptr, store->page_bytes};
			kvps_parallel_copy_digest(worker, &span, digest);
		} else {
			memcpy(staging, slot_ptr, (size_t)store->page_bytes);
			kvps_page_digest(store, staging, digest);
		}
	} else {
		SparkStatus st = kvps_transfer_exact(store, offset, staging, store->page_bytes, 0u);
		if (st != SPARK_STATUS_OK) {
			job->storage_failed = 1u;
			SPARK_RETURN(st);
		}
		kvps_page_digest(store, staging, digest);
	}
	if (memcmp(digest, job->digest, sizeof(digest)) != 0) {
		job->storage_failed = 1u;
		SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvps_exec_read(SparkKvPageStore *store, SparkKvPageStoreJob *job)
{
	uint8_t *staging = (uint8_t *)store->staging_address;
	SparkStatus status;
	if (job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER &&
		job->key_device_address == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (job->read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER &&
		job->key_bytes != 0u && job->key_device_address == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = kvps_stage_read_and_verify(store, job, staging);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER) {
		memcpy((void *)job->key_device_address, staging, (size_t)store->page_bytes);
		return SPARK_STATUS_OK;
	}
	status = kvps_copy_bytes(
		store, job->direction, job->key_device_address, staging, job->key_bytes);
	if (status == SPARK_STATUS_OK) {
		status = kvps_copy_bytes(store, job->direction,
			job->value_device_address, staging + job->key_bytes, job->value_bytes);
	}
	SPARK_RETURN(status);
}

static SparkStatus kvps_exec_job(SparkKvPageStore *store, SparkKvPageStoreJob *job)
{
	if (job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST)
		return kvps_exec_write(store, job);
	if (job->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE)
		return kvps_exec_read(store, job);
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

#endif
