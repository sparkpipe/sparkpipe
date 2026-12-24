#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include "sparkpipe/spark_kv_page_store.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_ck128.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#define SPARK_KV_PAGE_STORE_JOB_FREE 0u
#define SPARK_KV_PAGE_STORE_JOB_QUEUED 1u
#define SPARK_KV_PAGE_STORE_JOB_ACTIVE 2u
#define SPARK_KV_PAGE_STORE_JOB_COMPLETE 3u
#define SPARK_KV_PAGE_STORE_PAGE_INVALID 0u
#define SPARK_KV_PAGE_STORE_PAGE_VALID 1u
#define SPARK_KV_PAGE_STORE_PAGE_RESERVED 2u
#define SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED 3u
#define SPARK_KV_PAGE_STORE_READ_ARENA 1u
#define SPARK_KV_PAGE_STORE_READ_BUFFER 2u
#define SPARK_KV_PAGE_STORE_STRIPE_COUNT 8u
#define SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES 16u
#define SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES (1024u * 1024u)
#define SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES (256u * 1024u)
typedef struct SparkKvPageStoreJob {
	uint32_t state;
	uint32_t direction;
	uint32_t read_kind;
	uint32_t logical_page_index;
	uint32_t physical_page_index;
	uint64_t generation;
	uintptr_t key_device_address;
	uintptr_t value_device_address;
	uint64_t key_bytes;
	uint64_t value_bytes;
	SparkStatus terminal_status;
	uint32_t reserves_backing_page;
	uint32_t backing_slot_index;
	uint32_t superseded;
	SparkKvCachePrefetchBlock prefetch_block;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	uint32_t storage_failed;
} SparkKvPageStoreJob;
typedef struct SparkKvPageStoreWorker SparkKvPageStoreWorker;
typedef struct SparkKvPageStoreStripeHelper {
	SparkKvPageStoreWorker *worker;
	uint32_t stripe;
} SparkKvPageStoreStripeHelper;
struct SparkKvPageStoreWorker {
	pthread_t thread;
	pthread_mutex_t mutex;
	pthread_cond_t condition;
	SparkKvPageStore *store;
	SparkKvPageStoreJob *jobs;
	uint32_t mutex_initialized;
	uint32_t condition_initialized;
	uint32_t thread_started;
	uint32_t stop;
	uint32_t next_job_index;
	uint32_t backing_slot_capacity;
	uint8_t *slot_digests;
	uint32_t *backing_slots_by_logical_page;
	uint32_t *logical_pages_by_backing_slot;
	uint8_t *slot_reclaim_pending;
	uint8_t *mapped_base;
	uint64_t mapped_bytes;
	pthread_t helpers[SPARK_KV_PAGE_STORE_STRIPE_COUNT - 1u];
	SparkKvPageStoreStripeHelper helper_args[SPARK_KV_PAGE_STORE_STRIPE_COUNT - 1u];
	pthread_mutex_t pool_mutex;
	pthread_cond_t pool_work;
	pthread_cond_t pool_done;
	uint32_t pool_sync_initialized;
	uint32_t pool_helper_count;
	uint32_t pool_stop;
	uint64_t pool_generation;
	uint32_t pool_completed;
	uint8_t *pool_dst;
	const uint8_t *pool_src;
	uint64_t pool_bytes;
	uint8_t pool_stripe_digests[SPARK_KV_PAGE_STORE_STRIPE_COUNT][SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES];
};
static uint32_t store_dio_aligned(uint64_t a, uint64_t b, uint64_t c) {
	return !((a | b | c) % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT);
}
static uint32_t store_configuration_is_valid(const SparkKvPageStoreConfiguration *c) {
	uint32_t cf;
	if (!c || c->abi_version != SPARK_KV_PAGE_STORE_ABI_VERSION ||
		c->descriptor_bytes != SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES) return 0u;
	if ((c->flags & ~SPARK_KV_PAGE_STORE_KNOWN_FLAGS) != 0u || c->reserved0) return 0u;
	cf = c->flags & (SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE |
		SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS | SPARK_KV_PAGE_STORE_FLAG_MEMORY);
	if (!cf || (cf & (cf - 1u))) return 0u;
	if (cf == SPARK_KV_PAGE_STORE_FLAG_MEMORY && (c->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO)) return 0u;
	if (!c->logical_page_capacity || !c->transfer_capacity || c->transfer_capacity > c->logical_page_capacity) return 0u;
	if (!c->page_bytes || c->page_bytes > SIZE_MAX || !c->backing_path || !c->backing_path[0]) return 0u;
	if (!c->staging_address || c->staging_bytes < c->page_bytes) return 0u;
	if ((c->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) &&
		!store_dio_aligned((uintptr_t)c->staging_address, c->staging_bytes, c->page_bytes)) return 0u;
	return c->maximum_backing_bytes >= c->page_bytes && c->maximum_backing_bytes <= INT64_MAX;
}
static uint32_t page_store_is_valid(const SparkKvPageStore *store) {
	return store && store->abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION &&
		store->descriptor_bytes == SPARK_KV_PAGE_STORE_BYTES &&
		store->logical_page_capacity && store->transfer_capacity && !store->reserved0 &&
		store->page_bytes && store->maximum_backing_bytes >= store->page_bytes &&
		store->file_descriptor >= 0 && store->staging_address &&
		store->staging_bytes >= store->page_bytes && store->worker_state &&
		store->generations && store->valid_pages ? 1u : 0u;
}
static SparkStatus SparkKvPageStoreReserve(SparkKvPageStore *store, const char *backing_path) {
	uint64_t bytes;
	int32_t error;
	bytes = (store->maximum_backing_bytes / store->page_bytes) * store->page_bytes;
#if defined(__linux__)
	error = fallocate(store->file_descriptor,0,0,(off_t)bytes) == 0 ? 0 : errno;
#elif defined(__APPLE__)
	{
		fstore_t request;
		memset(&request,0,sizeof(request));
		request.fst_flags = F_ALLOCATEALL;
		request.fst_posmode = F_PEOFPOSMODE;
		request.fst_length = (off_t)bytes;
		error = fcntl(store->file_descriptor,F_PREALLOCATE,&request) == -1 ? errno : 0;
		if ( !error && ftruncate(store->file_descriptor,(off_t)bytes) != 0 ) error = errno;
	}
#else
	error = ENOTSUP;
#endif
	if ( !error ) return SPARK_STATUS_OK;
	fprintf(stderr,"kv page store: backing %s cannot reserve %llu bytes: %s\n",backing_path,(uint64_t)bytes,
		strerror(error));
	if ( error == ENOSPC || error == EFBIG ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}
#if !defined(__linux__) || !defined(O_TMPFILE)
static int32_t page_store_unnamed_file(const char *directory,const char *stem) {
	char path[1024];
	int32_t descriptor;
	if ( snprintf(path,sizeof(path),"%s/%s-XXXXXX",directory,stem) >= (int32_t)sizeof(path) ) {
		errno = ENAMETOOLONG;
		return -1;
	}
	descriptor = mkstemp(path);
	if ( descriptor >= 0 ) (void)unlink(path);
	return descriptor;
}
#endif
static SparkStatus page_store_size_memory(SparkKvPageStore *store, const char *backing_path) {
	uint64_t bytes = (store->maximum_backing_bytes / store->page_bytes) * store->page_bytes;
	int32_t error = ftruncate(store->file_descriptor,(off_t)bytes) == 0 ? 0 : errno;
	if ( !error ) return SPARK_STATUS_OK;
	fprintf(stderr,"kv page store: backing %s cannot size %llu bytes: %s\n",backing_path,(uint64_t)bytes,strerror(error));
	if ( error == ENOSPC || error == EFBIG ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}
static SparkStatus page_store_open_memory(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration) {
#if defined(__linux__)
	store->file_descriptor = memfd_create(configuration->backing_path,MFD_CLOEXEC);
#else
	store->file_descriptor = page_store_unnamed_file("/tmp","sparkpipe-kv-memory");
#endif
	if ( store->file_descriptor < 0 ) {
		fprintf(stderr,"kv page store: memory backing %s cannot be created: %s\n",configuration->backing_path,
			strerror(errno));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return page_store_size_memory(store,configuration->backing_path);
}
static SparkStatus SparkKvPageStoreOpen(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration) {
	int32_t flags;
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u )
		return page_store_open_memory(store,configuration);
	flags = O_RDWR;
#ifdef O_CLOEXEC
	flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
	flags |= O_NOFOLLOW;
#endif
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u ) {
#ifdef O_DIRECT
		flags |= O_DIRECT;
#else
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
#endif
	}
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE) != 0u ) flags |= O_CREAT | O_EXCL;
	else {
#ifdef O_TMPFILE
		flags |= O_TMPFILE;
#else
		store->file_descriptor = page_store_unnamed_file(configuration->backing_path,"sparkpipe-kv-backing");
		if ( store->file_descriptor < 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SparkKvPageStoreReserve(store,configuration->backing_path);
#endif
	}
	store->file_descriptor = open(configuration->backing_path,flags,0600);
	if ( store->file_descriptor >= 0 ) return SparkKvPageStoreReserve(store,configuration->backing_path);
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u && (errno == EINVAL
#ifdef EOPNOTSUPP
		 || errno == EOPNOTSUPP
#endif
#ifdef ENOTSUP
		 || errno == ENOTSUP
#endif
		) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}
static SparkStatus SparkKvPageStoreCopy(SparkKvPageStore *store, uint32_t direction, uintptr_t device_address,
	void *host_address, uint64_t bytes) {
	if ( !bytes ) return SPARK_STATUS_OK;
	if ( !device_address || !host_address ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( store->copy_function )
		return store->copy_function(store->copy_context,direction, device_address,host_address,bytes);
	if ( direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
		memcpy(host_address,(const void *)device_address,(size_t)bytes);
	else if ( direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
		memcpy((void *)device_address,host_address,(size_t)bytes);
	else SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static uint32_t io_error_is_unsupported(int32_t error) {
	return error == EINVAL
#ifdef EOPNOTSUPP
		|| error == EOPNOTSUPP
#endif
#ifdef ENOTSUP
		|| error == ENOTSUP
#endif
		? 1u : 0u;
}
static ssize_t store_io_once(
	const SparkKvPageStore *store, uint64_t offset, uint8_t *cursor, uint64_t bytes, int32_t is_write) {
	for (;;) {
		ssize_t done = is_write
			? pwrite(store->file_descriptor, cursor, (size_t)bytes, (off_t)offset)
			: pread(store->file_descriptor, cursor, (size_t)bytes, (off_t)offset);
		if (done >= 0 || errno != EINTR) return done;
	}
}
static SparkStatus page_store_transfer_exact(const SparkKvPageStore *store, uint64_t offset, void *payload,
	uint64_t bytes, int32_t is_write) {
	uint8_t *cursor = (uint8_t *)payload;
	uint32_t direct_io = (store->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u;
	if (direct_io && !store_dio_aligned(offset, (uintptr_t)payload, bytes))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while (bytes) {
		ssize_t done = store_io_once(store, offset, cursor, bytes, is_write);
		if (done <= 0)
			SPARK_FAIL(done < 0 && direct_io && io_error_is_unsupported(errno)
				? SPARK_STATUS_UNSUPPORTED : SPARK_STATUS_IO_ERROR);
		if (direct_io && (uint64_t)done % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		cursor += (uint64_t)done;
		offset += (uint64_t)done;
		bytes -= (uint64_t)done;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus page_store_write_exact(const SparkKvPageStore *store, uint64_t offset, const void *payload,
	uint64_t bytes) {
	return page_store_transfer_exact(store, offset, (void *)(uintptr_t)payload, bytes, 1);
}
static SparkStatus page_store_read_exact(const SparkKvPageStore *s, uint64_t off, void *buf, uint64_t bytes) {
	return page_store_transfer_exact(s, off, buf, bytes, 0);
}
_Static_assert(SPARK_KV_PAGE_STORE_DIGEST_BYTES == SPARK_SHA256_DIGEST_BYTES,"a record digest has room for a SHA-256");
static void page_store_stripe_range(uint64_t bytes, uint32_t stripe, uint64_t *begin_out, uint64_t *length_out) {
	uint64_t stride = (bytes + SPARK_KV_PAGE_STORE_STRIPE_COUNT - 1u) / SPARK_KV_PAGE_STORE_STRIPE_COUNT;
	uint64_t begin = (uint64_t)stripe * stride;
	if ( begin >= bytes ) {
		*begin_out = bytes;
		*length_out = 0u;
		return;
	}
	*begin_out = begin;
	*length_out = begin + stride < bytes ? stride : bytes - begin;
}
static void page_store_stripe_run(uint8_t *destination, const uint8_t *source, uint64_t bytes,
	uint32_t stripe, uint8_t digest[SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES]) {
	SparkCk128Context fast;
	uint64_t begin,length,offset,chunk;
	page_store_stripe_range(bytes,stripe,&begin,&length);
	SparkCk128Initialize(&fast);
	for (offset=0u; offset<length; offset+=chunk) {
		chunk = length - offset < SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES ?
			length - offset : SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES;
		if ( destination ) memcpy(destination + begin + offset,source + begin + offset,(size_t)chunk);
		SparkCk128Update(&fast,source + begin + offset,(size_t)chunk);
	}
	SparkCk128Finalize(&fast,digest);
}
static void page_store_finalize_stripes(
	const uint8_t stripe_digests[SPARK_KV_PAGE_STORE_STRIPE_COUNT][SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES],
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	SparkCk128Context fast;
	memset(digest,0,SPARK_SHA256_DIGEST_BYTES);
	SparkCk128Initialize(&fast);
	SparkCk128Update(&fast,stripe_digests,
		sizeof(uint8_t) * SPARK_KV_PAGE_STORE_STRIPE_COUNT * SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES);
	SparkCk128Finalize(&fast,digest);
}
static void *store_stripe_helper_main(void *context) {
	SparkKvPageStoreStripeHelper *arg = (SparkKvPageStoreStripeHelper *)context;
	SparkKvPageStoreWorker *worker = arg->worker;
	uint64_t seen = 0u;
	for (;;) {
		uint8_t *dst;
		const uint8_t *src;
		uint64_t bytes;
		(void)pthread_mutex_lock(&worker->pool_mutex);
		while ( !worker->pool_stop && worker->pool_generation == seen )
			(void)pthread_cond_wait(&worker->pool_work,&worker->pool_mutex);
		if ( worker->pool_stop ) {
			(void)pthread_mutex_unlock(&worker->pool_mutex);
			break;
		}
		seen = worker->pool_generation;
		dst = worker->pool_dst;
		src = worker->pool_src;
		bytes = worker->pool_bytes;
		(void)pthread_mutex_unlock(&worker->pool_mutex);
		page_store_stripe_run(dst,src,bytes,arg->stripe, worker->pool_stripe_digests[arg->stripe]);
		(void)pthread_mutex_lock(&worker->pool_mutex);
		worker->pool_completed++;
		if ( worker->pool_completed == worker->pool_helper_count ) (void)pthread_cond_signal(&worker->pool_done);
		(void)pthread_mutex_unlock(&worker->pool_mutex);
	}
	return 0;
}
static void page_store_pool_ensure(SparkKvPageStoreWorker *worker) {
	uint32_t index;
	if ( worker->pool_sync_initialized ) return;
	if ( pthread_mutex_init(&worker->pool_mutex,0) != 0 ) return;
	if ( pthread_cond_init(&worker->pool_work,0) != 0 ) {
		(void)pthread_mutex_destroy(&worker->pool_mutex);
		return;
	}
	if ( pthread_cond_init(&worker->pool_done,0) != 0 ) {
		(void)pthread_cond_destroy(&worker->pool_work);
		(void)pthread_mutex_destroy(&worker->pool_mutex);
		return;
	}
	worker->pool_sync_initialized = 1u;
	for (index=0u; index<SPARK_KV_PAGE_STORE_STRIPE_COUNT - 1u; index++) {
		worker->helper_args[index].worker = worker;
		worker->helper_args[index].stripe = index + 1u;
		if ( pthread_create(&worker->helpers[index],0,store_stripe_helper_main, &worker->helper_args[index]) != 0 ) break;
		worker->pool_helper_count++;
	}
}
static void store_parallel_copy_digest(SparkKvPageStoreWorker *worker,
	uint8_t *destination, const uint8_t *source, uint64_t bytes, uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	uint32_t stripe;
	page_store_pool_ensure(worker);
	if ( !worker->pool_helper_count ) {
		for (stripe=0u; stripe<SPARK_KV_PAGE_STORE_STRIPE_COUNT; stripe++)
			page_store_stripe_run(destination,source,bytes,stripe, worker->pool_stripe_digests[stripe]);
		page_store_finalize_stripes(worker->pool_stripe_digests,digest);
		return;
	}
	(void)pthread_mutex_lock(&worker->pool_mutex);
	worker->pool_dst = destination;
	worker->pool_src = source;
	worker->pool_bytes = bytes;
	worker->pool_completed = 0u;
	worker->pool_generation++;
	(void)pthread_cond_broadcast(&worker->pool_work);
	(void)pthread_mutex_unlock(&worker->pool_mutex);
	page_store_stripe_run(destination,source,bytes,0u,worker->pool_stripe_digests[0]);
	for (stripe=worker->pool_helper_count + 1u; stripe<SPARK_KV_PAGE_STORE_STRIPE_COUNT; stripe++)
		page_store_stripe_run(destination,source,bytes,stripe, worker->pool_stripe_digests[stripe]);
	(void)pthread_mutex_lock(&worker->pool_mutex);
	while ( worker->pool_completed < worker->pool_helper_count )
		(void)pthread_cond_wait(&worker->pool_done,&worker->pool_mutex);
	(void)pthread_mutex_unlock(&worker->pool_mutex);
	page_store_finalize_stripes(worker->pool_stripe_digests,digest);
}
static void SparkKvPageStoreDigest(const SparkKvPageStore *store,const uint8_t *page,
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES]) {
	SparkSha256Context context;
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u ) {
		if ( store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES && store->worker_state ) {
			store_parallel_copy_digest((SparkKvPageStoreWorker *)store->worker_state, 0,page,store->page_bytes,digest);
			return;
		} {
			SparkCk128Context fast;
			memset(digest,0,SPARK_SHA256_DIGEST_BYTES);
			SparkCk128Initialize(&fast);
			SparkCk128Update(&fast,page,(size_t)store->page_bytes);
			SparkCk128Finalize(&fast,digest);
		}
		return;
	}
	SparkSha256Initialize(&context);
	SparkSha256Update(&context,page,(size_t)store->page_bytes);
	SparkSha256Finalize(&context,digest);
}
#include "kv_page_store_worker.h"
static SparkStatus page_store_worker_initialize(SparkKvPageStore *store) {
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)calloc(1u,sizeof(*worker));
	if ( !worker ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	store->worker_state = worker;
	worker->store = store;
	worker->jobs = (SparkKvPageStoreJob *)calloc(store->transfer_capacity, sizeof(worker->jobs[0]));
	uint64_t backing_slot_capacity = store->maximum_backing_bytes / store->page_bytes;
	if ( backing_slot_capacity > store->logical_page_capacity ) backing_slot_capacity = store->logical_page_capacity;
	worker->backing_slot_capacity = (uint32_t)backing_slot_capacity;
	worker->backing_slots_by_logical_page = (uint32_t *)malloc((uint64_t)store->logical_page_capacity * sizeof(uint32_t));
	worker->logical_pages_by_backing_slot = (uint32_t *)malloc((uint64_t)worker->backing_slot_capacity * sizeof(uint32_t));
	worker->slot_digests = (uint8_t *)calloc(worker->backing_slot_capacity,SPARK_SHA256_DIGEST_BYTES);
	worker->slot_reclaim_pending = (uint8_t *)calloc(worker->backing_slot_capacity,sizeof(uint8_t));
	if (!worker->jobs || !worker->backing_slots_by_logical_page || !worker->logical_pages_by_backing_slot)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!worker->slot_digests || !worker->slot_reclaim_pending || pthread_mutex_init(&worker->mutex, 0) != 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(worker->backing_slots_by_logical_page,0xff, (uint64_t)store->logical_page_capacity * sizeof(uint32_t));
	memset(worker->logical_pages_by_backing_slot,0xff, (uint64_t)worker->backing_slot_capacity * sizeof(uint32_t));
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u ) {
		uint64_t mapped_bytes = backing_slot_capacity * store->page_bytes;
		if ( mapped_bytes && mapped_bytes <= SIZE_MAX ) {
			void *mapped = mmap(0,(size_t)mapped_bytes,PROT_READ | PROT_WRITE,MAP_SHARED,store->file_descriptor,0);
			if ( mapped != MAP_FAILED ) {
				worker->mapped_base = (uint8_t *)mapped;
				worker->mapped_bytes = mapped_bytes;
			}
		}
	}
	worker->mutex_initialized = 1u;
	if ( pthread_cond_init(&worker->condition,0) != 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->condition_initialized = 1u;
	if ( pthread_create(&worker->thread,0,page_store_worker_main,worker) != 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->thread_started = 1u;
	return SPARK_STATUS_OK;
}
SparkStatus SparkKvPageStoreInitialize(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration) {
	SparkStatus status;
	if ( !store || store_configuration_is_valid(configuration) == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(store,0,sizeof(*store));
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
	store->generations = (uint64_t *)calloc(store->logical_page_capacity, sizeof(store->generations[0]));
	store->valid_pages = (uint8_t *)calloc(store->logical_page_capacity, sizeof(store->valid_pages[0]));
	status = store->generations && store->valid_pages ? SparkKvPageStoreOpen(store,configuration) :
		SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( !status ) status = page_store_worker_initialize(store);
	if ( status ) SparkKvPageStoreDestroy(store);
	SPARK_RETURN(status);
}
void SparkKvPageStoreDestroy(SparkKvPageStore *store) {
	if ( !store ) return;
	page_store_worker_destroy(store);
	if ( store->file_descriptor >= 0 ) (void)close(store->file_descriptor);
	free(store->valid_pages);
	free(store->generations);
	memset(store,0,sizeof(*store));
	store->file_descriptor = -1;
}
static uint32_t worker_is_busy(const SparkKvPageStore *store, const SparkKvPageStoreWorker *w) {
	uint32_t i;
	for (i = 0u; i < store->transfer_capacity; i++)
		if (w->jobs[i].state == SPARK_KV_PAGE_STORE_JOB_QUEUED || w->jobs[i].state == SPARK_KV_PAGE_STORE_JOB_ACTIVE)
			return 1u;
	for (i = 0u; i < w->backing_slot_capacity; i++)
		if (w->slot_reclaim_pending[i] == 2u) return 1u;
	return 0u;
}
SparkStatus SparkKvWaitForTransfers(SparkKvPageStore *store) {
	SparkStatus status = SPARK_STATUS_OK;
	if (!page_store_is_valid(store)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	while (worker_is_busy(store, worker)) {
		if (pthread_cond_wait(&worker->condition, &worker->mutex)) {
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}
static void page_store_queue_job(SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job) {
	job->state = SPARK_KV_PAGE_STORE_JOB_QUEUED;
	job->terminal_status = SPARK_STATUS_BUSY;
	(void)pthread_cond_broadcast(&worker->condition);
}
SparkStatus SparkKvPageStoreWriteback(void *context, uint32_t logical_page_index,
	uint32_t physical_page_index, uint64_t generation, uintptr_t key_device_address,
	uint64_t key_bytes, uintptr_t value_device_address, uint64_t value_bytes) {
	SparkKvPageStore *store = (SparkKvPageStore *)context;
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t handled = 0u;
	if (!page_store_is_valid(store) || logical_page_index >= store->logical_page_capacity || !generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (key_bytes > store->page_bytes || value_bytes != store->page_bytes - key_bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = kv_check_write_state(store, worker, logical_page_index, generation, &handled);
	if (handled) {
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_RETURN(status);
	}
	job = store_find_free_job(worker);
	if (!job) {
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	job->direction = SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST;
	job->logical_page_index = logical_page_index;
	job->physical_page_index = physical_page_index;
	job->generation = generation;
	job->key_device_address = key_device_address;
	job->value_device_address = value_device_address;
	job->key_bytes = key_bytes;
	job->value_bytes = value_bytes;
	status = kv_reserve_write_slot(store, worker, job);
	if (status) {
		(void)pthread_mutex_unlock(&worker->mutex);
		return status;
	}
	if (store->write_meter && !(store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY))
		SparkKvWriteMeterRecord(store->write_meter, store->page_bytes, SparkMonotonicNs());
	page_store_queue_job(worker, job);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}
static SparkStatus page_store_readback_locked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index,
	uint64_t generation,uintptr_t destination) {
	SparkKvPageStore *store = worker->store;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	job = page_store_find_job(worker,SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,generation);
	if ( job ) {
		if ( job->read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER || job->key_device_address != destination ||
			job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE )
			SPARK_FAIL(SPARK_STATUS_BUSY);
		status = job->terminal_status;
		memset(job,0,sizeof(*job));
		SPARK_RETURN(status);
	}
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != generation ||
		worker->backing_slots_by_logical_page[logical_page_index] == SPARK_KV_CACHE_NO_BLOCK )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	job = store_find_free_job(worker);
	if ( !job ) SPARK_FAIL(SPARK_STATUS_BUSY);
	job->direction = SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE;
	job->read_kind = SPARK_KV_PAGE_STORE_READ_BUFFER;
	job->logical_page_index = logical_page_index;
	job->generation = generation;
	job->key_device_address = destination;
	job->key_bytes = store->page_bytes;
	job->backing_slot_index = worker->backing_slots_by_logical_page[logical_page_index];
	memcpy(job->digest,worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,
		SPARK_SHA256_DIGEST_BYTES);
	page_store_queue_job(worker,job);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}
SparkStatus SparkKvStoreRecordDigest(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation,
	uint8_t digest[SPARK_KV_PAGE_STORE_DIGEST_BYTES]) {
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t slot;
	if ( page_store_is_valid(store) == 0u || logical_page_index >= store->logical_page_capacity || !generation || !digest )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	slot = worker->backing_slots_by_logical_page[logical_page_index];
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != generation || slot == SPARK_KV_CACHE_NO_BLOCK )
		status = SPARK_STATUS_NOT_FOUND;
	else if ( page_store_find_job(worker,SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,logical_page_index,generation) != 0 )
		status = SPARK_STATUS_BUSY;
	else memcpy(digest,worker->slot_digests + (uint64_t)slot * SPARK_SHA256_DIGEST_BYTES,SPARK_KV_PAGE_STORE_DIGEST_BYTES);
	(void)pthread_mutex_unlock(&worker->mutex);
	return status;
}
SparkStatus SparkKvPageStoreReadback(SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation,
	uintptr_t destination, uint64_t bytes) {
	if (!page_store_is_valid(store) || logical_page_index >= store->logical_page_capacity || !generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!destination || bytes != store->page_bytes || bytes > UINTPTR_MAX - destination)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkStatus status;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = page_store_readback_locked(worker,logical_page_index,generation,destination);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}
static void store_build_completed_plan(const SparkKvPageStoreJob *job, SparkKvCachePrefetchPlan *plan) {
	memset(plan,0,sizeof(*plan));
	plan->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	plan->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES;
	plan->lane_count = 1u;
	plan->requested_logical_block_count = 1u;
	plan->prefetch_block_count = 1u;
	plan->reserved_block_count = 1u;
	plan->lane_block_counts[0u] = 1u;
	plan->blocks[0u] = job->prefetch_block;
}
static SparkStatus finish_h2d_job(SparkKvCacheArena *arena, const SparkKvPageStoreJob *job) {
	SparkKvCachePrefetchPlan plan;
	SparkStatus status = job->terminal_status;
	if (job->direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE) return SPARK_STATUS_OK;
	store_build_completed_plan(job, &plan);
	if (!status) status = KvArenaMarkPrefetch(arena, &plan);
	if (status) (void)KvArenaCancelPrefetch(arena, &plan);
	return status;
}
static SparkStatus page_store_finish_prefetch(SparkKvPageStore *store,
	SparkKvCacheArena *arena, uint32_t logical_page_index, uint64_t generation) {
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkKvPageStoreJob *job, completed;
	SparkStatus status;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	job = page_store_find_job(worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE, logical_page_index, generation);
	if (!job || job->read_kind != SPARK_KV_PAGE_STORE_READ_ARENA || job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE) {
		status = !job ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_BUSY;
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_RETURN(status);
	}
	completed = *job;
	memset(job, 0, sizeof(*job));
	(void)pthread_mutex_unlock(&worker->mutex);
	status = finish_h2d_job(arena, &completed);
	SPARK_RETURN(status);
}
static SparkStatus page_store_start_prefetch(SparkKvPageStore *store,
	SparkKvCacheArena *arena, uint32_t logical_page_index) {
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job = 0;
	SparkKvCachePrefetchPlan plan;
	SparkStatus status,result = SPARK_STATUS_BUSY;
	status = KvArenaBuildPrefetch(arena,&logical_page_index,1u, 1u,&plan);
	if ( status ) SPARK_RETURN(status);
	if ( plan.prefetch_block_count != 1u ) {
		(void)KvArenaCancelPrefetch(arena,&plan);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( arena->key_block_stride_bytes > store->page_bytes ||
		arena->value_block_stride_bytes > store->page_bytes - arena->key_block_stride_bytes ) {
		(void)KvArenaCancelPrefetch(arena,&plan);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) {
		(void)KvArenaCancelPrefetch(arena,&plan);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != plan.blocks[0u].generation ||
		worker->backing_slots_by_logical_page[logical_page_index] == SPARK_KV_CACHE_NO_BLOCK )
		result = SPARK_STATUS_NOT_FOUND;
	else if ( page_store_find_job(worker,SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,
		plan.blocks[0u].generation) == 0 )
		job = store_find_free_job(worker);
	if ( job ) {
		job->direction = SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE;
		job->read_kind = SPARK_KV_PAGE_STORE_READ_ARENA;
		job->logical_page_index = logical_page_index;
		job->physical_page_index = plan.blocks[0u].resident_slot_index;
		job->generation = plan.blocks[0u].generation;
		job->key_device_address = plan.blocks[0u].key_device_address;
		job->value_device_address = plan.blocks[0u].value_device_address;
		job->key_bytes = arena->key_block_stride_bytes;
		job->value_bytes = arena->value_block_stride_bytes;
		job->backing_slot_index = worker->backing_slots_by_logical_page[logical_page_index];
		memcpy(job->digest,worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,
			SPARK_SHA256_DIGEST_BYTES);
		job->prefetch_block = plan.blocks[0u];
		page_store_queue_job(worker,job);
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	if ( !job ) (void)KvArenaCancelPrefetch(arena,&plan);
	SPARK_FAIL(result);
}
SparkStatus SparkKvPageStoreProgress(SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t maximum_job_count) {
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob completed;
	SparkStatus result = SPARK_STATUS_OK, status;
	uint32_t completed_count = 0u, found = 0u;
	if (!page_store_is_valid(store) || !arena || !maximum_job_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	while (completed_count < maximum_job_count) {
		status = page_store_pop_completed(store, worker, &completed, &found);
		if (status) SPARK_RETURN(status);
		if (!found) break;
		completed_count++;
		status = finish_h2d_job(arena, &completed);
		if (!result && status) result = status;
	}
	return result;
}
static SparkStatus store_can_invalidate_locked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index,
	uint64_t generation) {
	SparkKvPageStore *store = worker->store;
	SparkKvPageStoreJob *job;
	uint32_t backing_slot_index,index;
	for (index=0u; index<store->transfer_capacity; index++) {
		job = &worker->jobs[index];
		if ( job->state != SPARK_KV_PAGE_STORE_JOB_FREE && job->logical_page_index == logical_page_index &&
			!(job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE && job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) )
			SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_INVALID ||
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED )
		return worker->backing_slots_by_logical_page[logical_page_index] == SPARK_KV_CACHE_NO_BLOCK ? SPARK_STATUS_OK :
			SPARK_STATUS_INTERNAL_ERROR;
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != generation )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	backing_slot_index = worker->backing_slots_by_logical_page[logical_page_index];
	if ( backing_slot_index >= worker->backing_slot_capacity ||
		worker->logical_pages_by_backing_slot[backing_slot_index] != logical_page_index || !store->backing_page_count )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
static void free_completed_writes_locked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index) {
	SparkKvPageStoreJob *job;
	uint32_t index;
	for (index=0u; index<worker->store->transfer_capacity; index++) {
		job = &worker->jobs[index];
		if ( job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE &&
			job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST && job->logical_page_index == logical_page_index )
			memset(job,0,sizeof(*job));
	}
}
static SparkStatus page_store_invalidate_locked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index) {
	free_completed_writes_locked(worker,logical_page_index);
	forget_write_failure_locked(worker->store,logical_page_index);
	if ( worker->store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_INVALID ) return SPARK_STATUS_OK;
	return release_backing_slot_locked(worker,logical_page_index,
		worker->backing_slots_by_logical_page[logical_page_index]);
}
SparkStatus SparkKvStoreValidateRecord(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation) {
	if ( page_store_is_valid(store) == 0u || !generation || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkStatus status;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SPARK_STATUS_NOT_FOUND;
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_RESERVED ) status = SPARK_STATUS_BUSY;
	else if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == generation )
		status = worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK ? SPARK_STATUS_OK :
			SPARK_STATUS_INTERNAL_ERROR;
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}
SparkStatus SparkKvPageStoreInvalidate(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation) {
	if ( page_store_is_valid(store) == 0u || !generation || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkStatus status;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = store_can_invalidate_locked(worker,logical_page_index,generation);
	if ( !status ) status = page_store_invalidate_locked(worker,logical_page_index);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}
static uint32_t can_rekey_locked(const SparkKvPageStore *s, const SparkKvPageStoreWorker *w,
	uint32_t from_page, uint64_t from_gen, uint32_t to_page) {
	uint32_t slot = w->backing_slots_by_logical_page[from_page];
	if (s->valid_pages[from_page] != SPARK_KV_PAGE_STORE_PAGE_VALID || s->generations[from_page] != from_gen) return 0u;
	if (slot >= w->backing_slot_capacity || w->logical_pages_by_backing_slot[slot] != from_page) return 0u;
	return s->valid_pages[to_page] == SPARK_KV_PAGE_STORE_PAGE_INVALID &&
		w->backing_slots_by_logical_page[to_page] == SPARK_KV_CACHE_NO_BLOCK;
}
SparkStatus SparkKvPageStoreRekey(SparkKvPageStore *store, uint32_t from_page, uint64_t from_generation,
	uint32_t to_page, uint64_t to_generation) {
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	uint32_t index, slot;
	if (!page_store_is_valid(store) || !from_generation || !to_generation) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (from_page == to_page || from_page >= store->logical_page_capacity || to_page >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (index = 0u; index < store->transfer_capacity; index++)
		if (worker->jobs[index].state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			(worker->jobs[index].logical_page_index == from_page || worker->jobs[index].logical_page_index == to_page))
			status = SPARK_STATUS_BUSY;
	if (status == SPARK_STATUS_NOT_FOUND && can_rekey_locked(store, worker, from_page, from_generation, to_page)) {
		slot = worker->backing_slots_by_logical_page[from_page];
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
SparkStatus SparkKvStoreInvalidatePair(SparkKvPageStore *first, SparkKvPageStore *second,
	uint32_t logical_page_index, uint64_t generation) {
	SparkKvPageStoreWorker *left, *right;
	SparkKvPageStore *swap;
	SparkStatus status;
	if (first == second || !page_store_is_valid(first) || !page_store_is_valid(second))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!generation || logical_page_index >= first->logical_page_capacity ||
		logical_page_index >= second->logical_page_capacity) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (uintptr_t)first > (uintptr_t)second ) {
		swap = first;
		first = second;
		second = swap;
	}
	left = (SparkKvPageStoreWorker *)first->worker_state;
	right = (SparkKvPageStoreWorker *)second->worker_state;
	if ( pthread_mutex_lock(&left->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( pthread_mutex_lock(&right->mutex) != 0 ) {
		(void)pthread_mutex_unlock(&left->mutex);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = store_can_invalidate_locked(left,logical_page_index,generation);
	if ( !status ) status = store_can_invalidate_locked(right,logical_page_index,generation);
	if ( !status ) status = page_store_invalidate_locked(left,logical_page_index);
	if ( !status ) status = page_store_invalidate_locked(right,logical_page_index);
	(void)pthread_mutex_unlock(&right->mutex);
	(void)pthread_mutex_unlock(&left->mutex);
	SPARK_RETURN(status);
}
SparkStatus SparkKvPageStorePrefetch(SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t logical_page_index) {
	SparkKvCacheBlockView view;
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t backing_valid;
	if ( page_store_is_valid(store) == 0u || !arena || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = KvCacheArenaResolve(arena,logical_page_index,&view);
	if ( status ) SPARK_RETURN(status);
	if ( (view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u ) return SPARK_STATUS_OK;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	backing_valid = (view.flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u &&
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == view.generation &&
		worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK ? 1u : 0u;
	job = page_store_find_job(worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,view.generation);
	(void)pthread_mutex_unlock(&worker->mutex);
	if ( !backing_valid ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( job ) return page_store_finish_prefetch(store,arena,logical_page_index, view.generation);
	return page_store_start_prefetch(store,arena,logical_page_index);
}
SparkStatus SparkKvPageStoreSupersede(SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation) {
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t active = 0u;
	if (!page_store_is_valid(store) || !generation || logical_page_index >= store->logical_page_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	job = page_store_find_job(worker, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST, logical_page_index, generation);
	if (job && job->state == SPARK_KV_PAGE_STORE_JOB_QUEUED) {
		if (job->reserves_backing_page)
			status = release_backing_slot_locked(worker, logical_page_index, job->backing_slot_index);
		memset(job, 0, sizeof(*job));
	} else if (job && job->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE) {
		job->superseded = 1u;
		active = 1u;
	} else if (job) memset(job, 0, sizeof(*job));
	kv_cancel_read_jobs(store, worker, logical_page_index, generation, &active);
	if (!status && !active && store->generations[logical_page_index] == generation) {
		if (store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
			worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK)
			status = release_backing_slot_locked(worker, logical_page_index,
				worker->backing_slots_by_logical_page[logical_page_index]);
		else forget_write_failure_locked(store, logical_page_index);
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}
SparkStatus SparkKvPageStoreReleaseIdle(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation) {
	if ( page_store_is_valid(store) == 0u || !generation || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	SparkStatus status;
	uint32_t index;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SPARK_STATUS_NOT_FOUND;
	for (index=0u; index<store->transfer_capacity; index++)
		if ( worker->jobs[index].state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			worker->jobs[index].logical_page_index == logical_page_index )
			status = SPARK_STATUS_BUSY;
	if ( status == SPARK_STATUS_NOT_FOUND && store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == generation &&
		worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK )
		status = release_backing_slot_locked(worker,logical_page_index,
			worker->backing_slots_by_logical_page[logical_page_index]);
	(void)pthread_mutex_unlock(&worker->mutex);
	return status;
}
SparkStatus SparkKvPageStoreSample(const SparkKvPageStore *store,SparkKvPageStore *sample) {
	if ( page_store_is_valid(store) == 0u || !sample ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvPageStoreWorker *worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	*sample = *store;
	(void)pthread_mutex_unlock(&worker->mutex);
	sample->worker_state = 0;
	return SPARK_STATUS_OK;
}
static SparkStatus kv_append_valid_page(
	uint32_t page, uint32_t *stack_pages, uint32_t **pages, uint32_t *cap, uint32_t *count) {
	if (*count == *cap) {
		size_t next = *cap ? (size_t)*cap * 2u : 256u;
		uint32_t *grown = 0;
		if (next <= (size_t)UINT32_MAX) {
			if (*pages == stack_pages) grown = (uint32_t *)malloc(next * sizeof(*grown));
			else grown = (uint32_t *)realloc(*pages, next * sizeof(*grown));
		}
		if (!grown) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if (*pages == stack_pages && *count) memcpy(grown, stack_pages, (size_t)*count * sizeof(*grown));
		*pages = grown;
		*cap = (uint32_t)next;
	}
	(*pages)[(*count)++] = page;
	return SPARK_STATUS_OK;
}
static uint32_t valid_word_zero(const uint8_t *valid_pages, uint32_t page, uint32_t limit) {
	uint64_t word;
	if (page + 8u > limit) return 0u;
	memcpy(&word, valid_pages + page, sizeof(word));
	return !word;
}
SparkStatus SparkKvPageStoreListValidPages(const SparkKvPageStore *store, uint32_t limit,
	uint32_t *stack_pages, uint32_t stack_capacity, uint32_t **pages_out, uint32_t *count_out) {
	SparkKvPageStoreWorker *worker;
	uint32_t *pages = stack_pages, capacity = stack_capacity, count = 0u, page = 0u;
	if (!pages_out || !count_out || (stack_capacity && !stack_pages)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*pages_out = stack_pages;
	*count_out = 0u;
	if (!page_store_is_valid(store)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!store->valid_pages) return SPARK_STATUS_OK;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if (limit > store->logical_page_capacity) limit = store->logical_page_capacity;
	if (pthread_mutex_lock(&worker->mutex)) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	while (page < limit) {
		if (valid_word_zero(store->valid_pages, page, limit)) {
			page += 8u;
			continue;
		}
		if (store->valid_pages[page] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
			kv_append_valid_page(page, stack_pages, &pages, &capacity, &count)) {
			if (pages != stack_pages) free(pages);
			(void)pthread_mutex_unlock(&worker->mutex);
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		page++;
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	*pages_out = pages;
	*count_out = count;
	return SPARK_STATUS_OK;
}
