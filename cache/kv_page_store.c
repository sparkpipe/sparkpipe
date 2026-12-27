#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64

#include "sparkpipe/spark_kv_page_store.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_slot_pool.h"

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
}
SparkKvPageStoreJob;

typedef struct SparkKvPageStoreWorker SparkKvPageStoreWorker;

typedef struct SparkKvPageStoreStripeHelper {
	SparkKvPageStoreWorker *worker;
	uint32_t stripe;
}
SparkKvPageStoreStripeHelper;

struct SparkKvPageStoreWorker {
	pthread_t thread;
	pthread_mutex_t mutex;
	pthread_cond_t condition;
	SparkKvPageStore *store;
	SparkKvPageStoreJob *jobs;
	SparkSlotPool job_pool;
	uint32_t *job_next_free;
	uint64_t *job_active_words;
	SparkSlotSet queued_jobs;
	uint64_t *queued_job_words;
	uint32_t active_job_count;
	uint32_t mutex_initialized;
	uint32_t condition_initialized;
	uint32_t thread_started;
	uint32_t stop;
	uint32_t next_job_index;
	uint32_t backing_slot_capacity;
	uint32_t free_backing_head;
	uint32_t *free_backing_next;
	SparkSlotSet reclaim_pending_slots;
	uint64_t *reclaim_pending_words;
	uint32_t reclaiming_slot_count;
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

static uint32_t SparkKvPageStoreConfigurationIsValid(const SparkKvPageStoreConfiguration *configuration)
{
	uint32_t creation_flags;
	creation_flags = configuration != 0 ? configuration->flags & (SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE |
		 SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS | SPARK_KV_PAGE_STORE_FLAG_MEMORY) : 0u;
	if ( configuration == 0 || configuration->abi_version != SPARK_KV_PAGE_STORE_ABI_VERSION ||
		configuration->descriptor_bytes != SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES ||
		(configuration->flags & ~SPARK_KV_PAGE_STORE_KNOWN_FLAGS) != 0u ||
		(creation_flags != SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE &&
		 creation_flags != SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS && creation_flags != SPARK_KV_PAGE_STORE_FLAG_MEMORY) ||
		(creation_flags == SPARK_KV_PAGE_STORE_FLAG_MEMORY &&
		 (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u) ||
		configuration->logical_page_capacity == 0u || configuration->transfer_capacity == 0u ||
		configuration->transfer_capacity > configuration->logical_page_capacity ||
		configuration->reserved0 != 0u || configuration->page_bytes == 0u || configuration->page_bytes > SIZE_MAX ||
		configuration->backing_path == 0 || configuration->backing_path[0] == '\0' ||
		configuration->staging_address == 0 || configuration->staging_bytes < configuration->page_bytes )
		return(0u);
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u && (((uintptr_t)configuration->staging_address %
		  SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u || (configuration->staging_bytes %
		  SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u || (configuration->page_bytes %
		  SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u) )
		return(0u);
	return(configuration->maximum_backing_bytes >= configuration->page_bytes &&
		configuration->maximum_backing_bytes <= INT64_MAX ? 1u : 0u);
}

static uint32_t SparkKvPageStoreIsValid(const SparkKvPageStore *store)
{
	return(store != 0 && store->abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION &&
		store->descriptor_bytes == SPARK_KV_PAGE_STORE_BYTES &&
		store->logical_page_capacity != 0u && store->transfer_capacity != 0u && store->reserved0 == 0u &&
		store->page_bytes != 0u && store->maximum_backing_bytes >= store->page_bytes &&
		store->file_descriptor >= 0 && store->staging_address != 0 &&
		store->staging_bytes >= store->page_bytes && store->worker_state != 0 &&
		store->generations != 0 && store->valid_pages != 0 ? 1u : 0u);
}

static SparkStatus SparkKvPageStoreReserve(SparkKvPageStore *store, const char *backing_path)
{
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
		if ( error == 0 && ftruncate(store->file_descriptor,(off_t)bytes) != 0 )
			error = errno;
	}
#else
	error = ENOTSUP;
#endif
	if ( error == 0 ) return(SPARK_STATUS_OK);
	fprintf(stderr,"kv page store: backing %s cannot reserve %llu bytes: %s\n",backing_path,(unsigned long long)bytes,strerror(error));
	if ( error == ENOSPC || error == EFBIG ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

#if !defined(__linux__) || !defined(O_TMPFILE)
static int SparkKvPageStoreUnnamedFile(const char *directory,const char *stem)
{
	char path[1024];
	int descriptor;
	if ( snprintf(path,sizeof(path),"%s/%s-XXXXXX",directory,stem) >= (int)sizeof(path) ) {
		errno = ENAMETOOLONG;
		return(-1);
	}
	descriptor = mkstemp(path);
	if ( descriptor >= 0 )
		(void)unlink(path);
	return(descriptor);
}
#endif

static SparkStatus SparkKvPageStoreSizeMemory(SparkKvPageStore *store, const char *backing_path)
{
	uint64_t bytes = (store->maximum_backing_bytes / store->page_bytes) * store->page_bytes;
	int32_t error = ftruncate(store->file_descriptor,(off_t)bytes) == 0 ? 0 : errno;
	if ( error == 0 ) return(SPARK_STATUS_OK);
	fprintf(stderr,"kv page store: backing %s cannot size %llu bytes: %s\n",backing_path,(unsigned long long)bytes,strerror(error));
	if ( error == ENOSPC || error == EFBIG ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus SparkKvPageStoreOpenMemory(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration)
{
#if defined(__linux__)
	store->file_descriptor = memfd_create(configuration->backing_path,MFD_CLOEXEC);
#else
	store->file_descriptor = SparkKvPageStoreUnnamedFile("/tmp","sparkpipe-kv-memory");
#endif
	if ( store->file_descriptor < 0 ) {
		fprintf(stderr,"kv page store: memory backing %s cannot be created: %s\n",configuration->backing_path,strerror(errno));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return(SparkKvPageStoreSizeMemory(store,configuration->backing_path));
}

static SparkStatus SparkKvPageStoreOpen(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration)
{
	int32_t flags;
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u )
		return(SparkKvPageStoreOpenMemory(store,configuration));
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
	if ( (configuration->flags & SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE) != 0u )
		flags |= O_CREAT | O_EXCL;
	else {
#ifdef O_TMPFILE
		flags |= O_TMPFILE;
#else
		store->file_descriptor = SparkKvPageStoreUnnamedFile(configuration->backing_path,"sparkpipe-kv-backing");
		if ( store->file_descriptor < 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return(SparkKvPageStoreReserve(store,configuration->backing_path));
#endif
	}
	store->file_descriptor = open(configuration->backing_path,flags,0600);
	if ( store->file_descriptor >= 0 ) return(SparkKvPageStoreReserve(store,configuration->backing_path));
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
	void *host_address, uint64_t bytes)
{
	if ( bytes == 0u ) return(SPARK_STATUS_OK);
	if ( device_address == 0u || host_address == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( store->copy_function != 0 )
		return(store->copy_function(store->copy_context,direction, device_address,host_address,bytes));
	if ( direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
		memcpy(host_address,(const void *)device_address,(size_t)bytes);
	else if ( direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
		memcpy((void *)device_address,host_address,(size_t)bytes);
	else
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static uint32_t SparkKvPageStoreDirectIoErrorIsUnsupported(int32_t error)
{
	return(error == EINVAL
#ifdef EOPNOTSUPP
		|| error == EOPNOTSUPP
#endif
#ifdef ENOTSUP
		|| error == ENOTSUP
#endif
		? 1u : 0u);
}

static SparkStatus SparkKvPageStoreTransferExact(const SparkKvPageStore *store, uint64_t offset, void *payload,
	uint64_t bytes, int is_write)
{
	uint8_t *cursor = (uint8_t *)payload;
	uint32_t direct_io = (store->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u ? 1u : 0u;
	if ( direct_io != 0u && ((offset % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u ||
		 ((uintptr_t)payload % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u ||
		 (bytes % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while ( bytes != 0u ) {
		ssize_t done = is_write
			? pwrite(store->file_descriptor, cursor, (size_t)bytes, (off_t)offset)
			: pread(store->file_descriptor, cursor, (size_t)bytes, (off_t)offset);
		if ( done < 0 && errno == EINTR ) continue;
		if ( done < 0 && direct_io != 0u && SparkKvPageStoreDirectIoErrorIsUnsupported(errno) != 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		if ( done <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if ( direct_io != 0u && (uint64_t)done % SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT != 0u )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		cursor += (uint64_t)done;
		offset += (uint64_t)done;
		bytes -= (uint64_t)done;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkKvPageStoreWriteExact(const SparkKvPageStore *store, uint64_t offset, const void *payload, uint64_t bytes)
{
	return SparkKvPageStoreTransferExact(store, offset, (void *)(uintptr_t)payload, bytes, 1);
}

static SparkStatus SparkKvPageStoreReadExact(const SparkKvPageStore *store, uint64_t offset, void *payload, uint64_t bytes)
{
	return SparkKvPageStoreTransferExact(store, offset, payload, bytes, 0);
}

_Static_assert(SPARK_KV_PAGE_STORE_DIGEST_BYTES == SPARK_SHA256_DIGEST_BYTES,"a record digest has room for a SHA-256");

static void SparkKvPageStoreStripeRange(uint64_t bytes, uint32_t stripe, uint64_t *begin_out, uint64_t *length_out)
{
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

static void SparkKvPageStoreStripeRun(uint8_t *destination, const uint8_t *source, uint64_t bytes,
	uint32_t stripe, uint8_t digest[SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES])
{
	SparkCk128Context fast;
	uint64_t begin,length,offset,chunk;
	SparkKvPageStoreStripeRange(bytes,stripe,&begin,&length);
	SparkCk128Initialize(&fast);
	for (offset=0u; offset<length; offset+=chunk) {
		chunk = length - offset < SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES ?
			length - offset : SPARK_KV_PAGE_STORE_STRIPE_CHUNK_BYTES;
		if ( destination != 0 )
			memcpy(destination + begin + offset,source + begin + offset,(size_t)chunk);
		SparkCk128Update(&fast,source + begin + offset,(size_t)chunk);
	}
	SparkCk128Finalize(&fast,digest);
}

static void SparkKvPageStoreFinalizeStripes(
	const uint8_t stripe_digests[SPARK_KV_PAGE_STORE_STRIPE_COUNT][SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES],
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkCk128Context fast;
	memset(digest,0,SPARK_SHA256_DIGEST_BYTES);
	SparkCk128Initialize(&fast);
	SparkCk128Update(&fast,stripe_digests,
		sizeof(uint8_t) * SPARK_KV_PAGE_STORE_STRIPE_COUNT * SPARK_KV_PAGE_STORE_STRIPE_DIGEST_BYTES);
	SparkCk128Finalize(&fast,digest);
}

static void *SparkKvPageStoreStripeHelperMain(void *context)
{
	SparkKvPageStoreStripeHelper *arg = (SparkKvPageStoreStripeHelper *)context;
	SparkKvPageStoreWorker *worker = arg->worker;
	uint64_t seen = 0u;
	for (;;) {
		uint8_t *dst;
		const uint8_t *src;
		uint64_t bytes;
		(void)pthread_mutex_lock(&worker->pool_mutex);
		while ( worker->pool_stop == 0u && worker->pool_generation == seen )
			(void)pthread_cond_wait(&worker->pool_work,&worker->pool_mutex);
		if ( worker->pool_stop != 0u ) {
			(void)pthread_mutex_unlock(&worker->pool_mutex);
			break;
		}
		seen = worker->pool_generation;
		dst = worker->pool_dst;
		src = worker->pool_src;
		bytes = worker->pool_bytes;
		(void)pthread_mutex_unlock(&worker->pool_mutex);
		SparkKvPageStoreStripeRun(dst,src,bytes,arg->stripe, worker->pool_stripe_digests[arg->stripe]);
		(void)pthread_mutex_lock(&worker->pool_mutex);
		worker->pool_completed++;
		if ( worker->pool_completed == worker->pool_helper_count )
			(void)pthread_cond_signal(&worker->pool_done);
		(void)pthread_mutex_unlock(&worker->pool_mutex);
	}
	return(0);
}

static void SparkKvPageStorePoolEnsure(SparkKvPageStoreWorker *worker)
{
	uint32_t index;
	if ( worker->pool_sync_initialized != 0u ) return;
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
		if ( pthread_create(&worker->helpers[index],0,SparkKvPageStoreStripeHelperMain, &worker->helper_args[index]) != 0 )
			break;
		worker->pool_helper_count++;
	}
}

static void SparkKvPageStoreParallelCopyDigest(SparkKvPageStoreWorker *worker,
	uint8_t *destination, const uint8_t *source, uint64_t bytes, uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	uint32_t stripe;
	SparkKvPageStorePoolEnsure(worker);
	if ( worker->pool_helper_count == 0u ) {
		for (stripe=0u; stripe<SPARK_KV_PAGE_STORE_STRIPE_COUNT; stripe++)
			SparkKvPageStoreStripeRun(destination,source,bytes,stripe, worker->pool_stripe_digests[stripe]);
		SparkKvPageStoreFinalizeStripes(worker->pool_stripe_digests,digest);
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
	SparkKvPageStoreStripeRun(destination,source,bytes,0u,worker->pool_stripe_digests[0]);
	for (stripe=worker->pool_helper_count + 1u; stripe<SPARK_KV_PAGE_STORE_STRIPE_COUNT; stripe++)
		SparkKvPageStoreStripeRun(destination,source,bytes,stripe, worker->pool_stripe_digests[stripe]);
	(void)pthread_mutex_lock(&worker->pool_mutex);
	while ( worker->pool_completed < worker->pool_helper_count )
		(void)pthread_cond_wait(&worker->pool_done,&worker->pool_mutex);
	(void)pthread_mutex_unlock(&worker->pool_mutex);
	SparkKvPageStoreFinalizeStripes(worker->pool_stripe_digests,digest);
}

static void SparkKvPageStoreDigest(const SparkKvPageStore *store,const uint8_t *page,uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	SparkSha256Context context;
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u ) {
		if ( store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES && store->worker_state != 0 ) {
			SparkKvPageStoreParallelCopyDigest((SparkKvPageStoreWorker *)store->worker_state,
				0,page,store->page_bytes,digest);
			return;
		}
		{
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

static SparkStatus SparkKvPageStoreExecuteWrite(SparkKvPageStore *store, SparkKvPageStoreJob *job)
{
	SparkKvPageStoreWorker *worker;
	uint8_t *staging;
	uint64_t offset;
	SparkStatus status;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	offset = (uint64_t)job->backing_slot_index * store->page_bytes;
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u &&
		worker != 0 && worker->mapped_base != 0 && store->copy_function == 0 &&
		job->value_bytes == 0u && job->key_bytes == store->page_bytes ) {
		if ( job->key_device_address == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES )
			SparkKvPageStoreParallelCopyDigest(worker,worker->mapped_base + offset,
				(const uint8_t *)job->key_device_address,store->page_bytes,job->digest);
		else {
			memcpy(worker->mapped_base + offset,(const void *)job->key_device_address,(size_t)store->page_bytes);
			SparkKvPageStoreDigest(store,(const uint8_t *)job->key_device_address,job->digest);
		}
		return(SPARK_STATUS_OK);
	}
	staging = (uint8_t *)store->staging_address;
	status = SparkKvPageStoreCopy(store,job->direction, job->key_device_address,staging,job->key_bytes);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreCopy(store,job->direction,
			job->value_device_address,staging + job->key_bytes,job->value_bytes);
	if ( status == SPARK_STATUS_OK )
		SparkKvPageStoreDigest(store,staging,job->digest);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreWriteExact(store,offset, staging,store->page_bytes);
	SPARK_RETURN(status);
}

static SparkStatus SparkKvPageStoreExecuteRead(SparkKvPageStore *store, SparkKvPageStoreJob *job)
{
	SparkKvPageStoreWorker *worker;
	uint8_t *staging;
	uint64_t offset;
	SparkStatus status;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	offset = (uint64_t)job->backing_slot_index * store->page_bytes;
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u && worker != 0 && worker->mapped_base != 0 &&
		(job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER ||
		 (store->copy_function == 0 && job->value_bytes == 0u && job->key_bytes == store->page_bytes)) ) {
		uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
		if ( job->key_device_address == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( store->page_bytes >= SPARK_KV_PAGE_STORE_PARALLEL_MIN_BYTES )
			SparkKvPageStoreParallelCopyDigest(worker,(uint8_t *)job->key_device_address,
				worker->mapped_base + offset,store->page_bytes,digest);
		else {
			memcpy((void *)job->key_device_address,worker->mapped_base + offset,(size_t)store->page_bytes);
			SparkKvPageStoreDigest(store,(const uint8_t *)job->key_device_address,digest);
		}
		if ( memcmp(digest,job->digest,sizeof(digest)) != 0 ) {
			job->storage_failed = 1u;
			SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
		}
		return(SPARK_STATUS_OK);
	}
	staging = (uint8_t *)store->staging_address;
	status = SparkKvPageStoreReadExact(store,offset,staging, store->page_bytes);
	if ( status != SPARK_STATUS_OK ) {
		job->storage_failed = 1u;
		SPARK_RETURN(status);
	}
	{
		uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
		SparkKvPageStoreDigest(store,staging,digest);
		if ( memcmp(digest,job->digest,sizeof(digest)) != 0 ) {
			job->storage_failed = 1u;
			SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
		}
	}
	if ( status == SPARK_STATUS_OK && job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER ) {
		memcpy((void *)job->key_device_address,staging,store->page_bytes);
		return(SPARK_STATUS_OK);
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreCopy(store,job->direction, job->key_device_address,staging,job->key_bytes);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreCopy(store,job->direction,
			job->value_device_address,staging + job->key_bytes,job->value_bytes);
	SPARK_RETURN(status);
}

static SparkStatus SparkKvPageStoreExecuteJob(SparkKvPageStore *store, SparkKvPageStoreJob *job)
{
	if ( job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
		return(SparkKvPageStoreExecuteWrite(store,job));
	if ( job->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
		return(SparkKvPageStoreExecuteRead(store,job));
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static void SparkKvPageStorePushFreeBackingSlotLocked(SparkKvPageStoreWorker *worker, uint32_t backing_slot_index)
{
	worker->free_backing_next[backing_slot_index] = worker->free_backing_head;
	worker->free_backing_head = backing_slot_index;
}

static SparkKvPageStoreJob *SparkKvPageStoreAllocJobLocked(SparkKvPageStoreWorker *worker)
{
	uint32_t slot;
	if ( SparkSlotPoolAcquire(&worker->job_pool,&slot) == 0u ) return(0);
	return(&worker->jobs[slot]);
}

static void SparkKvPageStoreActivateJobLocked(SparkKvPageStoreWorker *worker, uint32_t job_index)
{
	SparkKvPageStoreJob *job = &worker->jobs[job_index];
	(void)SparkSlotSetRemove(&worker->queued_jobs,job_index);
	job->state = SPARK_KV_PAGE_STORE_JOB_ACTIVE;
	worker->active_job_count++;
}

static void SparkKvPageStoreCompleteJobLocked(SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job)
{
	uint32_t slot = (uint32_t)(job - worker->jobs);
	if ( job->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE && worker->active_job_count != 0u )
		worker->active_job_count--;
	else if ( job->state == SPARK_KV_PAGE_STORE_JOB_QUEUED )
		(void)SparkSlotSetRemove(&worker->queued_jobs,slot);
	job->state = SPARK_KV_PAGE_STORE_JOB_COMPLETE;
}

static void SparkKvPageStoreFreeJobLocked(SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job)
{
	uint32_t slot = (uint32_t)(job - worker->jobs);
	if ( job->state == SPARK_KV_PAGE_STORE_JOB_QUEUED )
		(void)SparkSlotSetRemove(&worker->queued_jobs,slot);
	else if ( job->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE && worker->active_job_count != 0u )
		worker->active_job_count--;
	memset(job,0,sizeof(*job));
	(void)SparkSlotPoolRelease(&worker->job_pool,slot);
}

static uint32_t SparkKvPageStoreFindQueuedJob(SparkKvPageStoreWorker *worker)
{
	uint32_t job_index;
	job_index = SparkSlotSetNextWrap(&worker->queued_jobs,worker->next_job_index);
	return(job_index != SPARK_SLOT_POOL_NONE ? job_index : worker->store->transfer_capacity);
}

static SparkStatus SparkKvPageStoreReleaseBackingSlotLocked(SparkKvPageStoreWorker *worker,
	uint32_t logical_page_index, uint32_t backing_slot_index)
{
	SparkKvPageStore *store;
	store = worker->store;
	if ( logical_page_index >= store->logical_page_capacity || backing_slot_index >= worker->backing_slot_capacity ||
		worker->backing_slots_by_logical_page[logical_page_index] != backing_slot_index ||
		worker->logical_pages_by_backing_slot[backing_slot_index] != logical_page_index || store->backing_page_count == 0u )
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
		(void)SparkSlotSetAdd(&worker->reclaim_pending_slots,backing_slot_index);
		(void)pthread_cond_broadcast(&worker->condition);
		return(SPARK_STATUS_OK);
	}
#endif
	SparkKvPageStorePushFreeBackingSlotLocked(worker,backing_slot_index);
	return(SPARK_STATUS_OK);
}

static void SparkKvPageStoreForgetWriteFailureLocked(SparkKvPageStore *store, uint32_t logical_page_index)
{
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED ) return;
	store->valid_pages[logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_INVALID;
	store->generations[logical_page_index] = 0u;
}

static uint32_t SparkKvPageStoreFindFreeBackingSlotLocked(SparkKvPageStoreWorker *worker, uint32_t *reclaiming_out)
{
	uint32_t slot;
	*reclaiming_out = worker->reclaiming_slot_count != 0u ? 1u : 0u;
	if ( worker->free_backing_head != SPARK_SLOT_POOL_NONE ) {
		slot = worker->free_backing_head;
		worker->free_backing_head = worker->free_backing_next[slot];
		worker->free_backing_next[slot] = SPARK_SLOT_POOL_NONE;
		return(slot);
	}
	slot = SparkSlotSetNext(&worker->reclaim_pending_slots,0u);
	if ( slot != SPARK_SLOT_POOL_NONE ) {
		(void)SparkSlotSetRemove(&worker->reclaim_pending_slots,slot);
		worker->slot_reclaim_pending[slot] = 0u;
		return(slot);
	}
	return(SPARK_KV_CACHE_NO_BLOCK);
}

static uint32_t SparkKvPageStoreFindReclaimSlot(const SparkKvPageStoreWorker *worker)
{
	uint32_t slot;
	slot = SparkSlotSetNext(&worker->reclaim_pending_slots,0u);
	return(slot != SPARK_SLOT_POOL_NONE ? slot : worker->backing_slot_capacity);
}

static void SparkKvPageStoreRecordJob(SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job, SparkStatus status)
{
	SparkKvPageStore *store;
	store = worker->store;
	job->terminal_status = status;
	if ( job->superseded != 0u && job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST ) {
		if ( job->reserves_backing_page != 0u )
			(void)SparkKvPageStoreReleaseBackingSlotLocked(worker, job->logical_page_index,job->backing_slot_index);
		job->terminal_status = SPARK_STATUS_NOT_FOUND;
	} else if ( job->superseded != 0u && job->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE ) {
		uint32_t index,still_reading = 0u;
		for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u)) {
			const SparkKvPageStoreJob *other = &worker->jobs[index];
			if ( other != job && (other->state == SPARK_KV_PAGE_STORE_JOB_QUEUED || other->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE) &&
				other->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE && other->logical_page_index == job->logical_page_index &&
				other->backing_slot_index == job->backing_slot_index ) {
				still_reading = 1u;
				break;
			}
		}
		if ( still_reading == 0u && job->logical_page_index < store->logical_page_capacity &&
			worker->backing_slots_by_logical_page[job->logical_page_index] == job->backing_slot_index )
			(void)SparkKvPageStoreReleaseBackingSlotLocked(worker,job->logical_page_index,job->backing_slot_index);
		job->terminal_status = SPARK_STATUS_NOT_FOUND;
	} else if ( status == SPARK_STATUS_OK && job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST ) {
		memcpy(worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,job->digest,SPARK_SHA256_DIGEST_BYTES);
		store->generations[job->logical_page_index] = job->generation;
		store->valid_pages[job->logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_VALID;
		store->write_count++;
		store->write_bytes += store->page_bytes;
	} else if ( job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST && job->reserves_backing_page != 0u ) {
		(void)SparkKvPageStoreReleaseBackingSlotLocked(worker, job->logical_page_index,job->backing_slot_index);
		store->valid_pages[job->logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED;
		store->generations[job->logical_page_index] = job->generation;
	} else if ( status == SPARK_STATUS_OK ) {
		store->read_count++;
		store->read_bytes += store->page_bytes;
	} else if ( job->storage_failed != 0u ) {
		if ( status == SPARK_STATUS_HASH_MISMATCH )
			store->read_digest_mismatch_count++;
		else
			store->read_error_count++;
		fprintf(stderr,"kv page store: logical page %u slot %u %s; the page is dropped and its prefix recomputed\n",
			job->logical_page_index,job->backing_slot_index,status == SPARK_STATUS_HASH_MISMATCH ? "failed its digest" : "could not be read");
		if ( job->logical_page_index < store->logical_page_capacity &&
			worker->backing_slots_by_logical_page[job->logical_page_index] == job->backing_slot_index )
			(void)SparkKvPageStoreReleaseBackingSlotLocked(worker,job->logical_page_index,job->backing_slot_index);
		job->terminal_status = SPARK_STATUS_NOT_FOUND;
	}
	SparkKvPageStoreCompleteJobLocked(worker,job);
}

static void *SparkKvPageStoreWorkerMain(void *context)
{
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t job_index,reclaim_slot;
	worker = (SparkKvPageStoreWorker *)context;
	for (;;) {
		(void)pthread_mutex_lock(&worker->mutex);
		job_index = SparkKvPageStoreFindQueuedJob(worker);
		reclaim_slot = job_index == worker->store->transfer_capacity ?
			SparkKvPageStoreFindReclaimSlot(worker) : worker->backing_slot_capacity;
		while ( worker->stop == 0u && job_index == worker->store->transfer_capacity &&
			reclaim_slot == worker->backing_slot_capacity ) {
			(void)pthread_cond_wait(&worker->condition,&worker->mutex);
			job_index = SparkKvPageStoreFindQueuedJob(worker);
			reclaim_slot = job_index == worker->store->transfer_capacity ?
				SparkKvPageStoreFindReclaimSlot(worker) : worker->backing_slot_capacity;
		}
		if ( worker->stop != 0u ) {
			(void)pthread_mutex_unlock(&worker->mutex);
			break;
		}
		if ( job_index == worker->store->transfer_capacity ) {
			(void)SparkSlotSetRemove(&worker->reclaim_pending_slots,reclaim_slot);
			worker->slot_reclaim_pending[reclaim_slot] = 2u;
			worker->reclaiming_slot_count++;
			(void)pthread_mutex_unlock(&worker->mutex);
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
			(void)fallocate(worker->store->file_descriptor,FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
				(off_t)((uint64_t)reclaim_slot * worker->store->page_bytes),(off_t)worker->store->page_bytes);
#endif
			(void)pthread_mutex_lock(&worker->mutex);
			worker->slot_reclaim_pending[reclaim_slot] = 0u;
			worker->reclaiming_slot_count--;
			SparkKvPageStorePushFreeBackingSlotLocked(worker,reclaim_slot);
			(void)pthread_cond_broadcast(&worker->condition);
			(void)pthread_mutex_unlock(&worker->mutex);
			continue;
		}
		job = &worker->jobs[job_index];
		SparkKvPageStoreActivateJobLocked(worker,job_index);
		worker->next_job_index = (job_index + 1u) % worker->store->transfer_capacity;
		(void)pthread_mutex_unlock(&worker->mutex);
		status = SparkKvPageStoreExecuteJob(worker->store,job);
		(void)pthread_mutex_lock(&worker->mutex);
		SparkKvPageStoreRecordJob(worker,job,status);
		(void)pthread_cond_broadcast(&worker->condition);
		(void)pthread_mutex_unlock(&worker->mutex);
	}
	return(0);
}

static void SparkKvPageStoreWorkerDestroy(SparkKvPageStore *store)
{
	SparkKvPageStoreWorker *worker;
	uint32_t index;
	worker = store != 0 ? (SparkKvPageStoreWorker *)store->worker_state : 0;
	if ( worker == 0 ) return;
	if ( worker->thread_started != 0u ) {
		(void)pthread_mutex_lock(&worker->mutex);
		worker->stop = 1u;
		(void)pthread_cond_broadcast(&worker->condition);
		(void)pthread_mutex_unlock(&worker->mutex);
		(void)pthread_join(worker->thread,0);
	}
	if ( worker->pool_sync_initialized != 0u ) {
		if ( worker->pool_helper_count != 0u ) {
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
	if ( worker->mapped_base != 0 )
		(void)munmap(worker->mapped_base,(size_t)worker->mapped_bytes);
	if ( worker->condition_initialized != 0u )
		(void)pthread_cond_destroy(&worker->condition);
	if ( worker->mutex_initialized != 0u )
		(void)pthread_mutex_destroy(&worker->mutex);
	free(worker->jobs);
	free(worker->job_next_free);
	free(worker->job_active_words);
	free(worker->queued_job_words);
	free(worker->free_backing_next);
	free(worker->reclaim_pending_words);
	free(worker->slot_digests);
	free(worker->slot_reclaim_pending);
	free(worker->logical_pages_by_backing_slot);
	free(worker->backing_slots_by_logical_page);
	free(worker);
	store->worker_state = 0;
}

static SparkStatus SparkKvPageStoreWorkerInitialize(SparkKvPageStore *store)
{
	SparkKvPageStoreWorker *worker;
	uint64_t backing_slot_capacity;
	uint32_t index,job_words,backing_words;
	worker = (SparkKvPageStoreWorker *)calloc(1u,sizeof(*worker));
	if ( worker == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	store->worker_state = worker;
	worker->store = store;
	worker->jobs = (SparkKvPageStoreJob *)calloc(store->transfer_capacity, sizeof(worker->jobs[0]));
	job_words = SPARK_SLOT_POOL_WORDS(store->transfer_capacity);
	worker->job_next_free = (uint32_t *)malloc((size_t)store->transfer_capacity * sizeof(uint32_t));
	worker->job_active_words = (uint64_t *)calloc(job_words,sizeof(uint64_t));
	worker->queued_job_words = (uint64_t *)calloc(job_words,sizeof(uint64_t));
	backing_slot_capacity = store->maximum_backing_bytes / store->page_bytes;
	if ( backing_slot_capacity > store->logical_page_capacity )
		backing_slot_capacity = store->logical_page_capacity;
	worker->backing_slot_capacity = (uint32_t)backing_slot_capacity;
	backing_words = SPARK_SLOT_POOL_WORDS(worker->backing_slot_capacity);
	worker->free_backing_next = (uint32_t *)malloc((size_t)(worker->backing_slot_capacity != 0u ? worker->backing_slot_capacity : 1u) * sizeof(uint32_t));
	worker->reclaim_pending_words = (uint64_t *)calloc(backing_words != 0u ? backing_words : 1u,sizeof(uint64_t));
	worker->backing_slots_by_logical_page = (uint32_t *)malloc((uint64_t)store->logical_page_capacity * sizeof(uint32_t));
	worker->logical_pages_by_backing_slot = (uint32_t *)malloc((uint64_t)worker->backing_slot_capacity * sizeof(uint32_t));
	worker->slot_digests = (uint8_t *)calloc(worker->backing_slot_capacity,SPARK_SHA256_DIGEST_BYTES);
	worker->slot_reclaim_pending = (uint8_t *)calloc(worker->backing_slot_capacity,sizeof(uint8_t));
	if ( worker->jobs == 0 || worker->job_next_free == 0 || worker->job_active_words == 0 ||
		worker->queued_job_words == 0 || worker->free_backing_next == 0 || worker->reclaim_pending_words == 0 ||
		worker->backing_slots_by_logical_page == 0 ||
		worker->logical_pages_by_backing_slot == 0 || worker->slot_digests == 0 || worker->slot_reclaim_pending == 0 ||
		pthread_mutex_init(&worker->mutex,0) != 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkSlotPoolInit(&worker->job_pool,store->transfer_capacity,worker->job_next_free,worker->job_active_words);
	SparkSlotSetInit(&worker->queued_jobs,store->transfer_capacity,worker->queued_job_words);
	SparkSlotSetInit(&worker->reclaim_pending_slots,worker->backing_slot_capacity,worker->reclaim_pending_words);
	if ( worker->backing_slot_capacity == 0u ) {
		worker->free_backing_head = SPARK_SLOT_POOL_NONE;
	} else {
		for (index = 0u; (index + 1u) < worker->backing_slot_capacity; index++)
			worker->free_backing_next[index] = index + 1u;
		worker->free_backing_next[worker->backing_slot_capacity - 1u] = SPARK_SLOT_POOL_NONE;
		worker->free_backing_head = 0u;
	}
	memset(worker->backing_slots_by_logical_page,0xff, (uint64_t)store->logical_page_capacity * sizeof(uint32_t));
	memset(worker->logical_pages_by_backing_slot,0xff, (uint64_t)worker->backing_slot_capacity * sizeof(uint32_t));
	if ( (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) != 0u ) {
		uint64_t mapped_bytes = backing_slot_capacity * store->page_bytes;
		if ( mapped_bytes != 0u && mapped_bytes <= SIZE_MAX ) {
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
	if ( pthread_create(&worker->thread,0,SparkKvPageStoreWorkerMain,worker) != 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->thread_started = 1u;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkKvPageStoreInitialize(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration)
{
	SparkStatus status;
	if ( store == 0 || SparkKvPageStoreConfigurationIsValid(configuration) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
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
	status = store->generations != 0 && store->valid_pages != 0 ? SparkKvPageStoreOpen(store,configuration) :
		SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreWorkerInitialize(store);
	if ( status != SPARK_STATUS_OK )
		SparkKvPageStoreDestroy(store);
	SPARK_RETURN(status);
}

void SparkKvPageStoreDestroy(SparkKvPageStore *store)
{
	if ( store == 0 ) return;
	SparkKvPageStoreWorkerDestroy(store);
	if ( store->file_descriptor >= 0 )
		(void)close(store->file_descriptor);
	free(store->valid_pages);
	free(store->generations);
	memset(store,0,sizeof(*store));
	store->file_descriptor = -1;
}

SparkStatus SparkKvPageStoreWaitForTransfers(SparkKvPageStore *store)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_OK;
	if ( SparkKvPageStoreIsValid(store) == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	while ( SparkSlotSetCount(&worker->queued_jobs) != 0u || worker->active_job_count != 0u ||
		worker->reclaiming_slot_count != 0u ) {
		if ( pthread_cond_wait(&worker->condition,&worker->mutex) != 0 ) {
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

static SparkKvPageStoreJob *SparkKvPageStoreFindJob(SparkKvPageStoreWorker *worker,
	uint32_t direction, uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreJob *job;
	uint32_t index;
	for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u)) {
		job = &worker->jobs[index];
		if ( job->state != SPARK_KV_PAGE_STORE_JOB_FREE && job->direction == direction &&
			job->logical_page_index == logical_page_index && job->generation == generation )
			return(job);
	}
	return(0);
}

static void SparkKvPageStoreQueueJob(SparkKvPageStoreWorker *worker, SparkKvPageStoreJob *job)
{
	uint32_t slot = (uint32_t)(job - worker->jobs);
	job->state = SPARK_KV_PAGE_STORE_JOB_QUEUED;
	job->terminal_status = SPARK_STATUS_BUSY;
	(void)SparkSlotSetAdd(&worker->queued_jobs,slot);
	(void)pthread_cond_broadcast(&worker->condition);
}

SparkStatus SparkKvPageStoreWriteback(void *context, uint32_t logical_page_index, uint32_t physical_page_index,
	uint64_t generation, uintptr_t key_device_address, uint64_t key_bytes, uintptr_t value_device_address,
	uint64_t value_bytes)
{
	SparkKvPageStore *store;
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	store = (SparkKvPageStore *)context;
	if ( SparkKvPageStoreIsValid(store) == 0u ||
		logical_page_index >= store->logical_page_capacity || generation == 0u || key_bytes > store->page_bytes ||
		value_bytes != store->page_bytes - key_bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	job = SparkKvPageStoreFindJob(worker, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,logical_page_index,generation);
	if ( job != 0 && job->superseded != 0u && job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE ) {
		SparkKvPageStoreFreeJobLocked(worker,job);
		job = 0;
	}
	if ( job != 0 ) {
		status = job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE ? job->terminal_status : SPARK_STATUS_BUSY;
		if ( job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE ) {
			SparkKvPageStoreFreeJobLocked(worker,job);
			SparkKvPageStoreForgetWriteFailureLocked(store,logical_page_index);
		}
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_RETURN(status);
	}
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED ) {
		status = store->generations[logical_page_index] == generation ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
		SparkKvPageStoreForgetWriteFailureLocked(store,logical_page_index);
		if ( status != SPARK_STATUS_OK ) {
			(void)pthread_mutex_unlock(&worker->mutex);
			SPARK_FAIL(status);
		}
	}
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID ) {
		status = store->generations[logical_page_index] == generation &&
			worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK ? SPARK_STATUS_OK :
				SPARK_STATUS_INVALID_ARGUMENT;
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_RETURN(status);
	}
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_RESERVED ) {
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	job = SparkKvPageStoreAllocJobLocked(worker);
	if ( job == 0 ) {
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
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_INVALID ) {
		uint32_t reclaiming = 0u;
		job->backing_slot_index = SparkKvPageStoreFindFreeBackingSlotLocked(worker,&reclaiming);
		if ( job->backing_slot_index == SPARK_KV_CACHE_NO_BLOCK ) {
			SparkKvPageStoreFreeJobLocked(worker,job);
			(void)pthread_mutex_unlock(&worker->mutex);
			return(reclaiming != 0u ? SPARK_STATUS_BUSY : SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		job->reserves_backing_page = 1u;
		worker->backing_slots_by_logical_page[logical_page_index] = job->backing_slot_index;
		worker->logical_pages_by_backing_slot[job->backing_slot_index] = logical_page_index;
		store->valid_pages[logical_page_index] = SPARK_KV_PAGE_STORE_PAGE_RESERVED;
		store->backing_page_count++;
	}
	if ( store->write_meter != 0 && (store->flags & SPARK_KV_PAGE_STORE_FLAG_MEMORY) == 0u )
		SparkKvWriteMeterRecord(store->write_meter,store->page_bytes,SparkMonotonicNs());
	SparkKvPageStoreQueueJob(worker,job);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

static SparkStatus SparkKvPageStoreReadbackLocked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index,uint64_t generation,uintptr_t destination)
{
	SparkKvPageStore *store = worker->store;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	job = SparkKvPageStoreFindJob(worker,SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,generation);
	if ( job != 0 ) {
		if ( job->read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER || job->key_device_address != destination || job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE )
			SPARK_FAIL(SPARK_STATUS_BUSY);
		status = job->terminal_status;
		SparkKvPageStoreFreeJobLocked(worker,job);
		SPARK_RETURN(status);
	}
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID || store->generations[logical_page_index] != generation || worker->backing_slots_by_logical_page[logical_page_index] == SPARK_KV_CACHE_NO_BLOCK )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	job = SparkKvPageStoreAllocJobLocked(worker);
	if ( job == 0 ) SPARK_FAIL(SPARK_STATUS_BUSY);
	job->direction = SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE;
	job->read_kind = SPARK_KV_PAGE_STORE_READ_BUFFER;
	job->logical_page_index = logical_page_index;
	job->generation = generation;
	job->key_device_address = destination;
	job->key_bytes = store->page_bytes;
	job->backing_slot_index = worker->backing_slots_by_logical_page[logical_page_index];
	memcpy(job->digest,worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,SPARK_SHA256_DIGEST_BYTES);
	SparkKvPageStoreQueueJob(worker,job);
	SPARK_FAIL(SPARK_STATUS_BUSY);
}

SparkStatus SparkKvPageStoreRecordDigest(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation,uint8_t digest[SPARK_KV_PAGE_STORE_DIGEST_BYTES])
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t slot;
	if ( SparkKvPageStoreIsValid(store) == 0u || logical_page_index >= store->logical_page_capacity || generation == 0u || digest == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	slot = worker->backing_slots_by_logical_page[logical_page_index];
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID || store->generations[logical_page_index] != generation || slot == SPARK_KV_CACHE_NO_BLOCK )
		status = SPARK_STATUS_NOT_FOUND;
	else if ( SparkKvPageStoreFindJob(worker,SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,logical_page_index,generation) != 0 )
		status = SPARK_STATUS_BUSY;
	else
		memcpy(digest,worker->slot_digests + (uint64_t)slot * SPARK_SHA256_DIGEST_BYTES,SPARK_KV_PAGE_STORE_DIGEST_BYTES);
	(void)pthread_mutex_unlock(&worker->mutex);
	return(status);
}

SparkStatus SparkKvPageStoreReadback(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation,uintptr_t destination,uint64_t bytes)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	if ( SparkKvPageStoreIsValid(store) == 0u || logical_page_index >= store->logical_page_capacity || generation == 0u || destination == 0u || bytes != store->page_bytes || bytes > UINTPTR_MAX - destination )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SparkKvPageStoreReadbackLocked(worker,logical_page_index,generation,destination);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

static void SparkKvPageStoreBuildCompletedPlan(const SparkKvPageStoreJob *job, SparkKvCachePrefetchPlan *plan)
{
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

static SparkStatus SparkKvPageStoreFinishPrefetch(SparkKvPageStore *store,
	SparkKvCacheArena *arena, uint32_t logical_page_index, uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job,completed;
	SparkKvCachePrefetchPlan plan;
	SparkStatus status;
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	job = SparkKvPageStoreFindJob(worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,generation);
	if ( job == 0 || job->read_kind != SPARK_KV_PAGE_STORE_READ_ARENA || job->state != SPARK_KV_PAGE_STORE_JOB_COMPLETE ) {
		status = job == 0 ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_BUSY;
		(void)pthread_mutex_unlock(&worker->mutex);
		SPARK_RETURN(status);
	}
	completed = *job;
	SparkKvPageStoreFreeJobLocked(worker,job);
	(void)pthread_mutex_unlock(&worker->mutex);
	SparkKvPageStoreBuildCompletedPlan(&completed,&plan);
	status = completed.terminal_status;
	if ( status == SPARK_STATUS_OK )
		status = SparkKvCacheArenaMarkPrefetchPlanResident(arena,&plan);
	if ( status != SPARK_STATUS_OK )
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena,&plan);
	SPARK_RETURN(status);
}

static SparkStatus SparkKvPageStoreStartPrefetch(SparkKvPageStore *store,
	SparkKvCacheArena *arena, uint32_t logical_page_index)
{
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job = 0;
	SparkKvCachePrefetchPlan plan;
	SparkStatus status,result = SPARK_STATUS_BUSY;
	status = SparkKvCacheArenaBuildPrefetchPlan(arena,&logical_page_index,1u, 1u,&plan);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( plan.prefetch_block_count != 1u ) {
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena,&plan);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( arena->key_block_stride_bytes > store->page_bytes ||
		arena->value_block_stride_bytes > store->page_bytes - arena->key_block_stride_bytes ) {
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena,&plan);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) {
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena,&plan);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != plan.blocks[0u].generation ||
		worker->backing_slots_by_logical_page[logical_page_index] == SPARK_KV_CACHE_NO_BLOCK )
		result = SPARK_STATUS_NOT_FOUND;
	else if ( SparkKvPageStoreFindJob(worker,SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,plan.blocks[0u].generation) == 0 )
		job = SparkKvPageStoreAllocJobLocked(worker);
	if ( job != 0 ) {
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
		memcpy(job->digest,worker->slot_digests + (uint64_t)job->backing_slot_index * SPARK_SHA256_DIGEST_BYTES,SPARK_SHA256_DIGEST_BYTES);
		job->prefetch_block = plan.blocks[0u];
		SparkKvPageStoreQueueJob(worker,job);
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	if ( job == 0 )
		(void)SparkKvCacheArenaCancelPrefetchPlan(arena,&plan);
	SPARK_FAIL(result);
}

SparkStatus SparkKvPageStoreProgress(SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t maximum_job_count)
{
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob completed,*job;
	SparkKvCachePrefetchPlan plan;
	SparkStatus result,status;
	uint32_t completed_count,index;
	if ( SparkKvPageStoreIsValid(store) == 0u || arena == 0 || maximum_job_count == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	result = SPARK_STATUS_OK;
	completed_count = 0u;
	while ( completed_count < maximum_job_count ) {
		if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		job = 0;
		for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u))
			if ( worker->jobs[index].state ==
				SPARK_KV_PAGE_STORE_JOB_COMPLETE && worker->jobs[index].read_kind != SPARK_KV_PAGE_STORE_READ_BUFFER ) {
				job = &worker->jobs[index];
				break;
			}
		if ( job != 0 ) {
			completed = *job;
			SparkKvPageStoreFreeJobLocked(worker,job);
		}
		(void)pthread_mutex_unlock(&worker->mutex);
		if ( job == 0 ) break;
		completed_count++;
		status = completed.terminal_status;
		if ( completed.direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE ) {
			SparkKvPageStoreBuildCompletedPlan(&completed,&plan);
			if ( status == SPARK_STATUS_OK )
				status = SparkKvCacheArenaMarkPrefetchPlanResident(arena,&plan);
			if ( status != SPARK_STATUS_OK )
				(void)SparkKvCacheArenaCancelPrefetchPlan(arena,&plan);
		}
		if ( result == SPARK_STATUS_OK && status != SPARK_STATUS_OK &&
			completed.direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
			result = status;
	}
	return(result);
}

static SparkStatus SparkKvPageStoreCanInvalidateLocked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index,uint64_t generation)
{
	SparkKvPageStore *store = worker->store;
	SparkKvPageStoreJob *job;
	uint32_t backing_slot_index,index;
	for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u)) {
		job = &worker->jobs[index];
		if ( job->state != SPARK_KV_PAGE_STORE_JOB_FREE && job->logical_page_index == logical_page_index &&
			!(job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE && job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST) )
			SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_INVALID ||
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED )
		return(worker->backing_slots_by_logical_page[logical_page_index] == SPARK_KV_CACHE_NO_BLOCK ? SPARK_STATUS_OK :
			SPARK_STATUS_INTERNAL_ERROR);
	if ( store->valid_pages[logical_page_index] != SPARK_KV_PAGE_STORE_PAGE_VALID ||
		store->generations[logical_page_index] != generation )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	backing_slot_index = worker->backing_slots_by_logical_page[logical_page_index];
	if ( backing_slot_index >= worker->backing_slot_capacity || worker->logical_pages_by_backing_slot[backing_slot_index] != logical_page_index || store->backing_page_count == 0u )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return(SPARK_STATUS_OK);
}

static void SparkKvPageStoreFreeCompletedWritesLocked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index)
{
	SparkKvPageStoreJob *job;
	uint32_t index;
	for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u)) {
		job = &worker->jobs[index];
		if ( job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE &&
			job->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST && job->logical_page_index == logical_page_index )
			SparkKvPageStoreFreeJobLocked(worker,job);
	}
}

static SparkStatus SparkKvPageStoreInvalidateLocked(SparkKvPageStoreWorker *worker,uint32_t logical_page_index)
{
	SparkKvPageStoreFreeCompletedWritesLocked(worker,logical_page_index);
	SparkKvPageStoreForgetWriteFailureLocked(worker->store,logical_page_index);
	if ( worker->store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_INVALID )
		return(SPARK_STATUS_OK);
	return(SparkKvPageStoreReleaseBackingSlotLocked(worker,logical_page_index,worker->backing_slots_by_logical_page[logical_page_index]));
}

SparkStatus SparkKvPageStoreValidateRecord(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	if ( SparkKvPageStoreIsValid(store) == 0u || generation == 0u || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SPARK_STATUS_NOT_FOUND;
	if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_RESERVED )
		status = SPARK_STATUS_BUSY;
	else if ( store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID && store->generations[logical_page_index] == generation )
		status = worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStoreInvalidate(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	if ( SparkKvPageStoreIsValid(store) == 0u || generation == 0u || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SparkKvPageStoreCanInvalidateLocked(worker,logical_page_index,generation);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreInvalidateLocked(worker,logical_page_index);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStoreRekey(SparkKvPageStore *store,uint32_t from_page,uint64_t from_generation,uint32_t to_page,uint64_t to_generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status = SPARK_STATUS_NOT_FOUND;
	uint32_t index,slot;
	if ( SparkKvPageStoreIsValid(store) == 0u || from_generation == 0u || to_generation == 0u || from_page == to_page ||
		from_page >= store->logical_page_capacity || to_page >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u))
		if ( worker->jobs[index].state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			(worker->jobs[index].logical_page_index == from_page || worker->jobs[index].logical_page_index == to_page) ) {
			status = SPARK_STATUS_BUSY;
			break;
		}
	slot = worker->backing_slots_by_logical_page[from_page];
	if ( status == SPARK_STATUS_NOT_FOUND && store->valid_pages[from_page] == SPARK_KV_PAGE_STORE_PAGE_VALID && store->generations[from_page] == from_generation &&
		slot < worker->backing_slot_capacity && worker->logical_pages_by_backing_slot[slot] == from_page &&
		store->valid_pages[to_page] == SPARK_KV_PAGE_STORE_PAGE_INVALID && worker->backing_slots_by_logical_page[to_page] == SPARK_KV_CACHE_NO_BLOCK ) {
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

SparkStatus SparkKvPageStoreInvalidatePair(SparkKvPageStore *first,SparkKvPageStore *second,uint32_t logical_page_index,uint64_t generation)
{
	SparkKvPageStoreWorker *left,*right;
	SparkKvPageStore *swap;
	SparkStatus status;
	if ( first == second || SparkKvPageStoreIsValid(first) == 0u || SparkKvPageStoreIsValid(second) == 0u || generation == 0u || logical_page_index >= first->logical_page_capacity || logical_page_index >= second->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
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
	status = SparkKvPageStoreCanInvalidateLocked(left,logical_page_index,generation);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreCanInvalidateLocked(right,logical_page_index,generation);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreInvalidateLocked(left,logical_page_index);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageStoreInvalidateLocked(right,logical_page_index);
	(void)pthread_mutex_unlock(&right->mutex);
	(void)pthread_mutex_unlock(&left->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStorePrefetch(SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t logical_page_index)
{
	SparkKvCacheBlockView view;
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t backing_valid;
	if ( SparkKvPageStoreIsValid(store) == 0u || arena == 0 || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvCacheArenaResolveBlock(arena,logical_page_index,&view);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( (view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u ) return(SPARK_STATUS_OK);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	backing_valid = (view.flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u &&
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == view.generation &&
		worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK ? 1u : 0u;
	job = SparkKvPageStoreFindJob(worker, SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE,logical_page_index,view.generation);
	(void)pthread_mutex_unlock(&worker->mutex);
	if ( backing_valid == 0u ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( job != 0 ) return(SparkKvPageStoreFinishPrefetch(store,arena,logical_page_index, view.generation));
	return(SparkKvPageStoreStartPrefetch(store,arena,logical_page_index));
}

SparkStatus SparkKvPageStoreSupersede(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkKvPageStoreJob *job;
	SparkStatus status;
	uint32_t active,index,cancelled = 0u;
	if ( SparkKvPageStoreIsValid(store) == 0u || generation == 0u || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SPARK_STATUS_OK;
	job = SparkKvPageStoreFindJob(worker,SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST,logical_page_index,generation);
	active = 0u;
	if ( job != 0 && job->state == SPARK_KV_PAGE_STORE_JOB_QUEUED ) {
		if ( job->reserves_backing_page != 0u )
			status = SparkKvPageStoreReleaseBackingSlotLocked(worker,logical_page_index,job->backing_slot_index);
		SparkKvPageStoreFreeJobLocked(worker,job);
		cancelled = 1u;
	} else if ( job != 0 && job->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE ) {
		job->superseded = 1u;
		active = 1u;
	} else if ( job != 0 )
		SparkKvPageStoreFreeJobLocked(worker,job);
	for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u)) {
		SparkKvPageStoreJob *read_job = &worker->jobs[index];
		if ( read_job->direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE || read_job->logical_page_index != logical_page_index || read_job->generation != generation ) { continue; }
		if ( read_job->state == SPARK_KV_PAGE_STORE_JOB_QUEUED || (read_job->state == SPARK_KV_PAGE_STORE_JOB_COMPLETE && read_job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER) ) {
			if ( read_job->read_kind == SPARK_KV_PAGE_STORE_READ_BUFFER ) { SparkKvPageStoreFreeJobLocked(worker,read_job); }
			else { read_job->terminal_status = SPARK_STATUS_NOT_FOUND; SparkKvPageStoreCompleteJobLocked(worker,read_job); }
			cancelled = 1u;
		} else if ( read_job->state == SPARK_KV_PAGE_STORE_JOB_ACTIVE ) { read_job->superseded = 1u; active = 1u; }
	}
	if ( cancelled != 0u )
		(void)pthread_cond_broadcast(&worker->condition);
	if ( status == SPARK_STATUS_OK && active == 0u &&
		store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == generation &&
		worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK )
		status = SparkKvPageStoreReleaseBackingSlotLocked(worker,logical_page_index,worker->backing_slots_by_logical_page[logical_page_index]);
	else if ( status == SPARK_STATUS_OK && active == 0u && store->generations[logical_page_index] == generation )
		SparkKvPageStoreForgetWriteFailureLocked(store,logical_page_index);
	(void)pthread_mutex_unlock(&worker->mutex);
	SPARK_RETURN(status);
}

SparkStatus SparkKvPageStoreReleaseIdle(SparkKvPageStore *store,uint32_t logical_page_index,uint64_t generation)
{
	SparkKvPageStoreWorker *worker;
	SparkStatus status;
	uint32_t index;
	if ( SparkKvPageStoreIsValid(store) == 0u || generation == 0u || logical_page_index >= store->logical_page_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SPARK_STATUS_NOT_FOUND;
	for (index=SparkSlotPoolNextActive(&worker->job_pool,0u); index!=SPARK_SLOT_POOL_NONE; index=SparkSlotPoolNextActive(&worker->job_pool,index + 1u))
		if ( worker->jobs[index].state != SPARK_KV_PAGE_STORE_JOB_FREE &&
			worker->jobs[index].logical_page_index == logical_page_index ) {
			status = SPARK_STATUS_BUSY;
			break;
		}
	if ( status == SPARK_STATUS_NOT_FOUND && store->valid_pages[logical_page_index] == SPARK_KV_PAGE_STORE_PAGE_VALID &&
		store->generations[logical_page_index] == generation &&
		worker->backing_slots_by_logical_page[logical_page_index] != SPARK_KV_CACHE_NO_BLOCK )
		status = SparkKvPageStoreReleaseBackingSlotLocked(worker,logical_page_index,worker->backing_slots_by_logical_page[logical_page_index]);
	(void)pthread_mutex_unlock(&worker->mutex);
	return(status);
}

SparkStatus SparkKvPageStoreSample(const SparkKvPageStore *store,SparkKvPageStore *sample)
{
	SparkKvPageStoreWorker *worker;
	if ( SparkKvPageStoreIsValid(store) == 0u || sample == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	*sample = *store;
	(void)pthread_mutex_unlock(&worker->mutex);
	sample->worker_state = 0;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkKvPageStoreListValidPages(const SparkKvPageStore *store,uint32_t limit,uint32_t *stack_pages,uint32_t stack_capacity,uint32_t **pages_out,uint32_t *count_out)
{
	SparkKvPageStoreWorker *worker;
	uint32_t *pages = stack_pages,capacity = stack_capacity,count = 0u,page,end;
	if ( pages_out == 0 || count_out == 0 || (stack_capacity != 0u && stack_pages == 0) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*pages_out = stack_pages; *count_out = 0u;
	if ( SparkKvPageStoreIsValid(store) == 0u ) { SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( store->valid_pages == 0 ) { return(SPARK_STATUS_OK); }
	worker = (SparkKvPageStoreWorker *)store->worker_state;
	if ( limit > store->logical_page_capacity ) limit = store->logical_page_capacity;
	if ( pthread_mutex_lock(&worker->mutex) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (page=0u; page<limit; ) {
		if ( page + 8u <= limit ) {
			uint64_t word;
			memcpy(&word,store->valid_pages + page,sizeof(word));
			if ( word == 0u ) { page += 8u; continue; }
			end = page + 8u;
		} else end = limit;
		for (; page<end; page++) {
			if ( store->valid_pages[page] != SPARK_KV_PAGE_STORE_PAGE_VALID ) { continue; }
			if ( count == capacity ) {
				size_t next = capacity != 0u ? (size_t)capacity * 2u : 256u;
				uint32_t *grown = next <= (size_t)UINT32_MAX ? (pages == stack_pages ? (uint32_t *)malloc(next * sizeof(*grown)) : (uint32_t *)realloc(pages,next * sizeof(*grown))) : 0;
				if ( grown == 0 ) { if ( pages != stack_pages ) { free(pages); } (void)pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
				if ( pages == stack_pages && count != 0u ) { memcpy(grown,stack_pages,(size_t)count * sizeof(*grown)); }
				pages = grown; capacity = (uint32_t)next;
			}
			pages[count++] = page;
		}
	}
	(void)pthread_mutex_unlock(&worker->mutex);
	*pages_out = pages; *count_out = count;
	return(SPARK_STATUS_OK);
}
