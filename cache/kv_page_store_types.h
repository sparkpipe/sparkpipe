#ifndef SPARKPIPE_KV_PAGE_STORE_TYPES_H
#define SPARKPIPE_KV_PAGE_STORE_TYPES_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "sparkpipe/spark_kv_page_store.h"
#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "kv_page_store_warm.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <time.h>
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

_Static_assert(SPARK_KV_PAGE_STORE_DIGEST_BYTES == SPARK_SHA256_DIGEST_BYTES,
	"a record digest has room for a SHA-256");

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
	uint32_t owns_slab;
	uint32_t valid_scan_cursor;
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

typedef struct KvpsWriteReq {
	uint32_t logical_page_index;
	uint32_t physical_page_index;
	uint64_t generation;
	uintptr_t key_device_address;
	uint64_t key_bytes;
	uintptr_t value_device_address;
	uint64_t value_bytes;
} KvpsWriteReq;

typedef struct KvpsSlabLayout {
	size_t off_gen;
	size_t off_valid;
	size_t off_jobs;
	size_t off_bslots;
	size_t off_lpages;
	size_t off_digests;
	size_t off_reclaim;
	size_t total_bytes;
	uint32_t slot_cap;
} KvpsSlabLayout;

static inline uint32_t kvps_mode_flags_valid(uint32_t flags)
{
	uint32_t mode = flags & (SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE |
		SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS | SPARK_KV_PAGE_STORE_FLAG_MEMORY);
	if ((flags & ~SPARK_KV_PAGE_STORE_KNOWN_FLAGS) != 0u)
		return 0u;
	if (mode != SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE &&
		mode != SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS &&
		mode != SPARK_KV_PAGE_STORE_FLAG_MEMORY)
		return 0u;
	if (mode == SPARK_KV_PAGE_STORE_FLAG_MEMORY &&
		(flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) != 0u)
		return 0u;
	return 1u;
}

static inline uint32_t kvps_direct_align_valid(
	const SparkKvPageStoreConfiguration *cfg)
{
	const uint64_t align = SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT;
	if ((cfg->flags & SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO) == 0u)
		return 1u;
	if (((uintptr_t)cfg->staging_address % align) != 0u)
		return 0u;
	if ((cfg->staging_bytes % align) != 0u || (cfg->page_bytes % align) != 0u)
		return 0u;
	return 1u;
}

static inline uint32_t kvps_config_bounds_valid(
	const SparkKvPageStoreConfiguration *cfg)
{
	if (cfg->logical_page_capacity == 0u || cfg->transfer_capacity == 0u)
		return 0u;
	if (cfg->transfer_capacity > cfg->logical_page_capacity || cfg->reserved0 != 0u)
		return 0u;
	if (cfg->page_bytes == 0u || cfg->page_bytes > SIZE_MAX)
		return 0u;
	if (cfg->backing_path == 0 || cfg->backing_path[0] == '\0')
		return 0u;
	if (cfg->staging_address == 0 || cfg->staging_bytes < cfg->page_bytes)
		return 0u;
	if (cfg->maximum_backing_bytes < cfg->page_bytes ||
		cfg->maximum_backing_bytes > (uint64_t)INT64_MAX)
		return 0u;
	return 1u;
}

static inline uint32_t kvps_config_valid(const SparkKvPageStoreConfiguration *cfg)
{
	if (cfg == 0 || cfg->abi_version != SPARK_KV_PAGE_STORE_ABI_VERSION ||
		cfg->descriptor_bytes != SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES)
		return 0u;
	if (kvps_mode_flags_valid(cfg->flags) == 0u)
		return 0u;
	if (kvps_config_bounds_valid(cfg) == 0u)
		return 0u;
	return kvps_direct_align_valid(cfg);
}

static inline uint32_t kvps_store_header_valid(const SparkKvPageStore *store)
{
	if (store == 0 || store->abi_version != SPARK_KV_PAGE_STORE_ABI_VERSION ||
		store->descriptor_bytes != SPARK_KV_PAGE_STORE_BYTES)
		return 0u;
	if (store->logical_page_capacity == 0u || store->transfer_capacity == 0u ||
		store->reserved0 != 0u)
		return 0u;
	if (store->page_bytes == 0u || store->maximum_backing_bytes < store->page_bytes)
		return 0u;
	return 1u;
}

static inline uint32_t kvps_store_valid(const SparkKvPageStore *store)
{
	if (kvps_store_header_valid(store) == 0u)
		return 0u;
	if (store->file_descriptor < 0 || store->staging_address == 0 ||
		store->staging_bytes < store->page_bytes)
		return 0u;
	if (store->worker_state == 0 || store->generations == 0 || store->valid_pages == 0)
		return 0u;
	return 1u;
}

static inline uint32_t kvps_add_span(
	size_t *cursor, size_t count, size_t elem_bytes, size_t *offset_out)
{
	const size_t align_mask = 63u;
	size_t base = *cursor;
	size_t bytes;
	if (base > SIZE_MAX - align_mask)
		return 0u;
	base = (base + align_mask) & ~align_mask;
	if (elem_bytes != 0u && count > (SIZE_MAX - base) / elem_bytes)
		return 0u;
	bytes = count * elem_bytes;
	*offset_out = base;
	*cursor = base + bytes;
	return 1u;
}

static inline uint32_t kvps_plan_slab(
	const SparkKvPageStore *store, KvpsSlabLayout *out)
{
	uint64_t raw_slots = store->maximum_backing_bytes / store->page_bytes;
	size_t lcap = (size_t)store->logical_page_capacity;
	size_t tcap = (size_t)store->transfer_capacity;
	size_t scap;
	size_t cur = sizeof(SparkKvPageStoreWorker);
	if (raw_slots > store->logical_page_capacity)
		raw_slots = store->logical_page_capacity;
	out->slot_cap = (uint32_t)raw_slots;
	scap = (size_t)out->slot_cap;
	if (kvps_add_span(&cur, lcap, sizeof(uint64_t), &out->off_gen) == 0u ||
		kvps_add_span(&cur, lcap, sizeof(uint8_t), &out->off_valid) == 0u ||
		kvps_add_span(&cur, tcap, sizeof(SparkKvPageStoreJob), &out->off_jobs) == 0u)
		return 0u;
	if (kvps_add_span(&cur, lcap, sizeof(uint32_t), &out->off_bslots) == 0u ||
		kvps_add_span(&cur, scap, sizeof(uint32_t), &out->off_lpages) == 0u)
		return 0u;
	if (kvps_add_span(&cur, scap, SPARK_SHA256_DIGEST_BYTES, &out->off_digests) == 0u ||
		kvps_add_span(&cur, scap, sizeof(uint8_t), &out->off_reclaim) == 0u)
		return 0u;
	out->total_bytes = cur;
	return 1u;
}

#endif
