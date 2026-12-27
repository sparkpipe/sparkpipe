#ifndef SPARKPIPE_STAGE_KV_TYPES_H
#define SPARKPIPE_STAGE_KV_TYPES_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "sparkpipe/spark_stage_kv_binding.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_model_driver_support.h"
#include "sparkpipe/spark_stage_module_claims.h"
#include "sparkpipe/spark_weight_codec.h"

#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#define SPARK_STAGE_KV_COMPLETION_FREE 0u
#define SPARK_STAGE_KV_COMPLETION_QUEUED 1u
#define SPARK_STAGE_KV_STAGED_MAP_MIN_BYTES (1024u * 1024u)
#define SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS 2u
#define SPARK_STAGE_KV_STATE_TRIM_MIN_BYTES (1024u * 1024u)
#define SPARK_STAGE_KV_COPY_THREADS 8u

#define KV_PARK_PARAMS void *context, uint32_t logical_page_index, uint32_t physical_page_index, \
	uint64_t generation, uintptr_t key_device_address, uint64_t key_bytes, \
	uintptr_t value_device_address, uint64_t value_bytes

static const char *const SparkStageKvLockSiteNames[SPARK_STAGE_KV_LOCK_SITE_COUNT] = {
	"admit", "reset", "continuity", "claim", "finish", "publish", "save", "restore"
};

extern SparkStatus SparkKvPageStoreSample(const SparkKvPageStore *store, SparkKvPageStore *sample);
extern uint32_t SparkKvPageCacheHasEntry(const SparkKvPageCache *cache,
	const SparkModelDriverCacheIdentity *identity, uint32_t token_count);

typedef struct SparkStageKvPoolSlot {
	uint64_t offset;
	uint32_t need;
} SparkStageKvPoolSlot;

static uint32_t KvAllNonNull(const void *const *ptrs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		if ( ptrs[i] == 0 )
			return 0u;
	return 1u;
}

typedef struct SparkStageKvStateJob {
	uint32_t slot;
	uint32_t page;
	uint64_t generation;
	SparkStatus status;
	uint32_t reserved0;
} SparkStageKvStateJob;

typedef struct SparkStageKvCopySlice {
	uint8_t *destination;
	const uint8_t *source;
	size_t bytes;
} SparkStageKvCopySlice;

typedef struct SparkStageKvFinishWaiter {
	pthread_mutex_t mutex;
	pthread_cond_t condition;
	uint32_t done;
	SparkStatus status;
} SparkStageKvFinishWaiter;

static void *kv_bind_alloc_zero(size_t count, size_t elem)
{
	return calloc(count, elem);
}

static void *kv_bind_alloc_bytes(size_t bytes)
{
	return malloc(bytes);
}

static void kv_bind_free_ptr(void *ptr)
{
	free(ptr);
}

static SparkStatus KvBindLock(SparkStageKvBinding *binding, uint64_t *start_ns)
{
	if ( pthread_mutex_lock(&binding->mutex) != 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	*start_ns = SparkMonotonicNs();
	return SPARK_STATUS_OK;
}

static void KvBindAccount(SparkStageKvBinding *binding, uint32_t site, uint64_t start_ns)
{
	SparkStageKvLockSite *counter = &binding->counters.lock_sites[site];
	const uint64_t held = SparkMonotonicNs() - start_ns;
	counter->site_name = SparkStageKvLockSiteNames[site];
	counter->count++;
	counter->total_ns += held;
	if ( held > counter->max_ns )
		counter->max_ns = held;
}

static void KvBindUnlock(SparkStageKvBinding *binding, uint32_t site, uint64_t start_ns)
{
	KvBindAccount(binding, site, start_ns);
	(void)pthread_mutex_unlock(&binding->mutex);
}

static void KvBindWakeSaver(SparkStageKvBinding *binding)
{
	if ( binding->save_started != 0u && SparkKvPageCacheSavePending(&binding->page_cache) != 0u )
		(void)pthread_cond_signal(&binding->save_ready);
}

static SparkStatus KvBindDeviceStatus(const char *module_tag, SparkStatus status, const char *site)
{
	if ( status == SPARK_STATUS_OK )
		return status;
	fprintf(stderr, "%s device_error site=%s operation=%s error=%s\n",
		module_tag, site, SparkDeviceLastError()->operation, SparkDeviceLastError()->text);
	SPARK_RETURN(status);
}

static SparkStatus KvBindPin(const SparkStageKvBinding *binding, SparkDeviceBuffer *buffer, uint64_t bytes)
{
	const SparkStatus st = SparkDeviceAllocate(buffer, SPARK_DEVICE_SPACE_HOST_PINNED,
		bytes, binding->module_tag);
	return KvBindDeviceStatus(binding->module_tag, st, "kv_pinned_buffer");
}

static void KvBindRelease(SparkDeviceBuffer *buffer)
{
	if ( buffer->handle != 0u )
		(void)SparkDeviceFree(buffer);
}

static SparkDeviceRange KvBindPoolRange(const SparkStageKvBinding *binding, uintptr_t device_address)
{
	SparkDeviceRange range;
	range.buffer = &binding->pool;
	range.offset = (uint64_t)device_address - binding->pool.device;
	return range;
}

static uint64_t KvAlignTo(uint64_t bytes, uint64_t alignment)
{
	return (bytes + alignment - 1u) / alignment * alignment;
}

static uint64_t KvAlign(uint64_t bytes)
{
	return KvAlignTo(bytes, SPARK_KV_SNAPSHOT_ALIGNMENT);
}

static void KvBindDeadline(uint64_t timeout_ns, struct timespec *deadline)
{
	clock_gettime(CLOCK_REALTIME, deadline);
	deadline->tv_sec += (time_t)(timeout_ns / 1000000000ull);
	deadline->tv_nsec += (int64_t)(timeout_ns % 1000000000ull);
	if ( deadline->tv_nsec >= 1000000000 ) {
		deadline->tv_sec += 1;
		deadline->tv_nsec -= 1000000000;
	}
}

#endif
