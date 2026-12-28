#pragma once

#include <stdint.h>

#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_kv_write_meter.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_KV_PAGE_STORE_ABI_VERSION 5u
#define SPARK_KV_PAGE_STORE_PATH_BYTES 1024u
#define SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES \
	((uint32_t)sizeof(SparkKvPageStoreConfiguration))
#define SPARK_KV_PAGE_STORE_BYTES ((uint32_t)sizeof(SparkKvPageStore))

#define SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST 1u
#define SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE 2u

#define SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE UINT32_C(0x00000001)
#define SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS UINT32_C(0x00000002)
#define SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO UINT32_C(0x00000004)
#define SPARK_KV_PAGE_STORE_FLAG_MEMORY UINT32_C(0x00000008)
#define SPARK_KV_PAGE_STORE_DIGEST_BYTES 32u
#define SPARK_KV_PAGE_STORE_KNOWN_FLAGS \
	(SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE | \
	 SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS | \
	 SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO | \
	 SPARK_KV_PAGE_STORE_FLAG_MEMORY)

#define SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT UINT64_C(4096)

typedef SparkStatus (*SparkKvPageStoreCopyFunction)(
	void *context, uint32_t direction, uintptr_t device_address,
	void *host_address, uint64_t bytes);

typedef struct SparkKvLayeredPageLayout {
	uintptr_t device_base;
	uint64_t device_bytes;
	uint64_t layer_stride_bytes;
	uint64_t layer_page_bytes;
	uint32_t layer_count;
	uint32_t page_count;
} SparkKvLayeredPageLayout;

static inline SparkStatus SparkKvPageStoreCopyLayered(
	const SparkKvLayeredPageLayout *layout, uint32_t direction,
	uint32_t physical_page, void *host_address, uint64_t bytes,
	SparkKvPageStoreCopyFunction copy_function, void *copy_context)
{
	uint64_t layer_bytes;
	uint64_t last_layer_offset;
	uint64_t page_offset;
	uint32_t layer;
	SparkStatus status;
	if (layout == 0 || host_address == 0 || copy_function == 0 ||
		(direction != SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST &&
		 direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE))
		return SPARK_STATUS_INVALID_ARGUMENT;
	if (layout->device_base == 0u || layout->device_bytes == 0u ||
		layout->layer_count == 0u || layout->page_count == 0u ||
		physical_page >= layout->page_count || layout->layer_page_bytes == 0u)
		return SPARK_STATUS_INVALID_ARGUMENT;
	if (layout->layer_page_bytes > UINT64_MAX / layout->page_count ||
		layout->layer_page_bytes > UINT64_MAX / layout->layer_count ||
		bytes != layout->layer_page_bytes * layout->layer_count ||
		bytes > UINTPTR_MAX - (uintptr_t)host_address)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	layer_bytes = layout->layer_page_bytes * layout->page_count;
	if (layout->layer_stride_bytes < layer_bytes ||
		layout->layer_stride_bytes > UINT64_MAX / layout->layer_count)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	last_layer_offset = (layout->layer_count - 1u) * layout->layer_stride_bytes;
	if (last_layer_offset > layout->device_bytes ||
		layer_bytes > layout->device_bytes - last_layer_offset ||
		layout->device_bytes > UINTPTR_MAX - layout->device_base)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	page_offset = physical_page * layout->layer_page_bytes;
	for (layer = 0u; layer < layout->layer_count; layer++) {
		uintptr_t dev_addr = layout->device_base +
			layer * layout->layer_stride_bytes + page_offset;
		uint8_t *host_ptr = (uint8_t *)host_address +
			layer * layout->layer_page_bytes;
		status = copy_function(copy_context, direction, dev_addr,
			host_ptr, layout->layer_page_bytes);
		if (status != SPARK_STATUS_OK)
			return status;
	}
	return SPARK_STATUS_OK;
}

typedef struct SparkKvPageStoreConfiguration {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t flags;
	uint32_t logical_page_capacity;
	uint32_t transfer_capacity;
	uint32_t reserved0;
	uint64_t page_bytes;
	uint64_t maximum_backing_bytes;
	const char *backing_path;
	void *staging_address;
	uint64_t staging_bytes;
	SparkKvPageStoreCopyFunction copy_function;
	void *copy_context;
} SparkKvPageStoreConfiguration;

typedef struct SparkKvPageStore {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t flags;
	uint32_t logical_page_capacity;
	uint32_t transfer_capacity;
	uint32_t reserved0;
	uint64_t page_bytes;
	uint64_t maximum_backing_bytes;
	int32_t file_descriptor;
	uint32_t backing_page_count;
	void *staging_address;
	uint64_t staging_bytes;
	SparkKvPageStoreCopyFunction copy_function;
	void *copy_context;
	void *worker_state;
	uint64_t *generations;
	uint8_t *valid_pages;
	uint64_t write_count;
	uint64_t read_count;
	uint64_t write_bytes;
	uint64_t read_bytes;
	uint64_t read_digest_mismatch_count;
	uint64_t read_error_count;
	SparkKvWriteMeter *write_meter;
} SparkKvPageStore;

#define SPARK_KV_STORE_WRITEBACK_PARAMS \
	void *context, uint32_t logical_page_index, uint32_t physical_page_index, \
	uint64_t generation, uintptr_t key_device_address, uint64_t key_bytes, \
	uintptr_t value_device_address, uint64_t value_bytes

#define SPARK_KV_STORE_VALID_PAGES_PARAMS \
	const SparkKvPageStore *store, uint32_t limit, uint32_t *stack_pages, \
	uint32_t stack_capacity, uint32_t **pages_out, uint32_t *count_out

SparkStatus SparkKvPageStoreInitialize(
	SparkKvPageStore *store, const SparkKvPageStoreConfiguration *configuration);
void SparkKvPageStoreDestroy(SparkKvPageStore *store);
SparkStatus SparkKvStoreWait(SparkKvPageStore *store);
SparkStatus SparkKvPageStoreWriteback(SPARK_KV_STORE_WRITEBACK_PARAMS);
SparkStatus SparkKvPageStorePrefetch(
	SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t logical_page_index);
SparkStatus SparkKvStoreDigest(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation,
	uint8_t digest[SPARK_KV_PAGE_STORE_DIGEST_BYTES]);
SparkStatus SparkKvPageStoreReadback(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation,
	uintptr_t destination, uint64_t bytes);
SparkStatus SparkKvPageStoreProgress(
	SparkKvPageStore *store, SparkKvCacheArena *arena, uint32_t maximum_job_count);
SparkStatus SparkKvStoreCheck(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation);
SparkStatus SparkKvPageStoreSupersede(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation);
SparkStatus SparkKvStoreDropIdle(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation);
SparkStatus SparkKvPageStoreInvalidate(
	SparkKvPageStore *store, uint32_t logical_page_index, uint64_t generation);
SparkStatus SparkKvPageStoreRekey(
	SparkKvPageStore *store, uint32_t from_page, uint64_t from_generation,
	uint32_t to_page, uint64_t to_generation);
SparkStatus SparkKvStoreDropPair(
	SparkKvPageStore *first, SparkKvPageStore *second,
	uint32_t logical_page_index, uint64_t generation);
SparkStatus SparkKvPageStoreSample(
	const SparkKvPageStore *store, SparkKvPageStore *sample);
SparkStatus SparkKvStoreValidPages(SPARK_KV_STORE_VALID_PAGES_PARAMS);

#define SparkKvPageStoreWaitForTransfers SparkKvStoreWait
#define SparkKvPageStoreRecordDigest SparkKvStoreDigest
#define SparkKvPageStoreValidateRecord SparkKvStoreCheck
#define SparkKvPageStoreReleaseIdle SparkKvStoreDropIdle
#define SparkKvPageStoreInvalidatePair SparkKvStoreDropPair
#define SparkKvPageStoreListValidPages SparkKvStoreValidPages

#ifdef __cplusplus
}
#endif
