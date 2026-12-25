#include "sparkpipe/spark_kv_device_copy.h"
#include "sparkpipe/spark_error_site.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t KvRegionValid(
	const SparkKvDeviceCopyRegion *region,
	uint32_t physical_page_count)
{
	uint32_t valid_layout =
		region->layout == SPARK_KV_DEVICE_COPY_PAGE_MAJOR ||
		region->layout == SPARK_KV_DEVICE_COPY_LAYER_MAJOR;
	if (valid_layout == 0u || region->base.buffer == 0) {
		return 0u;
	}
	if (region->layer_count == 0u || region->layer_page_bytes == 0u) {
		return 0u;
	}
	if (region->layer_page_bytes > UINT64_MAX / region->layer_count ||
		region->layer_page_bytes > UINT64_MAX / physical_page_count) {
		return 0u;
	}
	if (region->layout == SPARK_KV_DEVICE_COPY_PAGE_MAJOR) {
		return (region->layer_page_bytes * region->layer_count <=
			UINT64_MAX / physical_page_count) ? 1u : 0u;
	}
	if (region->layer_stride_bytes < region->layer_page_bytes * physical_page_count) {
		return 0u;
	}
	return (region->layer_stride_bytes <= UINT64_MAX / region->layer_count) ? 1u : 0u;
}

static void KvReleaseEvents(SparkKvDeviceCopier *copier)
{
	uint32_t index;
	if (copier->pending != 0) {
		for (index = 0u; index < copier->pending_capacity; index++) {
			if (copier->pending[index].event != 0) {
				(void)SparkDeviceEventDestroy(copier->pending[index].event);
			}
		}
	}
	if (copier->fence_event != 0) {
		(void)SparkDeviceEventDestroy(copier->fence_event);
	}
	free(copier->pending);
}

static uint32_t KvConfigValid(const SparkKvDeviceCopyConfiguration *cfg)
{
	uint32_t index;
	if (cfg == 0 || cfg->queue == 0 || cfg->arena == 0) {
		return 0u;
	}
	if (cfg->region_count == 0u || cfg->region_count > SPARK_KV_DEVICE_COPY_MAX_REGIONS) {
		return 0u;
	}
	if (cfg->pending_capacity == 0u || cfg->physical_page_count == 0u) {
		return 0u;
	}
	for (index = 0u; index < cfg->region_count; index++) {
		if (KvRegionValid(&cfg->regions[index], cfg->physical_page_count) == 0u) {
			return 0u;
		}
	}
	return 1u;
}

SparkStatus SparkKvDeviceCopierInitialize(
	SparkKvDeviceCopier *copier,
	const SparkKvDeviceCopyConfiguration *configuration)
{
	uint32_t index;
	if (copier == 0 || KvConfigValid(configuration) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(copier, 0, sizeof(*copier));
	copier->module_tag = configuration->module_tag != 0 ? configuration->module_tag : "kv";
	copier->queue = configuration->queue;
	copier->arena = configuration->arena;
	copier->physical_page_count = configuration->physical_page_count;
	copier->region_count = configuration->region_count;
	memcpy(copier->regions, configuration->regions, sizeof(copier->regions));
	copier->pending_capacity = configuration->pending_capacity;
	copier->pending = (SparkKvDeviceCopyPending *)calloc(
		copier->pending_capacity, sizeof(*copier->pending));
	if (copier->pending == 0) {
		memset(copier, 0, sizeof(*copier));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (index = 0u; index <= copier->pending_capacity; index++) {
		SparkDeviceEvent **target = index < copier->pending_capacity
			? &copier->pending[index].event
			: &copier->fence_event;
		if (SparkDeviceEventCreate(target) != SPARK_STATUS_OK) {
			fprintf(
				stderr,
				"%s kv copy-on-write event create failed device=%s\n",
				copier->module_tag,
				SparkDeviceLastError()->text);
			KvReleaseEvents(copier);
			memset(copier, 0, sizeof(*copier));
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t KvBlockPinned(const SparkKvDeviceCopier *copier, uint32_t logical_page)
{
	const SparkKvCacheBlock *block;
	if (logical_page >= copier->arena->logical_block_count) {
		return 0u;
	}
	block = &copier->arena->blocks[logical_page];
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u) {
		return 0u;
	}
	return block->residency_reference_count >= 1u ? 1u : 0u;
}

static SparkDeviceRange KvOffsetRange(const SparkKvDeviceCopyRegion *region, uint64_t offset)
{
	SparkDeviceRange range = region->base;
	range.offset += offset;
	return range;
}

static SparkStatus KvCopyRegion(
	SparkDeviceQueue *queue,
	const SparkKvDeviceCopyRegion *region,
	uint32_t src_slot,
	uint32_t dst_slot)
{
	uint64_t page_bytes = region->layer_page_bytes * region->layer_count;
	uint32_t layer;
	if (region->layout == SPARK_KV_DEVICE_COPY_PAGE_MAJOR) {
		return SparkDeviceCopy(
			queue,
			KvOffsetRange(region, (uint64_t)dst_slot * page_bytes),
			KvOffsetRange(region, (uint64_t)src_slot * page_bytes),
			page_bytes);
	}
	for (layer = 0u; layer < region->layer_count; layer++) {
		uint64_t layer_base = (uint64_t)layer * region->layer_stride_bytes;
		SparkStatus status = SparkDeviceCopy(
			queue,
			KvOffsetRange(region, layer_base + (uint64_t)dst_slot * region->layer_page_bytes),
			KvOffsetRange(region, layer_base + (uint64_t)src_slot * region->layer_page_bytes),
			region->layer_page_bytes);
		if (status != SPARK_STATUS_OK) {
			return status;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvEnqueueCopy(
	SparkKvDeviceCopier *copier,
	uint32_t src_slot,
	uint32_t dst_slot,
	uint64_t *bytes_out)
{
	uint32_t index;
	*bytes_out = 0u;
	for (index = 0u; index < copier->region_count; index++) {
		const SparkKvDeviceCopyRegion *region = &copier->regions[index];
		SparkStatus status = KvCopyRegion(copier->queue, region, src_slot, dst_slot);
		*bytes_out += region->layer_page_bytes * region->layer_count;
		if (status != SPARK_STATUS_OK) {
			return status;
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t KvResolvePair(
	const SparkKvDeviceCopier *copier,
	uint32_t src_page,
	uint32_t dst_page,
	uint32_t slots_out[2])
{
	SparkKvCacheBlockView src_view;
	SparkKvCacheBlockView dst_view;
	if (copier == 0 || copier->pending == 0) {
		return 0u;
	}
	if (SparkKvCacheArenaResolveBlock(copier->arena, src_page, &src_view) != SPARK_STATUS_OK ||
		SparkKvCacheArenaResolveBlock(copier->arena, dst_page, &dst_view) != SPARK_STATUS_OK) {
		return 0u;
	}
	if (KvBlockPinned(copier, src_page) == 0u || KvBlockPinned(copier, dst_page) == 0u) {
		return 0u;
	}
	if (src_view.resident_slot_index >= copier->physical_page_count ||
		dst_view.resident_slot_index >= copier->physical_page_count) {
		return 0u;
	}
	slots_out[0] = src_view.resident_slot_index;
	slots_out[1] = dst_view.resident_slot_index;
	return 1u;
}

static SparkKvDeviceCopyPending *KvFindFreeSlot(SparkKvDeviceCopier *copier)
{
	uint32_t index;
	for (index = 0u; index < copier->pending_capacity; index++) {
		if (copier->pending[index].active == 0u) {
			return &copier->pending[index];
		}
	}
	return 0;
}

SparkStatus SparkKvDeviceCopierCopyPage(
	void *context,
	uint32_t source_logical_page,
	uint32_t destination_logical_page)
{
	SparkKvDeviceCopier *copier = (SparkKvDeviceCopier *)context;
	SparkKvDeviceCopyPending *entry;
	uint32_t slots[2];
	uint64_t bytes = 0u;
	SparkStatus status;
	if (KvResolvePair(copier, source_logical_page, destination_logical_page, slots) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (copier->pending_count == copier->pending_capacity) {
		status = SparkKvDeviceCopierRetire(copier, 0u);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	if (copier->pending_count == copier->pending_capacity) {
		copier->busy_count++;
		if (copier->full_logged == 0u) {
			fprintf(stderr, "%s kv copy-on-write pending full capacity=%u\n",
				copier->module_tag, copier->pending_capacity);
		}
		copier->full_logged = 1u;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	entry = KvFindFreeSlot(copier);
	if (entry == 0) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = KvEnqueueCopy(copier, slots[0], slots[1], &bytes);
	if (status == SPARK_STATUS_OK) {
		status = SparkDeviceEventRecord(entry->event, copier->queue);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkDeviceEventRecord(copier->fence_event, copier->queue);
	}
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "%s kv copy-on-write enqueue failed source=%u destination=%u device=%s\n",
			copier->module_tag, source_logical_page, destination_logical_page,
			SparkDeviceLastError()->text);
		(void)SparkDeviceQueueWait(copier->queue, SPARK_DEVICE_WAIT_FOREVER);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	entry->source_logical_page = source_logical_page;
	entry->destination_logical_page = destination_logical_page;
	entry->free_destination = 0u;
	entry->active = 1u;
	copier->pending_count++;
	copier->copy_count++;
	copier->copy_bytes += bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus KvRetireEntry(SparkKvDeviceCopier *copier, SparkKvDeviceCopyPending *entry)
{
	SparkStatus src_status =
		SparkKvCacheArenaUnpinResidentBlock(copier->arena, entry->source_logical_page);
	SparkStatus dst_status =
		SparkKvCacheArenaUnpinResidentBlock(copier->arena, entry->destination_logical_page);
	SparkStatus free_status = SPARK_STATUS_OK;
	if (dst_status == SPARK_STATUS_OK && entry->free_destination != 0u) {
		free_status = SparkKvCacheArenaFreeBlock(copier->arena, entry->destination_logical_page);
		if (free_status != SPARK_STATUS_OK) {
			fprintf(
				stderr,
				"%s kv copy-on-write retire free failed page=%u status=%s\n",
				copier->module_tag,
				entry->destination_logical_page,
				SparkStatusToString(free_status));
		}
	}
	entry->active = 0u;
	entry->free_destination = 0u;
	copier->pending_count--;
	copier->retire_count++;
	copier->full_logged = 0u;
	if (src_status != SPARK_STATUS_OK ||
		dst_status != SPARK_STATUS_OK ||
		free_status != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvDeviceCopierRetire(void *context, uint32_t require_all)
{
	SparkKvDeviceCopier *copier = (SparkKvDeviceCopier *)context;
	SparkStatus result = SPARK_STATUS_OK;
	uint32_t index;
	if (copier == 0 || copier->pending == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (index = 0u; index < copier->pending_capacity; index++) {
		SparkKvDeviceCopyPending *entry = &copier->pending[index];
		SparkStatus status;
		if (entry->active == 0u) {
			continue;
		}
		status = SparkDeviceEventQuery(entry->event);
		if (status == SPARK_STATUS_OK) {
			status = KvRetireEntry(copier, entry);
			if (status != SPARK_STATUS_OK) {
				SPARK_RETURN(status);
			}
		} else if (status == SPARK_STATUS_PENDING) {
			if (require_all != 0u) {
				result = SPARK_STATUS_BUSY;
			}
		} else {
			fprintf(
				stderr,
				"%s kv copy-on-write event failed page=%u device=%s\n",
				copier->module_tag,
				entry->destination_logical_page,
				SparkDeviceLastError()->text);
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	SPARK_RETURN(result);
}

uint32_t SparkKvDeviceCopierDestinationPins(void *context, uint32_t logical_page)
{
	SparkKvDeviceCopier *copier = (SparkKvDeviceCopier *)context;
	uint32_t index;
	uint32_t pins = 0u;
	if (copier == 0 || copier->pending == 0) {
		return 0u;
	}
	for (index = 0u; index < copier->pending_capacity; index++) {
		const SparkKvDeviceCopyPending *entry = &copier->pending[index];
		if (entry->active != 0u &&
			entry->free_destination == 0u &&
			entry->destination_logical_page == logical_page) {
			pins++;
		}
	}
	return pins;
}

SparkStatus SparkKvDeviceCopierDeferFree(void *context, uint32_t logical_page)
{
	SparkKvDeviceCopier *copier = (SparkKvDeviceCopier *)context;
	uint32_t index;
	if (copier == 0 || copier->pending == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (index = 0u; index < copier->pending_capacity; index++) {
		SparkKvDeviceCopyPending *entry = &copier->pending[index];
		if (entry->active != 0u &&
			entry->free_destination == 0u &&
			entry->destination_logical_page == logical_page) {
			entry->free_destination = 1u;
			copier->deferred_free_count++;
			return SPARK_STATUS_OK;
		}
	}
	SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
}

SparkStatus SparkKvDeviceCopierFence(SparkKvDeviceCopier *copier, SparkDeviceQueue *queue)
{
	if (copier == 0 || copier->fence_event == 0 || queue == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (SparkDeviceQueueWaitEvent(queue, copier->fence_event) != SPARK_STATUS_OK) {
		fprintf(
			stderr,
			"%s kv copy-on-write fence failed device=%s\n",
			copier->module_tag,
			SparkDeviceLastError()->text);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvDeviceCopierDrain(SparkKvDeviceCopier *copier)
{
	uint32_t index;
	if (copier == 0 || copier->pending == 0) {
		return SPARK_STATUS_OK;
	}
	for (index = 0u; index < copier->pending_capacity; index++) {
		if (copier->pending[index].active != 0u &&
			SparkDeviceEventWait(
				copier->pending[index].event, SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SparkKvDeviceCopierRetire(copier, 1u);
}

void SparkKvDeviceCopierDestroy(SparkKvDeviceCopier *copier)
{
	if (copier == 0) {
		return;
	}
	KvReleaseEvents(copier);
	memset(copier, 0, sizeof(*copier));
}
