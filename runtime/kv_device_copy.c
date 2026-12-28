#include "sparkpipe/spark_kv_device_copy.h"
#include "sparkpipe/spark_error_site.h"

#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

static uint32_t KvRegionValid(const SparkKvDeviceCopyRegion *reg, uint32_t pages)
{
	uint32_t ok = reg->layout == SPARK_KV_DEVICE_COPY_PAGE_MAJOR ||
		reg->layout == SPARK_KV_DEVICE_COPY_LAYER_MAJOR;
	if (!ok || !reg->base.buffer || !reg->layer_count || !reg->layer_page_bytes)
		return 0u;
	if (reg->layer_page_bytes > UINT64_MAX / reg->layer_count ||
		reg->layer_page_bytes > UINT64_MAX / pages)
		return 0u;
	if (reg->layout == SPARK_KV_DEVICE_COPY_PAGE_MAJOR)
		return reg->layer_page_bytes * reg->layer_count <= UINT64_MAX / pages;
	if (reg->layer_stride_bytes < reg->layer_page_bytes * pages)
		return 0u;
	return reg->layer_stride_bytes <= UINT64_MAX / reg->layer_count;
}

static void KvReleaseEvents(SparkKvDeviceCopier *c)
{
	if (c->pending) {
		for (uint32_t i = 0u; i < c->pending_capacity; i++) {
			if (c->pending[i].event)
				SparkDeviceEventDestroy(c->pending[i].event);
		}
	}
	if (c->fence_event)
		SparkDeviceEventDestroy(c->fence_event);
	if (c->pending && c->slab_bytes)
		munmap(c->pending, c->slab_bytes);
	c->pending = 0;
	c->slab_bytes = 0u;
}

static uint32_t KvConfigValid(const SparkKvDeviceCopyConfiguration *cfg)
{
	if (!cfg || !cfg->queue || !cfg->arena)
		return 0u;
	if (!cfg->region_count || cfg->region_count > SPARK_KV_DEVICE_COPY_MAX_REGIONS)
		return 0u;
	if (!cfg->pending_capacity || !cfg->physical_page_count)
		return 0u;
	for (uint32_t i = 0u; i < cfg->region_count; i++) {
		if (!KvRegionValid(&cfg->regions[i], cfg->physical_page_count))
			return 0u;
	}
	return 1u;
}

SparkStatus SparkKvDeviceCopierInitialize(
	SparkKvDeviceCopier *c,
	const SparkKvDeviceCopyConfiguration *cfg)
{
	size_t slab;
	void *mem;
	if (!c || !KvConfigValid(cfg))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(c, 0, sizeof(*c));
	c->module_tag = cfg->module_tag ? cfg->module_tag : "kv";
	c->queue = cfg->queue;
	c->arena = cfg->arena;
	c->physical_page_count = cfg->physical_page_count;
	c->region_count = cfg->region_count;
	memcpy(c->regions, cfg->regions, sizeof(c->regions));
	c->pending_capacity = cfg->pending_capacity;
	slab = ((size_t)c->pending_capacity * sizeof(*c->pending) + 4095u) & ~(size_t)4095u;
	mem = mmap(0, slab, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mem == MAP_FAILED) {
		memset(c, 0, sizeof(*c));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	c->pending = mem;
	c->slab_bytes = slab;
	for (uint32_t i = 0u; i <= c->pending_capacity; i++) {
		SparkDeviceEvent **dst = i < c->pending_capacity ? &c->pending[i].event : &c->fence_event;
		if (SparkDeviceEventCreate(dst) != SPARK_STATUS_OK) {
			fprintf(
				stderr, "%s kv copy-on-write event create failed device=%s\n",
				c->module_tag, SparkDeviceLastError()->text);
			KvReleaseEvents(c);
			memset(c, 0, sizeof(*c));
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t KvBlockPinned(const SparkKvDeviceCopier *c, uint32_t page)
{
	const SparkKvCacheBlock *blk;
	if (page >= c->arena->logical_block_count)
		return 0u;
	blk = &c->arena->blocks[page];
	return (blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) && blk->residency_reference_count >= 1u;
}

static SparkDeviceRange KvOffsetRange(const SparkKvDeviceCopyRegion *reg, uint64_t off)
{
	SparkDeviceRange r = reg->base;
	r.offset += off;
	return r;
}

static SparkStatus KvCopyRegion(
	SparkDeviceQueue *q,
	const SparkKvDeviceCopyRegion *reg,
	uint32_t src,
	uint32_t dst)
{
	uint64_t bytes = reg->layer_page_bytes * reg->layer_count;
	if (reg->layout == SPARK_KV_DEVICE_COPY_PAGE_MAJOR)
		return SparkDeviceCopy(
			q, KvOffsetRange(reg, (uint64_t)dst * bytes),
			KvOffsetRange(reg, (uint64_t)src * bytes), bytes);
	for (uint32_t l = 0u; l < reg->layer_count; l++) {
		uint64_t base = (uint64_t)l * reg->layer_stride_bytes;
		SparkStatus st = SparkDeviceCopy(
			q,
			KvOffsetRange(reg, base + (uint64_t)dst * reg->layer_page_bytes),
			KvOffsetRange(reg, base + (uint64_t)src * reg->layer_page_bytes),
			reg->layer_page_bytes);
		if (st)
			return st;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvEnqueueCopy(
	SparkKvDeviceCopier *c,
	uint32_t src,
	uint32_t dst,
	uint64_t *bytes_out)
{
	*bytes_out = 0u;
	for (uint32_t i = 0u; i < c->region_count; i++) {
		const SparkKvDeviceCopyRegion *reg = &c->regions[i];
		SparkStatus st = KvCopyRegion(c->queue, reg, src, dst);
		*bytes_out += reg->layer_page_bytes * reg->layer_count;
		if (st)
			return st;
	}
	return SPARK_STATUS_OK;
}

static uint32_t KvResolvePair(
	const SparkKvDeviceCopier *c,
	uint32_t src_page,
	uint32_t dst_page,
	uint32_t slots[2])
{
	SparkKvCacheBlockView sv;
	SparkKvCacheBlockView dv;
	if (!c || !c->pending)
		return 0u;
	if (SparkKvCacheArenaResolveBlock(c->arena, src_page, &sv) != SPARK_STATUS_OK ||
		SparkKvCacheArenaResolveBlock(c->arena, dst_page, &dv) != SPARK_STATUS_OK)
		return 0u;
	if (!KvBlockPinned(c, src_page) || !KvBlockPinned(c, dst_page))
		return 0u;
	if (sv.resident_slot_index >= c->physical_page_count ||
		dv.resident_slot_index >= c->physical_page_count)
		return 0u;
	slots[0] = sv.resident_slot_index;
	slots[1] = dv.resident_slot_index;
	return 1u;
}

static SparkKvDeviceCopyPending *KvFindFreeSlot(SparkKvDeviceCopier *c)
{
	for (uint32_t i = 0u; i < c->pending_capacity; i++) {
		if (!c->pending[i].active)
			return &c->pending[i];
	}
	return 0;
}

SparkStatus SparkKvCopierCopy(void *context, uint32_t src_page, uint32_t dst_page)
{
	SparkKvDeviceCopier *c = context;
	SparkKvDeviceCopyPending *ent;
	uint32_t slots[2];
	uint64_t bytes = 0u;
	SparkStatus st;
	if (!KvResolvePair(c, src_page, dst_page, slots))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->pending_count == c->pending_capacity) {
		st = SparkKvDeviceCopierRetire(c, 0u);
		if (st)
			SPARK_RETURN(st);
	}
	if (c->pending_count == c->pending_capacity) {
		c->busy_count++;
		if (!c->full_logged)
			fprintf(stderr, "%s kv copy-on-write pending full capacity=%u\n", c->module_tag, c->pending_capacity);
		c->full_logged = 1u;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	ent = KvFindFreeSlot(c);
	if (!ent)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = KvEnqueueCopy(c, slots[0], slots[1], &bytes);
	if (!st)
		st = SparkDeviceEventRecord(ent->event, c->queue);
	if (!st)
		st = SparkDeviceEventRecord(c->fence_event, c->queue);
	if (st) {
		fprintf(
			stderr, "%s kv copy-on-write enqueue failed source=%u destination=%u device=%s\n",
			c->module_tag, src_page, dst_page, SparkDeviceLastError()->text);
		SparkDeviceQueueWait(c->queue, SPARK_DEVICE_WAIT_FOREVER);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	ent->source_logical_page = src_page;
	ent->destination_logical_page = dst_page;
	ent->free_destination = 0u;
	ent->active = 1u;
	c->pending_count++;
	c->copy_count++;
	c->copy_bytes += bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus KvRetireEntry(
	SparkKvDeviceCopier *c, SparkKvDeviceCopyPending *ent, uint32_t faulted)
{
	SparkStatus s1 = SparkKvCacheArenaUnpinResidentBlock(c->arena, ent->source_logical_page);
	SparkStatus s2 = SparkKvCacheArenaUnpinResidentBlock(c->arena, ent->destination_logical_page);
	SparkStatus s3 = SPARK_STATUS_OK;
	if (!s2 && ent->free_destination) {
		s3 = SparkKvCacheArenaFreeBlock(c->arena, ent->destination_logical_page);
	} else if (!s2 && faulted) {
		(void)SparkKvCacheArenaMarkBlockNonResident(c->arena, ent->destination_logical_page);
	}
	ent->active = 0u;
	ent->free_destination = 0u;
	c->pending_count--;
	if (faulted)
		c->error_count++;
	else
		c->retire_count++;
	c->full_logged = 0u;
	if (s1 || s2 || s3)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus KvPollEntry(
	SparkKvDeviceCopier *c, SparkKvDeviceCopyPending *ent, uint32_t require_all)
{
	SparkStatus st = SparkDeviceEventQuery(ent->event);
	if (!st)
		return KvRetireEntry(c, ent, 0u);
	if (st == SPARK_STATUS_PENDING)
		return require_all ? SPARK_STATUS_BUSY : SPARK_STATUS_OK;
	fprintf(stderr, "%s kv copy-on-write event failed page=%u device=%s\n",
		c->module_tag, ent->destination_logical_page, SparkDeviceLastError()->text);
	(void)KvRetireEntry(c, ent, 1u);
	return SPARK_STATUS_IO_ERROR;
}

SparkStatus SparkKvDeviceCopierRetire(void *context, uint32_t require_all)
{
	SparkKvDeviceCopier *c = context;
	SparkStatus res = SPARK_STATUS_OK;
	if (!c || !c->pending)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; i < c->pending_capacity; i++) {
		if (!c->pending[i].active)
			continue;
		SparkStatus st = KvPollEntry(c, &c->pending[i], require_all);
		if (st == SPARK_STATUS_IO_ERROR || res == SPARK_STATUS_OK)
			res = st ? st : res;
	}
	SPARK_RETURN(res);
}

uint32_t SparkKvCopierPins(void *context, uint32_t page)
{
	SparkKvDeviceCopier *c = context;
	uint32_t pins = 0u;
	if (!c || !c->pending)
		return 0u;
	for (uint32_t i = 0u; i < c->pending_capacity; i++) {
		const SparkKvDeviceCopyPending *ent = &c->pending[i];
		if (ent->active && !ent->free_destination && ent->destination_logical_page == page)
			pins++;
	}
	return pins;
}

SparkStatus SparkKvCopierDefer(void *context, uint32_t page)
{
	SparkKvDeviceCopier *c = context;
	if (!c || !c->pending)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; i < c->pending_capacity; i++) {
		SparkKvDeviceCopyPending *ent = &c->pending[i];
		if (ent->active && !ent->free_destination && ent->destination_logical_page == page) {
			ent->free_destination = 1u;
			c->deferred_free_count++;
			return SPARK_STATUS_OK;
		}
	}
	SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
}

SparkStatus SparkKvDeviceCopierFence(SparkKvDeviceCopier *c, SparkDeviceQueue *q)
{
	if (!c || !c->fence_event || !q)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkDeviceQueueWaitEvent(q, c->fence_event) != SPARK_STATUS_OK) {
		fprintf(stderr, "%s kv copy-on-write fence failed device=%s\n", c->module_tag, SparkDeviceLastError()->text);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvDeviceCopierDrain(SparkKvDeviceCopier *c)
{
	SparkStatus wait_err = SPARK_STATUS_OK;
	if (!c || !c->pending)
		return SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < c->pending_capacity; i++) {
		if (c->pending[i].active &&
			SparkDeviceEventWait(c->pending[i].event, SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK)
			wait_err = SPARK_STATUS_IO_ERROR;
	}
	SparkStatus st = SparkKvDeviceCopierRetire(c, 1u);
	return st ? st : wait_err;
}

void SparkKvDeviceCopierDestroy(SparkKvDeviceCopier *c)
{
	if (!c)
		return;
	KvReleaseEvents(c);
	memset(c, 0, sizeof(*c));
}
