#ifndef SPARKPIPE_KV_CACHE_PREFETCH_H
#define SPARKPIPE_KV_CACHE_PREFETCH_H

#include "kv_cache_evict.h"

static void kvc_plan_init(SparkKvCachePrefetchPlan *plan, uint32_t lane_count,
	uint32_t requested_count)
{
	memset(plan, 0, sizeof(*plan));
	plan->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	plan->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES;
	plan->lane_count = lane_count;
	plan->requested_logical_block_count = requested_count;
}

static void kvc_source_from_block(SparkKvCachePrefetchSourceBlock *src,
	uint32_t blk_idx, uint32_t has_val)
{
	memset(src, 0, sizeof(*src));
	src->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	src->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES;
	src->logical_block_index = blk_idx;
	src->flags = SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_KEY;
	if (has_val != 0u)
		src->flags |= SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE;
}

static SparkStatus kvc_validate_source(const SparkKvCacheArena *arena,
	const SparkKvCachePrefetchSourceBlock *src)
{
	if (src == 0 || src->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		src->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (src->logical_block_index >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((src->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS) == 0u ||
		(src->flags & ~SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((src->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE) != 0u &&
		kvc_arena_has_value(arena) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (src->token_capacity != 0u && src->token_count > src->token_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static void kvc_plan_append(SparkKvCachePrefetchPlan *plan,
	const SparkKvCacheBlock *blk, const SparkKvCachePrefetchSourceBlock *src)
{
	uint32_t lane = plan->prefetch_block_count % plan->lane_count;
	SparkKvCachePrefetchBlock *entry = &plan->blocks[plan->prefetch_block_count];
	memset(entry, 0, sizeof(*entry));
	entry->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	entry->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES;
	entry->lane_index = lane;
	entry->logical_block_index = blk->logical_block_index;
	entry->resident_slot_index = blk->resident_slot_index;
	entry->token_capacity = blk->token_capacity;
	entry->first_token_index = src->first_token_index;
	entry->token_count = src->token_count;
	entry->flags = src->flags;
	entry->generation = blk->generation;
	entry->parent_hash = src->parent_hash;
	entry->block_hash = src->block_hash;
	entry->content_hash = src->content_hash;
	entry->key_device_address = blk->key_device_address;
	entry->value_device_address = blk->value_device_address;
	plan->prefetch_block_count += 1u;
	plan->lane_block_counts[lane] += 1u;
}

static SparkStatus kvc_reserve_residency(SparkKvCacheArena *arena,
	SparkKvCacheBlock *blk, const SparkKvCachePrefetchPlan *plan)
{
	KvEvictGuard guard = { plan, 0, 0u };
	SparkStatus st;
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u)
		return SPARK_STATUS_OK;
	if (blk->residency_reference_count == UINT32_MAX)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) == 0u) {
		st = kvc_make_room(arena, &guard, 1u);
		if (st != SPARK_STATUS_OK)
			return st;
		st = kvc_assign_slot(arena, blk);
		if (st != SPARK_STATUS_OK)
			return st;
		blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
		arena->reserved_block_count += 1u;
	}
	blk->residency_reference_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_plan_one_source(SparkKvCacheArena *arena,
	const SparkKvCachePrefetchSourceBlock *src, SparkKvCachePrefetchPlan *plan)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_validate_source(arena, src);
	if (st != SPARK_STATUS_OK)
		return st;
	if (kvc_plan_has_block(plan, src->logical_block_index) != 0u) {
		plan->duplicate_block_count += 1u;
		return SPARK_STATUS_OK;
	}
	blk = &arena->blocks[src->logical_block_index];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u) {
		plan->missing_block_count += 1u;
		return SPARK_STATUS_NOT_FOUND;
	}
	if (src->generation != 0u && src->generation != blk->generation)
		return SPARK_STATUS_HASH_MISMATCH;
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u) {
		plan->resident_block_count += 1u;
		return SPARK_STATUS_OK;
	}
	if (plan->prefetch_block_count >= SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st = kvc_reserve_residency(arena, blk, plan);
	if (st != SPARK_STATUS_OK)
		return st;
	kvc_plan_append(plan, blk, src);
	plan->reserved_block_count += 1u;
	return SPARK_STATUS_OK;
}

static uint32_t kvc_plan_entry_ok(const SparkKvCachePrefetchPlan *plan,
	const SparkKvCachePrefetchBlock *entry)
{
	if (entry->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		entry->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES)
		return 0u;
	if (entry->lane_index >= plan->lane_count ||
		entry->resident_slot_index == SPARK_KV_CACHE_NO_RESIDENT_SLOT)
		return 0u;
	if (entry->key_device_address == 0u || entry->reserved0 != 0u)
		return 0u;
	if ((entry->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS) == 0u ||
		(entry->flags & ~SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS) != 0u)
		return 0u;
	return 1u;
}

static SparkStatus kvc_validate_plan(const SparkKvCachePrefetchPlan *plan)
{
	uint32_t idx;
	if (plan == 0 || plan->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		plan->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (plan->lane_count == 0u || plan->lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT ||
		plan->prefetch_block_count > SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (idx = 0u; idx < plan->prefetch_block_count; ++idx) {
		if (kvc_plan_entry_ok(plan, &plan->blocks[idx]) == 0u)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_validate_plan_block(const SparkKvCacheArena *arena,
	const SparkKvCachePrefetchBlock *entry)
{
	const SparkKvCacheBlock *blk;
	uint32_t res_mask = SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT |
		SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
	if (entry->logical_block_index >= arena->logical_block_count ||
		entry->resident_slot_index >= arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[entry->logical_block_index];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (blk->generation != entry->generation)
		SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	if (blk->resident_slot_index != entry->resident_slot_index ||
		blk->key_device_address != entry->key_device_address ||
		blk->value_device_address != entry->value_device_address)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (blk->residency_reference_count == 0u || (blk->flags & res_mask) == 0u ||
		arena->resident_slot_logical_block_indices[blk->resident_slot_index] !=
		blk->logical_block_index)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t kvc_backend_mode_ok(uint32_t flags)
{
	uint32_t modes = 0u;
	if ((flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) != 0u)
		modes += 1u;
	if ((flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_POSIX_FD_SOURCE) != 0u)
		modes += 1u;
	return (modes == 1u &&
		(flags & SPARK_KV_CACHE_PREFETCH_BACKEND_DEFAULT_COPY_FLAGS) != 0u) ? 1u : 0u;
}

static uint32_t kvc_backend_backing_ok(
	const SparkKvCacheAsyncPrefetchBackendConfiguration *cfg,
	uint32_t copy_key, uint32_t copy_val)
{
	if ((cfg->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) != 0u) {
		if ((copy_key != 0u && cfg->key_source_base == 0) ||
			(copy_val != 0u && cfg->value_source_base == 0))
			return 0u;
	}
	if ((cfg->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_POSIX_FD_SOURCE) != 0u) {
		if ((copy_key != 0u && cfg->key_file_descriptor < 0) ||
			(copy_val != 0u && cfg->value_file_descriptor < 0))
			return 0u;
	}
	return 1u;
}

static uint32_t kvc_backend_endpoints_ok(
	const SparkKvCacheAsyncPrefetchBackendConfiguration *cfg)
{
	uint32_t copy_key = (cfg->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS) != 0u;
	uint32_t copy_val = (cfg->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS) != 0u;
	if (copy_key != 0u && (cfg->key_source_stride_bytes == 0u ||
		cfg->key_transfer_bytes == 0u ||
		cfg->key_transfer_bytes > cfg->key_source_stride_bytes))
		return 0u;
	if (copy_val != 0u && (cfg->value_source_stride_bytes == 0u ||
		cfg->value_transfer_bytes == 0u ||
		cfg->value_transfer_bytes > cfg->value_source_stride_bytes))
		return 0u;
	return kvc_backend_backing_ok(cfg, copy_key, copy_val);
}

static SparkStatus kvc_backend_cfg_valid(
	const SparkKvCacheAsyncPrefetchBackendConfiguration *cfg)
{
	if (cfg == 0 || cfg->abi_version != SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION ||
		cfg->descriptor_bytes !=
		SPARK_KV_CACHE_PREFETCH_BACKEND_CONFIGURATION_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((cfg->flags & ~SPARK_KV_CACHE_PREFETCH_BACKEND_KNOWN_FLAGS) != 0u ||
		kvc_backend_mode_ok(cfg->flags) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->lane_count == 0u || cfg->lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT ||
		cfg->logical_block_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cfg->max_inflight_prefetch_count == 0u ||
		cfg->max_inflight_prefetch_count > SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (kvc_backend_endpoints_ok(cfg) == 0u ||
		(cfg->source_entry_count != 0u && cfg->source_entries == 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_backend_validate(const SparkKvCacheAsyncPrefetchBackend *be)
{
	if (be == 0 || be->abi_version != SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION ||
		be->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BACKEND_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((be->flags & ~SPARK_KV_CACHE_PREFETCH_BACKEND_KNOWN_FLAGS) != 0u ||
		kvc_backend_mode_ok(be->flags) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (be->lane_count == 0u || be->lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT ||
		be->logical_block_count == 0u || be->blocks_per_poll == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (be->max_inflight_prefetch_count == 0u ||
		be->max_inflight_prefetch_count > SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS) != 0u &&
		(be->key_source_stride_bytes == 0u || be->key_transfer_bytes == 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS) != 0u &&
		(be->value_source_stride_bytes == 0u || be->value_transfer_bytes == 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkKvCacheAsyncPrefetchRequest *kvc_find_req(
	SparkKvCacheAsyncPrefetchBackend *be, uint64_t prefetch_id)
{
	uint32_t idx;
	for (idx = 0u; idx < be->max_inflight_prefetch_count; ++idx) {
		if (be->requests[idx].active != 0u && be->requests[idx].prefetch_id == prefetch_id)
			return &be->requests[idx];
	}
	return 0;
}

static SparkKvCacheAsyncPrefetchRequest *kvc_find_free_req(
	SparkKvCacheAsyncPrefetchBackend *be)
{
	uint32_t idx;
	for (idx = 0u; idx < be->max_inflight_prefetch_count; ++idx) {
		if (be->requests[idx].active == 0u)
			return &be->requests[idx];
	}
	return 0;
}

static void kvc_clear_req(SparkKvCacheAsyncPrefetchRequest *req)
{
	if (req == 0)
		return;
	memset(req, 0, sizeof(*req));
	req->abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
	req->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_REQUEST_DESCRIPTOR_BYTES;
}

static uint32_t kvc_entry_matches(const SparkKvCachePrefetchBackendSourceEntry *entry,
	const SparkKvCachePrefetchBlock *blk)
{
	if (entry->abi_version != SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION ||
		entry->descriptor_bytes !=
		SPARK_KV_CACHE_PREFETCH_BACKEND_SOURCE_ENTRY_DESCRIPTOR_BYTES)
		return 0u;
	if (entry->content_hash != 0u && entry->content_hash == blk->content_hash)
		return 1u;
	if (entry->block_hash != 0u && entry->block_hash == blk->block_hash &&
		(entry->parent_hash == 0u || entry->parent_hash == blk->parent_hash))
		return 1u;
	if (entry->logical_block_index != SPARK_KV_CACHE_NO_BLOCK &&
		entry->logical_block_index == blk->logical_block_index)
		return 1u;
	return 0u;
}

static const SparkKvCachePrefetchBackendSourceEntry *kvc_find_entry(
	const SparkKvCacheAsyncPrefetchBackend *be, const SparkKvCachePrefetchBlock *blk)
{
	uint32_t idx;
	if (be->source_entries == 0 || be->source_entry_count == 0u)
		return 0;
	for (idx = 0u; idx < be->source_entry_count; ++idx) {
		if (kvc_entry_matches(&be->source_entries[idx], blk) != 0u)
			return &be->source_entries[idx];
	}
	return 0;
}

static SparkStatus kvc_resolve_source(const SparkKvCacheAsyncPrefetchBackend *be,
	const SparkKvCachePrefetchBlock *blk, uint32_t is_key,
	const void **mem_out, uint64_t *off_out)
{
	const SparkKvCachePrefetchBackendSourceEntry *entry;
	uint64_t stride = is_key != 0u ? be->key_source_stride_bytes : be->value_source_stride_bytes;
	uint64_t off;
	const void *base = is_key != 0u ? be->key_source_base : be->value_source_base;
	if (mem_out == 0 || off_out == 0 || blk->logical_block_index >= be->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	off = (uint64_t)blk->logical_block_index * stride;
	entry = kvc_find_entry(be, blk);
	if (entry != 0) {
		const void *addr = is_key != 0u
			? entry->key_source_address : entry->value_source_address;
		off = is_key != 0u ? entry->key_source_offset_bytes : entry->value_source_offset_bytes;
		if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) != 0u &&
			addr != 0) {
			*mem_out = addr;
			*off_out = off;
			return SPARK_STATUS_OK;
		}
	}
	*off_out = off;
	if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) != 0u) {
		if (base == 0)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		*mem_out = (const void *)((const uint8_t *)base + off);
	} else {
		*mem_out = 0;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_copy_payload(SparkKvCacheAsyncPrefetchBackend *be,
	const SparkKvCachePrefetchBlock *blk, uint32_t is_key)
{
	const void *mem_src = 0;
	uint64_t file_off = 0u;
	uint64_t xfer = is_key != 0u ? be->key_transfer_bytes : be->value_transfer_bytes;
	uintptr_t dst = is_key != 0u ? blk->key_device_address : blk->value_device_address;
	SparkStatus st;
	if (dst == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = kvc_resolve_source(be, blk, is_key, &mem_src, &file_off);
	if (st != SPARK_STATUS_OK)
		return st;
	if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) != 0u) {
		memcpy((void *)dst, mem_src, (size_t)xfer);
	} else {
		int32_t fd = is_key != 0u ? be->key_file_descriptor : be->value_file_descriptor;
		if (fd < 0)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		st = SparkIoPreadAll(fd, (void *)dst, (size_t)xfer, file_off);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	if (is_key != 0u)
		be->copied_key_block_count += 1u;
	else
		be->copied_value_block_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_copy_block(SparkKvCacheAsyncPrefetchBackend *be,
	const SparkKvCachePrefetchBlock *blk)
{
	SparkStatus st;
	if (blk == 0 || blk->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		blk->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES ||
		blk->logical_block_index >= be->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS) != 0u &&
		(blk->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_KEY) != 0u) {
		st = kvc_copy_payload(be, blk, 1u);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	if ((be->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS) != 0u &&
		(blk->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE) != 0u) {
		st = kvc_copy_payload(be, blk, 0u);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	return SPARK_STATUS_OK;
}

#endif
