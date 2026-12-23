#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_io.h"

#include <stdio.h>
#include <string.h>

#include "kv_cache_helpers.h"

SparkStatus SparkKvCacheEstimateCapacity(
	const SparkKvCacheCapacityRequest *r, SparkKvCacheCapacityEstimate *est) {
	uint64_t attn_bptl = 0u, idx_bpt = 0u, blk_bpl = 0u, ctx_bytes = 0u;
	uint64_t attn_ctx = 0u, idx_ctx = 0u, raw_ctx, blocks_per_ctx;
	SparkStatus status;
	if (!est) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = kv_validate_capacity_req(r);
	if (status != SPARK_STATUS_OK) return status;
	status = bytes_per_token_layer(r, &attn_bptl);
	if (status != SPARK_STATUS_OK) return status;
	if (r->index_key_layer_count || r->index_key_dimension || r->index_key_bytes_per_scalar) {
		if (!r->index_key_layer_count || !r->index_key_dimension || !r->index_key_bytes_per_scalar)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (__builtin_mul_overflow((uint64_t)r->index_key_layer_count * (uint64_t)r->index_key_dimension,
				(uint64_t)r->index_key_bytes_per_scalar, &idx_bpt))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	blocks_per_ctx = SparkCeilDivWide((uint64_t)r->context_token_count, (uint64_t)r->block_token_count);
	if (__builtin_mul_overflow((uint64_t)r->block_token_count, attn_bptl, &blk_bpl) ||
		__builtin_mul_overflow((uint64_t)r->context_token_count * (uint64_t)r->layer_count, attn_bptl, &attn_ctx))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow((uint64_t)r->context_token_count, idx_bpt, &idx_ctx) ||
		__builtin_add_overflow(attn_ctx, idx_ctx, &ctx_bytes) || !ctx_bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	raw_ctx = r->cache_bytes_per_rank / ctx_bytes;
	memset(est, 0, sizeof(*est));
	est->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	est->descriptor_bytes = SPARK_KV_CACHE_CAPACITY_ESTIMATE_DESCRIPTOR_BYTES;
	est->layout = r->layout;
	est->context_token_count = r->context_token_count;
	est->block_token_count = r->block_token_count;
	est->layer_count = r->layer_count;
	est->block_count_per_context = (uint32_t)blocks_per_ctx;
	est->contexts_per_rank = raw_ctx > (uint64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)raw_ctx;
	est->attention_bytes_per_token_per_layer = attn_bptl;
	est->index_key_bytes_per_token = idx_bpt;
	est->bytes_per_block_per_layer = blk_bpl;
	est->bytes_per_context_per_rank = ctx_bytes;
	est->unused_cache_bytes_per_rank = r->cache_bytes_per_rank - ((uint64_t)est->contexts_per_rank * ctx_bytes);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaInitialize(
	SparkKvCacheArena *arena, const SparkKvCacheConfiguration *cfg) {
	uint64_t def_stride, val_stride = 0u;
	uint32_t i, has_val;
	if (!arena || !cache_configuration_is_valid(cfg)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	def_stride = default_block_stride_bytes(cfg);
	has_val = configuration_has_value_payload(cfg);
	if (!cfg->key_block_stride_bytes && !def_stride) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (has_val && !cfg->value_block_stride_bytes && !def_stride) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (has_val) val_stride = cfg->value_block_stride_bytes ? cfg->value_block_stride_bytes : def_stride;
	memset(arena, 0, sizeof(*arena));
	arena->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena->descriptor_bytes = SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES;
	atomic_init(&arena->unassigned_resident_block_count, 0u);
	arena->logical_block_count = cfg->logical_block_count;
	arena->block_token_count = cfg->block_token_count;
	arena->resident_block_capacity = cfg->resident_block_capacity
		? cfg->resident_block_capacity : cfg->logical_block_count;
	arena->layer_count = cfg->layer_count;
	arena->kv_head_count = cfg->kv_head_count;
	arena->head_dim = cfg->head_dim;
	arena->bytes_per_scalar = cfg->bytes_per_scalar;
	arena->key_block_stride_bytes = cfg->key_block_stride_bytes ? cfg->key_block_stride_bytes : def_stride;
	arena->value_block_stride_bytes = val_stride;
	arena->key_device_base = (uintptr_t)cfg->key_device_base;
	arena->value_device_base = has_val ? (uintptr_t)cfg->value_device_base : 0u;
	arena->blocks = cfg->blocks;
	arena->resident_slot_logical_block_indices = cfg->resident_slot_logical_block_indices;
	arena->evict_function = cfg->evict_function;
	arena->evict_context = cfg->evict_context;
	for (i = 0u; i < arena->logical_block_count; ++i) SparkKvCacheInitializeBlock(arena, i);
	for (i = 0u; i < arena->resident_block_capacity; ++i)
		arena->resident_slot_logical_block_indices[i] = SPARK_KV_CACHE_NO_BLOCK;
	return SPARK_STATUS_OK;
}

SparkStatus KvReserveUnassignedBlocks(SparkKvCacheArena *arena, uint32_t block_count) {
	uint32_t current, next, target;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (!block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	current = atomic_load(&arena->unassigned_resident_block_count);
	for (;;) {
		if (current > arena->resident_block_capacity || block_count > arena->resident_block_capacity - current ||
			(uint64_t)arena->reserved_block_count + current + block_count > arena->resident_block_capacity)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		target = arena->resident_block_capacity - arena->reserved_block_count - current - block_count;
		if (arena->resident_block_count > target) {
			status = KvArenaTrimBlocks(arena, 0, 0u, target, 0);
			if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
		}
		next = current + block_count;
		if (atomic_compare_exchange_weak(&arena->unassigned_resident_block_count, &current, next))
			return SPARK_STATUS_OK;
	}
}

SparkStatus KvConsumeUnassignedBlocks(SparkKvCacheArena *arena, uint32_t block_count) {
	return remove_unassigned_resident_blocks(arena, block_count);
}

SparkStatus KvReleaseUnassignedBlocks(SparkKvCacheArena *arena, uint32_t block_count) {
	return remove_unassigned_resident_blocks(arena, block_count);
}

uint32_t KvCacheArenaUnassigned(const SparkKvCacheArena *arena) {
	if (!arena || arena->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		arena->descriptor_bytes != SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES)
		return 0u;
	return atomic_load(&arena->unassigned_resident_block_count);
}

SparkStatus SparkKvCacheArenaAcquireBlock(SparkKvCacheArena *arena, uint32_t *idx_out) {
	SparkKvCacheBlock *block;
	uint32_t idx;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (!idx_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	idx = arena->free_logical_block_head;
	if (idx == SPARK_KV_CACHE_NO_BLOCK) {
		*idx_out = SPARK_KV_CACHE_NO_BLOCK;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	block = &arena->blocks[idx];
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	arena->free_logical_block_head = block->free_next;
	arena->epoch += 1u;
	block->flags = SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED;
	block->reference_count = 0u;
	block->keep_priority = 0u;
	block->keep_deadline_ns = 0u;
	block->free_next = SPARK_KV_CACHE_NO_BLOCK;
	block->generation += 1u;
	block->last_used_epoch = arena->epoch;
	arena->allocated_block_count += 1u;
	*idx_out = idx;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaRecycleBlock(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) ||
		(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (block->reference_count || block->residency_reference_count ||
		(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED))
		SPARK_FAIL(SPARK_STATUS_BUSY);
	arena->epoch += 1u;
	block->flags = (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) | SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED;
	block->generation += 1u;
	block->last_used_epoch = arena->epoch;
	arena->recycled_block_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaRetainBlock(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block->reference_count += 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	arena->retained_block_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaReleaseBlockReference(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) || !block->reference_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block->reference_count -= 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	arena->released_reference_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus KvCacheArenaPin(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) ||
		!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) ||
		(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED))
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (block->residency_reference_count == UINT32_MAX) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	block->residency_reference_count += 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus KvCacheArenaUnpin(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) ||
		!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) || !block->residency_reference_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block->residency_reference_count -= 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaMarkBlockDirty(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) ||
		!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) ||
		(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED))
		SPARK_FAIL(SPARK_STATUS_BUSY);
	block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_DIRTY;
	block->flags &= ~(SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID | SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED);
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaParkResidentBlock(SparkKvCacheArena *arena, uint32_t idx) {
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!arena->evict_function && arena->blocks[idx].reference_count) SPARK_FAIL(SPARK_STATUS_BUSY);
	if (arena->blocks[idx].flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return arena_evict_resident_block(arena, &arena->blocks[idx]);
}

SparkStatus KvArenaTrimBlocks(
	SparkKvCacheArena *arena, const uint32_t *protected_indices, uint32_t protected_count,
	uint32_t target, uint32_t *evicted_out) {
	KvProtectSpec prot = {0, protected_indices, protected_count};
	return blocks_with_prefetch_protection(arena, &prot, target, evicted_out);
}

SparkStatus SparkKvCacheArenaMarkBlockResident(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) || block->residency_reference_count)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT)) {
		KvProtectSpec prot = {0, &idx, 1u};
		if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) SPARK_FAIL(SPARK_STATUS_BUSY);
		status = room_for_resident_blocks(arena, &prot, 1u);
		if (status != SPARK_STATUS_OK) return status;
		status = arena_assign_resident_slot(arena, block);
		if (status != SPARK_STATUS_OK) return status;
		arena->resident_block_count += 1u;
	}
	block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus KvArenaAdoptSlot(SparkKvCacheArena *arena, uint32_t idx, uint32_t slot) {
	SparkKvCacheBlock *block;
	uint32_t disallow = SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED |
		SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count || slot >= arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) || (block->flags & disallow))
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (block->resident_slot_index != SPARK_KV_CACHE_NO_RESIDENT_SLOT ||
		arena->resident_slot_logical_block_indices[slot] != SPARK_KV_CACHE_NO_BLOCK)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	arena->resident_slot_logical_block_indices[slot] = idx;
	block->resident_slot_index = slot;
	block->key_device_address = arena->key_device_base + (uintptr_t)(arena->key_block_stride_bytes * slot);
	block->value_device_address = arena_has_value_payload(arena)
		? arena->value_device_base + (uintptr_t)(arena->value_block_stride_bytes * slot) : 0u;
	block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	arena->resident_block_count += 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaMarkParkedBlockResident(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	KvProtectSpec prot = {0, &idx, 1u};
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) ||
		!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) || block->residency_reference_count)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) {
		arena->epoch += 1u;
		block->last_used_epoch = arena->epoch;
		return SPARK_STATUS_OK;
	}
	status = room_for_resident_blocks(arena, &prot, 1u);
	if (status != SPARK_STATUS_OK) return status;
	status = arena_assign_resident_slot(arena, block);
	if (status != SPARK_STATUS_OK) return status;
	arena->resident_block_count += 1u;
	block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	if (block->restore_count != UINT32_MAX) block->restore_count += 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

uint32_t SparkKvCacheArenaBlockIsParkable(const SparkKvCacheArena *arena, uint32_t idx) {
	const SparkKvCacheBlock *b;
	uint32_t req = SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	uint32_t bad = SPARK_KV_CACHE_BLOCK_FLAG_SHARED | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
	if (!arena || idx >= arena->logical_block_count) return 0u;
	b = &arena->blocks[idx];
	if ((b->flags & req) != req || (b->flags & bad) || b->residency_reference_count) return 0u;
	if (!arena->evict_function && b->reference_count) return 0u;
	return 1u;
}

SparkStatus SparkKvCacheArenaSetSharedWindow(
	SparkKvCacheArena *arena, uint32_t shared_page_base, uint32_t shared_page_count) {
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (arena->shared_block_count) SPARK_FAIL(SPARK_STATUS_BUSY);
	if (shared_page_base < arena->resident_block_capacity ||
		(uint64_t)shared_page_base + shared_page_count > UINT32_MAX - 1u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	arena->shared_page_base = shared_page_base;
	arena->shared_page_count = shared_page_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaAdoptSharedBlock(
	SparkKvCacheArena *arena, uint32_t window_slot, uint32_t *idx_out) {
	SparkKvCacheBlock *block;
	uint32_t idx, physical;
	SparkStatus status;
	if (!idx_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*idx_out = SPARK_KV_CACHE_NO_BLOCK;
	status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (window_slot >= arena->shared_page_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkKvCacheArenaAcquireBlock(arena, &idx);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	physical = arena->shared_page_base + window_slot;
	block = &arena->blocks[idx];
	block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_SHARED;
	block->resident_slot_index = physical;
	block->key_device_address = arena->key_device_base + (uintptr_t)((uint64_t)physical * arena->key_block_stride_bytes);
	block->value_device_address = arena->value_device_base
		? arena->value_device_base + (uintptr_t)((uint64_t)physical * arena->value_block_stride_bytes) : 0u;
	arena->shared_block_count++;
	*idx_out = idx;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaFreeBlock(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) return SPARK_STATUS_OK;
	if (block->reference_count || block->residency_reference_count ||
		(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED))
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) {
		(void)arena_release_resident_slot(arena, block);
		if (!arena->shared_block_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		arena->shared_block_count -= 1u;
	} else if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) {
		status = arena_release_resident_slot(arena, block);
		if (status != SPARK_STATUS_OK) return status;
		if (!arena->resident_block_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		arena->resident_block_count -= 1u;
	}
	arena->epoch += 1u;
	block->flags = 0u;
	block->keep_priority = 0u;
	block->keep_deadline_ns = 0u;
	block->generation += 1u;
	block->last_used_epoch = arena->epoch;
	block->free_next = arena->free_logical_block_head;
	arena->free_logical_block_head = idx;
	return SPARK_STATUS_OK;
}

SparkStatus KvArenaMarkNon(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *block;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) || block->residency_reference_count)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) return arena_evict_resident_block(arena, block);
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus KvPrefetchSourceBlocks(
	SparkKvCacheArena *arena, const SparkKvCachePrefetchSourceBlock *source_blocks,
	uint32_t source_block_count, uint32_t lane_count, SparkKvCachePrefetchPlan *plan) {
	uint32_t i;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (!plan || !lane_count || lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (source_block_count && !source_blocks)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	cache_prefetch_plan_initialize(plan, lane_count, source_block_count);
	for (i = 0u; i < source_block_count; ++i) {
		status = kv_prefetch_add_one(arena, &source_blocks[i], plan);
		if (status != SPARK_STATUS_OK) {
			(void)KvArenaCancelPrefetch(arena, plan);
			return status;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus KvArenaBuildPrefetch(
	SparkKvCacheArena *arena, const uint32_t *indices, uint32_t count,
	uint32_t lane_count, SparkKvCachePrefetchPlan *plan) {
	SparkKvCachePrefetchSourceBlock source_blocks[SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY];
	uint32_t i;
	if (count > SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (count && !indices) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (i = 0u; i < count; ++i)
		initialize_from_logical_block(&source_blocks[i], indices[i], arena_has_value_payload(arena));
	return KvPrefetchSourceBlocks(arena, count ? source_blocks : 0, count, lane_count, plan);
}

SparkStatus KvPrefetchCursorInitialize(SparkKvCachePrefetchCursor *cursor, uint32_t logical_block_count) {
	if (!cursor) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(cursor, 0, sizeof(*cursor));
	cursor->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	cursor->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_CURSOR_DESCRIPTOR_BYTES;
	cursor->logical_block_count = logical_block_count;
	return SPARK_STATUS_OK;
}

SparkStatus KvBuildNextPrefetch(
	SparkKvCacheArena *arena, const uint32_t *indices, uint32_t lane_count,
	SparkKvCachePrefetchCursor *cursor, SparkKvCachePrefetchPlan *plan) {
	uint32_t rem, chunk;
	SparkStatus status;
	if (!cursor || !plan || cursor->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		cursor->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_CURSOR_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cursor->next_logical_block_index > cursor->logical_block_count ||
		(cursor->logical_block_count && !indices))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rem = cursor->logical_block_count - cursor->next_logical_block_index;
	chunk = rem > SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY ? SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY : rem;
	status = KvArenaBuildPrefetch(
		arena, chunk ? indices + cursor->next_logical_block_index : 0, chunk, lane_count, plan);
	if (status == SPARK_STATUS_OK) cursor->next_logical_block_index += chunk;
	return status;
}

SparkStatus KvPrefetchProtectedBlocks(
	SparkKvCacheArena *arena, const SparkKvCachePrefetchPlan *plan,
	const uint32_t *protected_indices, uint32_t protected_count) {
	uint32_t i;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	status = cache_validate_prefetch_plan(plan);
	if (status != SPARK_STATUS_OK) return status;
	if (protected_count && !protected_indices) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (i = 0u; i < plan->prefetch_block_count; ++i) {
		status = arena_validate_plan_block(arena, &plan->blocks[i]);
		if (status != SPARK_STATUS_OK) return status;
	}
	for (i = 0u; i < plan->prefetch_block_count; ++i) {
		SparkKvCacheBlock *b = &arena->blocks[plan->blocks[i].logical_block_index];
		if (!(b->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT)) {
			if (!arena->reserved_block_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			arena->reserved_block_count -= 1u;
			arena->resident_block_count += 1u;
			b->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
			b->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
		}
		b->flags |= SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
		b->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_DIRTY;
		b->residency_reference_count -= 1u;
		arena->epoch += 1u;
		b->last_used_epoch = arena->epoch;
	}
	return SPARK_STATUS_OK;
}

SparkStatus KvArenaMarkPrefetch(SparkKvCacheArena *arena, const SparkKvCachePrefetchPlan *plan) {
	return KvPrefetchProtectedBlocks(arena, plan, 0, 0u);
}

SparkStatus KvArenaCancelPrefetch(SparkKvCacheArena *arena, const SparkKvCachePrefetchPlan *plan) {
	uint32_t i;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	status = cache_validate_prefetch_plan(plan);
	if (status != SPARK_STATUS_OK) return status;
	for (i = 0u; i < plan->prefetch_block_count; ++i) {
		status = arena_validate_plan_block(arena, &plan->blocks[i]);
		if (status != SPARK_STATUS_OK) return status;
	}
	for (i = 0u; i < plan->prefetch_block_count; ++i) {
		SparkKvCacheBlock *b = &arena->blocks[plan->blocks[i].logical_block_index];
		b->residency_reference_count -= 1u;
		if (!(b->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) && !b->residency_reference_count) {
			if (!arena->reserved_block_count) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			arena->reserved_block_count -= 1u;
			b->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
			status = arena_release_resident_slot(arena, b);
			if (status != SPARK_STATUS_OK) return status;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus KvCacheArenaResolve(
	const SparkKvCacheArena *arena, uint32_t idx, SparkKvCacheBlockView *view) {
	const SparkKvCacheBlock *b;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (idx >= arena->logical_block_count || !view) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	b = &arena->blocks[idx];
	if (!(b->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	memset(view, 0, sizeof(*view));
	view->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	view->descriptor_bytes = SPARK_KV_CACHE_BLOCK_VIEW_DESCRIPTOR_BYTES;
	view->logical_block_index = idx;
	view->resident_slot_index = b->resident_slot_index;
	view->flags = b->flags;
	view->token_capacity = arena->block_token_count;
	view->layer_count = arena->layer_count;
	view->kv_head_count = arena->kv_head_count;
	view->head_dim = arena->head_dim;
	view->bytes_per_scalar = arena->bytes_per_scalar;
	view->generation = b->generation;
	view->key_block_stride_bytes = arena->key_block_stride_bytes;
	view->value_block_stride_bytes = arena->value_block_stride_bytes;
	view->key_device_address = b->key_device_address;
	view->value_device_address = b->value_device_address;
	return SPARK_STATUS_OK;
}

SparkStatus CacheArenaUnpin(SparkKvCacheArena *arena, const uint32_t *indices, uint32_t count) {
	uint32_t page;
	SparkStatus status, result = SparkKvCacheArenaValidate(arena);
	if (result != SPARK_STATUS_OK) return result;
	if (count && !indices) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (page = 0u; page < count; page++) {
		status = KvCacheArenaUnpin(arena, indices[page]);
		if (result == SPARK_STATUS_OK && status != SPARK_STATUS_OK) result = status;
	}
	return result;
}

static uint32_t kv_resolved_slot_valid(const SparkKvCacheArena *arena, const SparkKvCacheBlockView *v) {
	if (v->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED)
		return v->resident_slot_index >= arena->shared_page_base &&
			v->resident_slot_index < arena->shared_page_base + arena->shared_page_count;
	return v->resident_slot_index < arena->resident_block_capacity;
}

SparkStatus CacheArenaPin(
	SparkKvCacheArena *arena, const uint32_t *indices, uint32_t count, uint32_t *slots_out) {
	SparkKvCacheBlockView view;
	uint32_t page, pinned = 0u;
	uint64_t bytes;
	uintptr_t input, output;
	SparkStatus status, rollback;
	status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) SPARK_RETURN(status);
	if (!count) return SPARK_STATUS_OK;
	if (!indices || !slots_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	input = (uintptr_t)indices;
	output = (uintptr_t)slots_out;
	bytes = (uint64_t)count * sizeof(uint32_t);
	if ((input <= output ? output - input : input - output) < bytes) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (page = 0u; page < count; page++) {
		status = KvCacheArenaPin(arena, indices[page]);
		if (status != SPARK_STATUS_OK) break;
		pinned++;
		status = KvCacheArenaResolve(arena, indices[page], &view);
		if (status != SPARK_STATUS_OK) break;
		if (!kv_resolved_slot_valid(arena, &view)) {
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
		slots_out[page] = view.resident_slot_index;
	}
	if (status == SPARK_STATUS_OK) SPARK_RETURN(status);
	rollback = CacheArenaUnpin(arena, indices, pinned);
	return rollback == SPARK_STATUS_OK ? status : rollback;
}

SparkStatus SparkKvCacheArenaReset(SparkKvCacheArena *arena) {
	uint32_t i;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	for (i = 0u; i < arena->logical_block_count; ++i) SparkKvCacheInitializeBlock(arena, i);
	for (i = 0u; i < arena->resident_block_capacity; ++i)
		arena->resident_slot_logical_block_indices[i] = SPARK_KV_CACHE_NO_BLOCK;
	arena->free_logical_block_head = 0u;
	arena->next_resident_slot_scan = 0u;
	arena->epoch = 0u;
	arena->allocated_block_count = 0u;
	arena->recycled_block_count = 0u;
	arena->resident_block_count = 0u;
	arena->reserved_block_count = 0u;
	atomic_store(&arena->unassigned_resident_block_count, 0u);
	arena->retained_block_count = 0u;
	arena->released_reference_count = 0u;
	arena->shared_block_count = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus KvPrefetchBackendInitialize(
	SparkKvCacheAsyncPrefetchBackend *b, const SparkKvCacheAsyncPrefetchBackendConfiguration *c) {
	uint32_t i;
	SparkStatus status = prefetch_backend_validate_configuration(c);
	if (!b) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (status != SPARK_STATUS_OK) return status;
	memset(b, 0, sizeof(*b));
	b->abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
	b->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_DESCRIPTOR_BYTES;
	b->flags = c->flags;
	b->lane_count = c->lane_count;
	b->max_inflight_prefetch_count = c->max_inflight_prefetch_count;
	b->logical_block_count = c->logical_block_count;
	b->source_entry_count = c->source_entry_count;
	b->blocks_per_poll = c->blocks_per_poll ? c->blocks_per_poll : c->lane_count;
	b->key_source_stride_bytes = c->key_source_stride_bytes;
	b->value_source_stride_bytes = c->value_source_stride_bytes;
	b->key_transfer_bytes = c->key_transfer_bytes;
	b->value_transfer_bytes = c->value_transfer_bytes;
	b->key_source_base = c->key_source_base;
	b->value_source_base = c->value_source_base;
	b->source_entries = c->source_entries;
	b->key_file_descriptor = c->key_file_descriptor;
	b->value_file_descriptor = c->value_file_descriptor;
	for (i = 0u; i < SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY; ++i) {
		b->requests[i].abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
		b->requests[i].descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_REQUEST_DESCRIPTOR_BYTES;
	}
	return SPARK_STATUS_OK;
}

SparkStatus KvPrefetchBackendStart(
	void *context, uint64_t prefetch_id, const SparkKvCachePrefetchPlan *plan) {
	SparkKvCacheAsyncPrefetchBackend *b = (SparkKvCacheAsyncPrefetchBackend *)context;
	SparkKvCacheAsyncPrefetchRequest *req;
	SparkStatus status = async_prefetch_backend_validate(b);
	if (status != SPARK_STATUS_OK) return status;
	if (!prefetch_id || cache_validate_prefetch_plan(plan) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (prefetch_backend_find_request(b, prefetch_id)) SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	req = backend_find_free_request(b);
	if (!req) SPARK_FAIL(SPARK_STATUS_BUSY);
	memset(req, 0, sizeof(*req));
	req->abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
	req->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_REQUEST_DESCRIPTOR_BYTES;
	req->active = 1u;
	req->prefetch_id = prefetch_id;
	req->terminal_status = SPARK_STATUS_BUSY;
	req->prefetch_plan = *plan;
	b->started_prefetch_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus KvPrefetchBackendPoll(
	void *context, uint64_t prefetch_id, const SparkKvCachePrefetchPlan *plan) {
	SparkKvCacheAsyncPrefetchBackend *b = (SparkKvCacheAsyncPrefetchBackend *)context;
	SparkKvCacheAsyncPrefetchRequest *req;
	SparkStatus status = async_prefetch_backend_validate(b);
	uint32_t processed = 0u;
	if (status != SPARK_STATUS_OK) return status;
	if (!prefetch_id || !plan) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	req = prefetch_backend_find_request(b, prefetch_id);
	if (!req) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (req->prefetch_plan.prefetch_block_count != plan->prefetch_block_count ||
		req->prefetch_plan.lane_count != plan->lane_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while (req->completed_block_count < req->prefetch_plan.prefetch_block_count && processed < b->blocks_per_poll) {
		status = backend_copy_one_block(b, &req->prefetch_plan.blocks[req->completed_block_count]);
		if (status != SPARK_STATUS_OK) {
			b->failed_prefetch_count += 1u;
			prefetch_backend_clear_request(req);
			return status;
		}
		req->completed_block_count += 1u;
		processed += 1u;
	}
	if (req->completed_block_count < req->prefetch_plan.prefetch_block_count) {
		b->busy_poll_count += 1u;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	b->completed_prefetch_count += 1u;
	prefetch_backend_clear_request(req);
	return SPARK_STATUS_OK;
}
