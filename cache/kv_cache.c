#include "kv_cache_prefetch.h"

SparkStatus SparkKvCacheEstimateCapacity(const SparkKvCacheCapacityRequest *request,
	SparkKvCacheCapacityEstimate *estimate)
{
	uint64_t attn_tok = 0u;
	uint64_t idx_tok = 0u;
	uint64_t blocks_ctx;
	uint64_t bytes_blk = 0u;
	uint64_t ctx_layers = 0u;
	uint64_t attn_ctx = 0u;
	uint64_t idx_ctx = 0u;
	uint64_t bytes_ctx = 0u;
	uint64_t raw_ctx;
	SparkStatus st;
	if (kvc_cap_req_valid(request, estimate) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = kvc_attn_bytes(request, &attn_tok);
	if (st != SPARK_STATUS_OK)
		return st;
	st = kvc_index_bytes(request, &idx_tok);
	if (st != SPARK_STATUS_OK)
		return st;
	blocks_ctx = SparkCeilDivU64((uint64_t)request->context_token_count,
		(uint64_t)request->block_token_count);
	if (__builtin_mul_overflow((uint64_t)request->block_token_count, attn_tok, &bytes_blk) ||
		__builtin_mul_overflow((uint64_t)request->context_token_count,
		(uint64_t)request->layer_count, &ctx_layers))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow(ctx_layers, attn_tok, &attn_ctx) ||
		__builtin_mul_overflow((uint64_t)request->context_token_count, idx_tok, &idx_ctx) ||
		__builtin_add_overflow(attn_ctx, idx_ctx, &bytes_ctx) || bytes_ctx == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	raw_ctx = request->cache_bytes_per_rank / bytes_ctx;
	memset(estimate, 0, sizeof(*estimate));
	estimate->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	estimate->descriptor_bytes = SPARK_KV_CACHE_CAPACITY_ESTIMATE_DESCRIPTOR_BYTES;
	estimate->layout = request->layout;
	estimate->context_token_count = request->context_token_count;
	estimate->block_token_count = request->block_token_count;
	estimate->layer_count = request->layer_count;
	estimate->block_count_per_context = (uint32_t)blocks_ctx;
	estimate->contexts_per_rank = raw_ctx > (uint64_t)UINT32_MAX
		? UINT32_MAX : (uint32_t)raw_ctx;
	estimate->attention_bytes_per_token_per_layer = attn_tok;
	estimate->index_key_bytes_per_token = idx_tok;
	estimate->bytes_per_block_per_layer = bytes_blk;
	estimate->bytes_per_context_per_rank = bytes_ctx;
	estimate->unused_cache_bytes_per_rank = request->cache_bytes_per_rank -
		((uint64_t)estimate->contexts_per_rank * bytes_ctx);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvCacheArenaInitialize(SparkKvCacheArena *arena,
	const SparkKvCacheConfiguration *cfg)
{
	uint64_t def_stride;
	uint32_t has_val;
	uint32_t idx;
	if (arena == 0 || kvc_cfg_valid(cfg) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	def_stride = kvc_default_stride(cfg);
	has_val = kvc_cfg_has_value(cfg);
	if (cfg->key_block_stride_bytes == 0u && def_stride == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (has_val != 0u && cfg->value_block_stride_bytes == 0u && def_stride == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(arena, 0, sizeof(*arena));
	arena->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena->descriptor_bytes = SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES;
	atomic_init(&arena->unassigned_resident_block_count, 0u);
	arena->logical_block_count = cfg->logical_block_count;
	arena->block_token_count = cfg->block_token_count;
	arena->resident_block_capacity = cfg->resident_block_capacity != 0u
		? cfg->resident_block_capacity : cfg->logical_block_count;
	arena->layer_count = cfg->layer_count;
	arena->kv_head_count = cfg->kv_head_count;
	arena->head_dim = cfg->head_dim;
	arena->bytes_per_scalar = cfg->bytes_per_scalar;
	arena->key_block_stride_bytes = cfg->key_block_stride_bytes != 0u
		? cfg->key_block_stride_bytes : def_stride;
	if (has_val != 0u) {
		arena->value_block_stride_bytes = cfg->value_block_stride_bytes != 0u
			? cfg->value_block_stride_bytes : def_stride;
		arena->value_device_base = (uintptr_t)cfg->value_device_base;
	}
	arena->key_device_base = (uintptr_t)cfg->key_device_base;
	arena->blocks = cfg->blocks;
	arena->resident_slot_logical_block_indices = cfg->resident_slot_logical_block_indices;
	arena->evict_function = cfg->evict_function;
	arena->evict_context = cfg->evict_context;
	for (idx = 0u; idx < arena->logical_block_count; ++idx)
		kvc_init_block(arena, idx);
	for (idx = 0u; idx < arena->resident_block_capacity; ++idx)
		arena->resident_slot_logical_block_indices[idx] = SPARK_KV_CACHE_NO_BLOCK;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaReserveUnassigned(SparkKvCacheArena *arena, uint32_t block_count)
{
	uint32_t cur;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (block_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	cur = atomic_load(&arena->unassigned_resident_block_count);
	for (;;) {
		uint64_t held = (uint64_t)arena->reserved_block_count + cur + block_count;
		uint32_t target;
		uint32_t next;
		if (cur > arena->resident_block_capacity ||
			held > arena->resident_block_capacity)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		target = arena->resident_block_capacity - (uint32_t)held;
		if (arena->resident_block_count > target) {
			st = kvc_trim_guarded(arena, 0, target, 0);
			if (st != SPARK_STATUS_OK)
				SPARK_RETURN(st);
		}
		next = cur + block_count;
		if (atomic_compare_exchange_weak(&arena->unassigned_resident_block_count, &cur, next))
			return SPARK_STATUS_OK;
	}
}

static SparkStatus kvc_remove_unassigned(SparkKvCacheArena *arena, uint32_t block_count)
{
	uint32_t cur;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (block_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	cur = atomic_load(&arena->unassigned_resident_block_count);
	for (;;) {
		uint32_t next;
		if (cur < block_count)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		next = cur - block_count;
		if (atomic_compare_exchange_weak(&arena->unassigned_resident_block_count, &cur, next))
			return SPARK_STATUS_OK;
	}
}

SparkStatus SparkKvArenaConsumeUnassigned(SparkKvCacheArena *arena, uint32_t block_count)
{
	return kvc_remove_unassigned(arena, block_count);
}

SparkStatus SparkKvArenaReleaseUnassigned(SparkKvCacheArena *arena, uint32_t block_count)
{
	return kvc_remove_unassigned(arena, block_count);
}

uint32_t SparkKvArenaUnassignedCount(const SparkKvCacheArena *arena)
{
	if (arena == 0 || arena->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		arena->descriptor_bytes != SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES)
		return 0u;
	return atomic_load(&arena->unassigned_resident_block_count);
}

SparkStatus SparkKvArenaAcquireBlock(SparkKvCacheArena *arena, uint32_t *idx_out)
{
	SparkKvCacheBlock *blk;
	uint32_t idx;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (idx_out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	idx = arena->free_logical_block_head;
	if (idx == SPARK_KV_CACHE_NO_BLOCK) {
		*idx_out = SPARK_KV_CACHE_NO_BLOCK;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	blk = &arena->blocks[idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) != 0u)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	arena->free_logical_block_head = blk->free_next;
	arena->epoch += 1u;
	blk->flags = SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED;
	blk->reference_count = 0u;
	blk->keep_priority = 0u;
	blk->keep_deadline_ns = 0u;
	blk->free_next = SPARK_KV_CACHE_NO_BLOCK;
	blk->generation += 1u;
	blk->last_used_epoch = arena->epoch;
	arena->allocated_block_count += 1u;
	*idx_out = idx;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaRecycleBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (blk->reference_count != 0u || blk->residency_reference_count != 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	arena->epoch += 1u;
	blk->flags &= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED;
	blk->generation += 1u;
	blk->last_used_epoch = arena->epoch;
	arena->recycled_block_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaRetainBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk->reference_count += 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	arena->retained_block_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaReleaseRef(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		blk->reference_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk->reference_count -= 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	arena->released_reference_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaPinBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (blk->residency_reference_count == UINT32_MAX)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	blk->residency_reference_count += 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaUnpinBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
		blk->residency_reference_count == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk->residency_reference_count -= 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaMarkDirty(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_DIRTY;
	blk->flags &= ~(SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID |
		SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED);
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaParkBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (arena->evict_function == 0 && arena->blocks[blk_idx].reference_count != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if ((arena->blocks[blk_idx].flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return kvc_evict_block(arena, &arena->blocks[blk_idx]);
}

SparkStatus SparkKvArenaTrimBlocks(SparkKvCacheArena *arena,
	const uint32_t *protected_indices, uint32_t protected_count,
	uint32_t target_count, uint32_t *evicted_out)
{
	KvEvictGuard guard = { 0, protected_indices, protected_count };
	return kvc_trim_guarded(arena, &guard, target_count, evicted_out);
}

SparkStatus SparkKvArenaMarkResident(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
		blk->residency_reference_count != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u) {
		KvEvictGuard guard = { 0, &blk_idx, 1u };
		if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u)
			SPARK_FAIL(SPARK_STATUS_BUSY);
		st = kvc_make_room(arena, &guard, 1u);
		if (st != SPARK_STATUS_OK)
			return st;
		st = kvc_assign_slot(arena, blk);
		if (st != SPARK_STATUS_OK)
			return st;
		arena->resident_block_count += 1u;
	}
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaAdoptSlot(SparkKvCacheArena *arena,
	uint32_t blk_idx, uint32_t slot_idx)
{
	SparkKvCacheBlock *blk;
	uint32_t busy_mask = SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT |
		SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED |
		SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count || slot_idx >= arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & busy_mask) != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (blk->resident_slot_index != SPARK_KV_CACHE_NO_RESIDENT_SLOT ||
		arena->resident_slot_logical_block_indices[slot_idx] != SPARK_KV_CACHE_NO_BLOCK)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	arena->resident_slot_logical_block_indices[slot_idx] = blk_idx;
	blk->resident_slot_index = slot_idx;
	blk->key_device_address = arena->key_device_base +
		(uintptr_t)(arena->key_block_stride_bytes * slot_idx);
	blk->value_device_address = kvc_arena_has_value(arena) != 0u
		? arena->value_device_base + (uintptr_t)(arena->value_block_stride_bytes * slot_idx)
		: 0u;
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	arena->resident_block_count += 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaRestoreParked(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	KvEvictGuard guard = { 0, &blk_idx, 1u };
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
		blk->residency_reference_count != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u) {
		arena->epoch += 1u;
		blk->last_used_epoch = arena->epoch;
		return SPARK_STATUS_OK;
	}
	st = kvc_make_room(arena, &guard, 1u);
	if (st != SPARK_STATUS_OK)
		return st;
	st = kvc_assign_slot(arena, blk);
	if (st != SPARK_STATUS_OK)
		return st;
	arena->resident_block_count += 1u;
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	if (blk->restore_count != UINT32_MAX)
		blk->restore_count += 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

uint32_t SparkKvArenaIsParkable(const SparkKvCacheArena *arena, uint32_t blk_idx)
{
	const SparkKvCacheBlock *blk;
	uint32_t locked_mask = SPARK_KV_CACHE_BLOCK_FLAG_SHARED |
		SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
	if (arena == 0 || blk_idx >= arena->logical_block_count)
		return 0u;
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u)
		return 0u;
	if ((blk->flags & locked_mask) != 0u || blk->residency_reference_count != 0u)
		return 0u;
	if (arena->evict_function == 0 && blk->reference_count != 0u)
		return 0u;
	return 1u;
}

SparkStatus SparkKvArenaSetWindow(SparkKvCacheArena *arena,
	uint32_t page_base, uint32_t page_count)
{
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (arena->shared_block_count != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if (page_base < arena->resident_block_capacity ||
		(uint64_t)page_base + page_count > UINT32_MAX - 1u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	arena->shared_page_base = page_base;
	arena->shared_page_count = page_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaAdoptShared(SparkKvCacheArena *arena,
	uint32_t window_slot, uint32_t *idx_out)
{
	SparkKvCacheBlock *blk;
	uint32_t idx;
	uint32_t phys;
	SparkStatus st;
	if (idx_out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*idx_out = SPARK_KV_CACHE_NO_BLOCK;
	st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (window_slot >= arena->shared_page_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = SparkKvArenaAcquireBlock(arena, &idx);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	phys = arena->shared_page_base + window_slot;
	blk = &arena->blocks[idx];
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_SHARED;
	blk->resident_slot_index = phys;
	blk->key_device_address = arena->key_device_base +
		(uintptr_t)((uint64_t)phys * arena->key_block_stride_bytes);
	blk->value_device_address = arena->value_device_base != 0u
		? arena->value_device_base +
		  (uintptr_t)((uint64_t)phys * arena->value_block_stride_bytes)
		: 0u;
	arena->shared_block_count++;
	*idx_out = idx;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaFreeBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u)
		return SPARK_STATUS_OK;
	if (blk->reference_count != 0u || blk->residency_reference_count != 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u) {
		(void)kvc_release_slot(arena, blk);
		if (arena->shared_block_count == 0u)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		arena->shared_block_count -= 1u;
	} else if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u) {
		st = kvc_release_slot(arena, blk);
		if (st != SPARK_STATUS_OK)
			return st;
		if (arena->resident_block_count == 0u)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		arena->resident_block_count -= 1u;
	}
	arena->epoch += 1u;
	blk->flags = 0u;
	blk->keep_priority = 0u;
	blk->keep_deadline_ns = 0u;
	blk->generation += 1u;
	blk->last_used_epoch = arena->epoch;
	blk->free_next = arena->free_logical_block_head;
	arena->free_logical_block_head = blk_idx;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaEvictBlock(SparkKvCacheArena *arena, uint32_t blk_idx)
{
	SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
		blk->residency_reference_count != 0u)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u)
		return kvc_evict_block(arena, blk);
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaPlanSources(SparkKvCacheArena *arena,
	const SparkKvCachePrefetchSourceBlock *sources, uint32_t count,
	uint32_t lane_count, SparkKvCachePrefetchPlan *plan)
{
	uint32_t idx;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (plan == 0 || lane_count == 0u || lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (count != 0u && sources == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	kvc_plan_init(plan, lane_count, count);
	for (idx = 0u; idx < count; ++idx) {
		st = kvc_plan_one_source(arena, &sources[idx], plan);
		if (st != SPARK_STATUS_OK) {
			(void)SparkKvArenaCancelPlan(arena, plan);
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaBuildPlan(SparkKvCacheArena *arena,
	const uint32_t *indices, uint32_t count,
	uint32_t lane_count, SparkKvCachePrefetchPlan *plan)
{
	SparkKvCachePrefetchSourceBlock sources[SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY];
	uint32_t has_val = kvc_arena_has_value(arena);
	uint32_t idx;
	if (count > SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (count != 0u && indices == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (idx = 0u; idx < count; ++idx)
		kvc_source_from_block(&sources[idx], indices[idx], has_val);
	return SparkKvArenaPlanSources(arena, count != 0u ? sources : 0, count, lane_count, plan);
}

SparkStatus SparkKvPrefetchCursorInit(SparkKvCachePrefetchCursor *cursor,
	uint32_t block_count)
{
	if (cursor == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(cursor, 0, sizeof(*cursor));
	cursor->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	cursor->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_CURSOR_DESCRIPTOR_BYTES;
	cursor->logical_block_count = block_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaNextPlan(SparkKvCacheArena *arena,
	const uint32_t *indices, uint32_t lane_count,
	SparkKvCachePrefetchCursor *cursor, SparkKvCachePrefetchPlan *plan)
{
	uint32_t rem;
	uint32_t chunk;
	SparkStatus st;
	if (cursor == 0 || plan == 0 || cursor->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		cursor->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_CURSOR_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cursor->next_logical_block_index > cursor->logical_block_count ||
		(cursor->logical_block_count != 0u && indices == 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rem = cursor->logical_block_count - cursor->next_logical_block_index;
	chunk = rem > SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY
		? SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY : rem;
	st = SparkKvArenaBuildPlan(arena,
		chunk != 0u ? indices + cursor->next_logical_block_index : 0,
		chunk, lane_count, plan);
	if (st == SPARK_STATUS_OK)
		cursor->next_logical_block_index += chunk;
	return st;
}

SparkStatus SparkKvArenaCommitGuarded(SparkKvCacheArena *arena,
	const SparkKvCachePrefetchPlan *plan,
	const uint32_t *protected_indices, uint32_t protected_count)
{
	uint32_t idx;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	st = kvc_validate_plan(plan);
	if (st != SPARK_STATUS_OK)
		return st;
	if (protected_count != 0u && protected_indices == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (idx = 0u; idx < plan->prefetch_block_count; ++idx) {
		st = kvc_validate_plan_block(arena, &plan->blocks[idx]);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	for (idx = 0u; idx < plan->prefetch_block_count; ++idx) {
		SparkKvCacheBlock *blk = &arena->blocks[plan->blocks[idx].logical_block_index];
		if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u) {
			if (arena->reserved_block_count == 0u)
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			arena->reserved_block_count -= 1u;
			arena->resident_block_count += 1u;
			blk->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
			blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
		}
		blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
		blk->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_DIRTY;
		blk->residency_reference_count -= 1u;
		arena->epoch += 1u;
		blk->last_used_epoch = arena->epoch;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaCommitPlan(SparkKvCacheArena *arena,
	const SparkKvCachePrefetchPlan *plan)
{
	return SparkKvArenaCommitGuarded(arena, plan, 0, 0u);
}

SparkStatus SparkKvArenaCancelPlan(SparkKvCacheArena *arena,
	const SparkKvCachePrefetchPlan *plan)
{
	uint32_t idx;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	st = kvc_validate_plan(plan);
	if (st != SPARK_STATUS_OK)
		return st;
	for (idx = 0u; idx < plan->prefetch_block_count; ++idx) {
		st = kvc_validate_plan_block(arena, &plan->blocks[idx]);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	for (idx = 0u; idx < plan->prefetch_block_count; ++idx) {
		SparkKvCacheBlock *blk = &arena->blocks[plan->blocks[idx].logical_block_index];
		blk->residency_reference_count -= 1u;
		if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u &&
			blk->residency_reference_count == 0u) {
			if (arena->reserved_block_count == 0u)
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			arena->reserved_block_count -= 1u;
			blk->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
			st = kvc_release_slot(arena, blk);
			if (st != SPARK_STATUS_OK)
				return st;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaResolveBlock(const SparkKvCacheArena *arena,
	uint32_t blk_idx, SparkKvCacheBlockView *view)
{
	const SparkKvCacheBlock *blk;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if (blk_idx >= arena->logical_block_count || view == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	blk = &arena->blocks[blk_idx];
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	memset(view, 0, sizeof(*view));
	view->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	view->descriptor_bytes = SPARK_KV_CACHE_BLOCK_VIEW_DESCRIPTOR_BYTES;
	view->logical_block_index = blk_idx;
	view->resident_slot_index = blk->resident_slot_index;
	view->flags = blk->flags;
	view->token_capacity = arena->block_token_count;
	view->layer_count = arena->layer_count;
	view->kv_head_count = arena->kv_head_count;
	view->head_dim = arena->head_dim;
	view->bytes_per_scalar = arena->bytes_per_scalar;
	view->generation = blk->generation;
	view->key_block_stride_bytes = arena->key_block_stride_bytes;
	view->value_block_stride_bytes = arena->value_block_stride_bytes;
	view->key_device_address = blk->key_device_address;
	view->value_device_address = blk->value_device_address;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvArenaUnpinTable(SparkKvCacheArena *arena,
	const uint32_t *indices, uint32_t count)
{
	uint32_t page;
	SparkStatus res = kvc_arena_validate(arena);
	if (res != SPARK_STATUS_OK)
		return res;
	if (count != 0u && indices == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (page = 0u; page < count; page++) {
		SparkStatus st = SparkKvArenaUnpinBlock(arena, indices[page]);
		if (res == SPARK_STATUS_OK && st != SPARK_STATUS_OK)
			res = st;
	}
	return res;
}

static uint32_t kvc_slot_in_bounds(const SparkKvCacheArena *arena,
	const SparkKvCacheBlockView *view)
{
	if ((view->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u) {
		uint64_t end = (uint64_t)arena->shared_page_base + arena->shared_page_count;
		return (view->resident_slot_index >= arena->shared_page_base &&
			(uint64_t)view->resident_slot_index < end) ? 1u : 0u;
	}
	return view->resident_slot_index < arena->resident_block_capacity ? 1u : 0u;
}

SparkStatus SparkKvArenaPinTable(SparkKvCacheArena *arena,
	const uint32_t *indices, uint32_t count, uint32_t *slots_out)
{
	SparkKvCacheBlockView view;
	uint32_t page;
	uint32_t pinned = 0u;
	uintptr_t in_addr;
	uintptr_t out_addr;
	uint64_t span_bytes;
	SparkStatus st = kvc_arena_validate(arena);
	SparkStatus rb;
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	if (count == 0u)
		return SPARK_STATUS_OK;
	if (indices == 0 || slots_out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	in_addr = (uintptr_t)indices;
	out_addr = (uintptr_t)slots_out;
	span_bytes = (uint64_t)count * sizeof(*indices);
	if ((in_addr <= out_addr ? out_addr - in_addr : in_addr - out_addr) < span_bytes)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (page = 0u; page < count; page++) {
		st = SparkKvArenaPinBlock(arena, indices[page]);
		if (st != SPARK_STATUS_OK)
			break;
		pinned++;
		st = SparkKvArenaResolveBlock(arena, indices[page], &view);
		if (st != SPARK_STATUS_OK)
			break;
		if (kvc_slot_in_bounds(arena, &view) == 0u) {
			st = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
		slots_out[page] = view.resident_slot_index;
	}
	if (st == SPARK_STATUS_OK)
		SPARK_RETURN(st);
	rb = SparkKvArenaUnpinTable(arena, indices, pinned);
	return rb == SPARK_STATUS_OK ? st : rb;
}

SparkStatus SparkKvCacheArenaReset(SparkKvCacheArena *arena)
{
	uint32_t idx;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	for (idx = 0u; idx < arena->logical_block_count; ++idx)
		kvc_init_block(arena, idx);
	for (idx = 0u; idx < arena->resident_block_capacity; ++idx)
		arena->resident_slot_logical_block_indices[idx] = SPARK_KV_CACHE_NO_BLOCK;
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

SparkStatus SparkKvPrefetchBackendInit(SparkKvCacheAsyncPrefetchBackend *be,
	const SparkKvCacheAsyncPrefetchBackendConfiguration *cfg)
{
	uint32_t idx;
	SparkStatus st = kvc_backend_cfg_valid(cfg);
	if (be == 0 || st != SPARK_STATUS_OK)
		return be == 0 ? SPARK_STATUS_INVALID_ARGUMENT : st;
	memset(be, 0, sizeof(*be));
	be->abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
	be->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_DESCRIPTOR_BYTES;
	be->flags = cfg->flags;
	be->lane_count = cfg->lane_count;
	be->max_inflight_prefetch_count = cfg->max_inflight_prefetch_count;
	be->logical_block_count = cfg->logical_block_count;
	be->source_entry_count = cfg->source_entry_count;
	be->blocks_per_poll = cfg->blocks_per_poll != 0u ? cfg->blocks_per_poll : cfg->lane_count;
	be->key_source_stride_bytes = cfg->key_source_stride_bytes;
	be->value_source_stride_bytes = cfg->value_source_stride_bytes;
	be->key_transfer_bytes = cfg->key_transfer_bytes;
	be->value_transfer_bytes = cfg->value_transfer_bytes;
	be->key_source_base = cfg->key_source_base;
	be->value_source_base = cfg->value_source_base;
	be->source_entries = cfg->source_entries;
	be->key_file_descriptor = cfg->key_file_descriptor;
	be->value_file_descriptor = cfg->value_file_descriptor;
	for (idx = 0u; idx < SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY; ++idx) {
		be->requests[idx].abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
		be->requests[idx].descriptor_bytes =
			SPARK_KV_CACHE_PREFETCH_BACKEND_REQUEST_DESCRIPTOR_BYTES;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvPrefetchBackendStart(void *context,
	uint64_t prefetch_id, const SparkKvCachePrefetchPlan *plan)
{
	SparkKvCacheAsyncPrefetchBackend *be = (SparkKvCacheAsyncPrefetchBackend *)context;
	SparkKvCacheAsyncPrefetchRequest *req;
	SparkStatus st = kvc_backend_validate(be);
	if (st != SPARK_STATUS_OK)
		return st;
	if (prefetch_id == 0u || kvc_validate_plan(plan) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (kvc_find_req(be, prefetch_id) != 0)
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	req = kvc_find_free_req(be);
	if (req == 0)
		SPARK_FAIL(SPARK_STATUS_BUSY);
	kvc_clear_req(req);
	req->active = 1u;
	req->prefetch_id = prefetch_id;
	req->terminal_status = SPARK_STATUS_BUSY;
	req->prefetch_plan = *plan;
	be->started_prefetch_count += 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvPrefetchBackendPoll(void *context,
	uint64_t prefetch_id, const SparkKvCachePrefetchPlan *plan)
{
	SparkKvCacheAsyncPrefetchBackend *be = (SparkKvCacheAsyncPrefetchBackend *)context;
	SparkKvCacheAsyncPrefetchRequest *req;
	uint32_t processed = 0u;
	SparkStatus st = kvc_backend_validate(be);
	if (st != SPARK_STATUS_OK)
		return st;
	if (prefetch_id == 0u || plan == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	req = kvc_find_req(be, prefetch_id);
	if (req == 0)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (req->prefetch_plan.prefetch_block_count != plan->prefetch_block_count ||
		req->prefetch_plan.lane_count != plan->lane_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while (req->completed_block_count < req->prefetch_plan.prefetch_block_count &&
		processed < be->blocks_per_poll) {
		st = kvc_copy_block(be, &req->prefetch_plan.blocks[req->completed_block_count]);
		if (st != SPARK_STATUS_OK) {
			be->failed_prefetch_count += 1u;
			kvc_clear_req(req);
			return st;
		}
		req->completed_block_count += 1u;
		processed += 1u;
	}
	if (req->completed_block_count < req->prefetch_plan.prefetch_block_count) {
		be->busy_poll_count += 1u;
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	be->completed_prefetch_count += 1u;
	kvc_clear_req(req);
	return SPARK_STATUS_OK;
}
