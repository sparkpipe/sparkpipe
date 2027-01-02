#ifndef SPARKPIPE_KV_CACHE_EVICT_H
#define SPARKPIPE_KV_CACHE_EVICT_H

#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_io.h"

#include <stdio.h>
#include <string.h>

typedef struct KvEvictGuard {
	const SparkKvCachePrefetchPlan *plan;
	const uint32_t *indices;
	uint32_t count;
} KvEvictGuard;

static inline uint64_t kvc_mul_checked(uint64_t left, uint64_t right)
{
	uint64_t out = 0u;
	return __builtin_mul_overflow(left, right, &out) ? 0u : out;
}

static inline int32_t kvc_fp8_bytes(uint64_t elements, uint32_t block_size, uint64_t *out)
{
	uint64_t sc = 0u;
	uint64_t blocks = SparkCeilDivU64(elements, (uint64_t)block_size);
	if (__builtin_mul_overflow(blocks, (uint64_t)sizeof(float), &sc))
		return 0;
	return !__builtin_add_overflow(elements, sc, out);
}

static SparkStatus kvc_full_fp8_bytes(const SparkKvCacheCapacityRequest *req,
	uint64_t compressed, uint64_t *bytes_out)
{
	uint64_t heads_qk = 0u;
	uint64_t heads_val = 0u;
	uint64_t lat_bytes = 0u;
	uint64_t qk_bytes = 0u;
	uint64_t val_bytes = 0u;
	uint64_t tot = 0u;
	if (req->fp8_scale_block_size == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow((uint64_t)req->head_count,
		(uint64_t)req->query_key_head_dimension, &heads_qk) ||
		__builtin_mul_overflow((uint64_t)req->head_count,
		(uint64_t)req->value_head_dimension, &heads_val))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!kvc_fp8_bytes(compressed, req->fp8_scale_block_size, &lat_bytes) ||
		!kvc_fp8_bytes(heads_qk, req->fp8_scale_block_size, &qk_bytes) ||
		!kvc_fp8_bytes(heads_val, req->fp8_scale_block_size, &val_bytes))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_add_overflow(lat_bytes, qk_bytes, &tot) ||
		__builtin_add_overflow(tot, val_bytes, bytes_out))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_full_bytes(const SparkKvCacheCapacityRequest *req,
	uint64_t compressed, uint64_t *bytes_out)
{
	uint64_t heads_qk = 0u;
	uint64_t tot = 0u;
	if (req->fp8_scale_block_size != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow((uint64_t)req->head_count,
		(uint64_t)req->query_key_head_dimension +
		(uint64_t)req->value_head_dimension, &heads_qk))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_add_overflow(compressed, heads_qk, &tot) ||
		__builtin_mul_overflow(tot, (uint64_t)req->bytes_per_scalar, bytes_out))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_attn_bytes(const SparkKvCacheCapacityRequest *req,
	uint64_t *bytes_out)
{
	uint64_t compressed;
	if (req == 0 || bytes_out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	compressed = (uint64_t)req->compressed_dimension + (uint64_t)req->position_dimension;
	switch (req->layout) {
	case SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE:
		return kvc_full_bytes(req, compressed, bytes_out);
	case SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE:
		if (req->fp8_scale_block_size != 0u ||
			__builtin_mul_overflow(compressed,
			(uint64_t)req->bytes_per_scalar, bytes_out))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	case SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE_FP8_E4M3:
		if (req->fp8_scale_block_size == 0u ||
			!kvc_fp8_bytes(compressed, req->fp8_scale_block_size, bytes_out))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	case SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE_FP8_E4M3:
		return kvc_full_fp8_bytes(req, compressed, bytes_out);
	default:
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
}

static uint32_t kvc_cap_req_valid(const SparkKvCacheCapacityRequest *req,
	const SparkKvCacheCapacityEstimate *est)
{
	if (req == 0 || est == 0)
		return 0u;
	if (req->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		req->descriptor_bytes != SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES)
		return 0u;
	if (req->context_token_count == 0u || req->block_token_count == 0u ||
		req->layer_count == 0u)
		return 0u;
	if (req->bytes_per_scalar == 0u || req->cache_bytes_per_rank == 0u)
		return 0u;
	if (req->layout == SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE ||
		req->layout == SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE_FP8_E4M3)
		return req->compressed_dimension != 0u ? 1u : 0u;
	if (req->head_count == 0u || req->query_key_head_dimension == 0u ||
		req->value_head_dimension == 0u)
		return 0u;
	return 1u;
}

static SparkStatus kvc_index_bytes(const SparkKvCacheCapacityRequest *req,
	uint64_t *idx_out)
{
	uint64_t layer_dim = 0u;
	*idx_out = 0u;
	if (req->index_key_layer_count == 0u && req->index_key_dimension == 0u &&
		req->index_key_bytes_per_scalar == 0u)
		return SPARK_STATUS_OK;
	if (req->index_key_layer_count == 0u || req->index_key_dimension == 0u ||
		req->index_key_bytes_per_scalar == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow((uint64_t)req->index_key_layer_count,
		(uint64_t)req->index_key_dimension, &layer_dim) ||
		__builtin_mul_overflow(layer_dim,
		(uint64_t)req->index_key_bytes_per_scalar, idx_out))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline uint64_t kvc_default_stride(const SparkKvCacheConfiguration *cfg)
{
	uint64_t stride = kvc_mul_checked(cfg->block_token_count, cfg->layer_count);
	stride = kvc_mul_checked(stride, cfg->kv_head_count);
	stride = kvc_mul_checked(stride, cfg->head_dim);
	return kvc_mul_checked(stride, cfg->bytes_per_scalar);
}

static inline uint32_t kvc_cfg_has_value(const SparkKvCacheConfiguration *cfg)
{
	if (cfg == 0)
		return 0u;
	return (cfg->value_device_base != 0 || cfg->value_block_stride_bytes != 0u) ? 1u : 0u;
}

static inline uint32_t kvc_arena_has_value(const SparkKvCacheArena *arena)
{
	if (arena == 0)
		return 0u;
	return (arena->value_device_base != 0u ||
		arena->value_block_stride_bytes != 0u) ? 1u : 0u;
}

static uint32_t kvc_cfg_valid(const SparkKvCacheConfiguration *cfg)
{
	if (cfg == 0 || cfg->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		cfg->descriptor_bytes != SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES)
		return 0u;
	if (cfg->logical_block_count == 0u || cfg->block_token_count == 0u ||
		cfg->block_token_count > SPARK_KV_CACHE_MAX_BLOCK_TOKENS)
		return 0u;
	if (cfg->resident_block_capacity > cfg->logical_block_count ||
		cfg->layer_count == 0u || cfg->layer_count > SPARK_KV_CACHE_MAX_LAYER_COUNT)
		return 0u;
	if (cfg->kv_head_count == 0u || cfg->head_dim == 0u || cfg->bytes_per_scalar == 0u)
		return 0u;
	if (cfg->key_device_base == 0 || cfg->blocks == 0 ||
		cfg->resident_slot_logical_block_indices == 0)
		return 0u;
	if (cfg->evict_function == 0 && cfg->evict_context != 0)
		return 0u;
	if (cfg->value_device_base == 0 && cfg->value_block_stride_bytes != 0u)
		return 0u;
	return 1u;
}

static uint32_t kvc_arena_geom_ok(const SparkKvCacheArena *arena)
{
	if (arena == 0 || arena->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		arena->descriptor_bytes != SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES)
		return 0u;
	if (arena->logical_block_count == 0u || arena->block_token_count == 0u ||
		arena->block_token_count > SPARK_KV_CACHE_MAX_BLOCK_TOKENS)
		return 0u;
	if (arena->resident_block_capacity == 0u ||
		arena->resident_block_capacity > arena->logical_block_count)
		return 0u;
	if (arena->layer_count == 0u || arena->layer_count > SPARK_KV_CACHE_MAX_LAYER_COUNT ||
		arena->kv_head_count == 0u)
		return 0u;
	if (arena->head_dim == 0u || arena->bytes_per_scalar == 0u)
		return 0u;
	return 1u;
}

static SparkStatus kvc_arena_validate(const SparkKvCacheArena *arena)
{
	uint32_t unassigned;
	if (kvc_arena_geom_ok(arena) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (arena->key_device_base == 0u || arena->key_block_stride_bytes == 0u ||
		arena->blocks == 0 || arena->resident_slot_logical_block_indices == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	unassigned = atomic_load(&arena->unassigned_resident_block_count);
	if ((uint64_t)arena->resident_block_count + arena->reserved_block_count +
		unassigned > arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((arena->value_device_base == 0u) != (arena->value_block_stride_bytes == 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static void kvc_init_block(SparkKvCacheArena *arena, uint32_t logical_idx)
{
	SparkKvCacheBlock *blk = &arena->blocks[logical_idx];
	memset(blk, 0, sizeof(*blk));
	blk->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	blk->descriptor_bytes = SPARK_KV_CACHE_BLOCK_DESCRIPTOR_BYTES;
	blk->logical_block_index = logical_idx;
	blk->token_capacity = arena->block_token_count;
	blk->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
	blk->free_next = logical_idx + 1u < arena->logical_block_count
		? logical_idx + 1u : SPARK_KV_CACHE_NO_BLOCK;
}

static SparkStatus kvc_release_slot(SparkKvCacheArena *arena, SparkKvCacheBlock *blk)
{
	uint32_t slot = blk->resident_slot_index;
	if (slot == SPARK_KV_CACHE_NO_RESIDENT_SLOT ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u) {
		blk->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
		blk->key_device_address = 0u;
		blk->value_device_address = 0u;
		return SPARK_STATUS_OK;
	}
	if (slot >= arena->resident_block_capacity ||
		arena->resident_slot_logical_block_indices[slot] != blk->logical_block_index)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	arena->resident_slot_logical_block_indices[slot] = SPARK_KV_CACHE_NO_BLOCK;
	arena->next_resident_slot_scan = slot;
	blk->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
	blk->key_device_address = 0u;
	blk->value_device_address = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_assign_slot(SparkKvCacheArena *arena, SparkKvCacheBlock *blk)
{
	uint32_t off;
	if (blk->resident_slot_index != SPARK_KV_CACHE_NO_RESIDENT_SLOT)
		return SPARK_STATUS_OK;
	if (arena->resident_block_capacity == 0u) {
		arena->resident_capacity_stall_count += 1u;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (off = 0u; off < arena->resident_block_capacity; ++off) {
		uint32_t slot = (arena->next_resident_slot_scan + off) %
			arena->resident_block_capacity;
		if (arena->resident_slot_logical_block_indices[slot] != SPARK_KV_CACHE_NO_BLOCK)
			continue;
		arena->resident_slot_logical_block_indices[slot] = blk->logical_block_index;
		arena->next_resident_slot_scan = (slot + 1u) % arena->resident_block_capacity;
		blk->resident_slot_index = slot;
		blk->key_device_address = arena->key_device_base +
			(uintptr_t)(arena->key_block_stride_bytes * slot);
		blk->value_device_address = kvc_arena_has_value(arena) != 0u
			? arena->value_device_base + (uintptr_t)(arena->value_block_stride_bytes * slot)
			: 0u;
		return SPARK_STATUS_OK;
	}
	arena->resident_capacity_stall_count += 1u;
	SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

static uint32_t kvc_plan_has_block(const SparkKvCachePrefetchPlan *plan, uint32_t blk_idx)
{
	uint32_t idx;
	if (plan == 0)
		return 0u;
	for (idx = 0u; idx < plan->prefetch_block_count; ++idx) {
		if (plan->blocks[idx].logical_block_index == blk_idx)
			return 1u;
	}
	return 0u;
}

static inline uint32_t kvc_block_protected(const KvEvictGuard *guard, uint32_t blk_idx)
{
	if (guard == 0)
		return 0u;
	if (kvc_plan_has_block(guard->plan, blk_idx) != 0u)
		return 1u;
	return SparkKvProtectedHasBlock(guard->indices, guard->count, blk_idx);
}

static int64_t kvc_reuse_keepness(const SparkKvCacheArena *arena,
	const SparkKvCacheBlock *blk)
{
	uint64_t age = arena->epoch - blk->last_used_epoch;
	uint64_t restores = blk->restore_count;
	int64_t keepness;
	if (age > SPARK_KV_CACHE_REUSE_VALUE_AGE_CLAMP)
		age = SPARK_KV_CACHE_REUSE_VALUE_AGE_CLAMP;
	if (restores > SPARK_KV_CACHE_REUSE_VALUE_RESTORE_CLAMP)
		restores = SPARK_KV_CACHE_REUSE_VALUE_RESTORE_CLAMP;
	keepness = (int64_t)(restores * SPARK_KV_CACHE_REUSE_VALUE_RESTORE_WEIGHT) - (int64_t)age;
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) != 0u)
		keepness += (int64_t)SPARK_KV_CACHE_REUSE_VALUE_DIRTY_BONUS;
	return keepness;
}

static uint32_t kvc_better_victim(const SparkKvCacheArena *arena,
	const SparkKvCacheBlock *victim, int64_t victim_keep, const SparkKvCacheBlock *blk)
{
	if (blk->keep_priority != victim->keep_priority)
		return blk->keep_priority < victim->keep_priority;
	if (blk->keep_deadline_ns != victim->keep_deadline_ns) {
		if (victim->keep_deadline_ns == 0u)
			return 0u;
		return (blk->keep_deadline_ns == 0u ||
			blk->keep_deadline_ns > victim->keep_deadline_ns) ? 1u : 0u;
	}
	if (blk->reference_count != victim->reference_count)
		return blk->reference_count < victim->reference_count;
	if (arena->eviction_policy == SPARK_KV_CACHE_EVICTION_POLICY_REUSE_VALUE) {
		int64_t keep = kvc_reuse_keepness(arena, blk);
		if (keep != victim_keep)
			return keep < victim_keep;
	}
	return blk->last_used_epoch < victim->last_used_epoch;
}

static uint32_t kvc_victim_eligible(const SparkKvCacheArena *arena,
	const SparkKvCacheBlock *blk, const KvEvictGuard *guard, uint32_t park_failed)
{
	uint32_t blk_failed = (blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u ? 1u : 0u;
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u)
		return 0u;
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
		blk->residency_reference_count != 0u)
		return 0u;
	if (blk_failed != (park_failed != 0u ? 1u : 0u))
		return 0u;
	if (arena->evict_function == 0 && blk->reference_count != 0u)
		return 0u;
	return kvc_block_protected(guard, blk->logical_block_index) == 0u ? 1u : 0u;
}

static SparkKvCacheBlock *kvc_select_victim(SparkKvCacheArena *arena,
	const KvEvictGuard *guard, uint32_t park_failed)
{
	SparkKvCacheBlock *victim = 0;
	int64_t victim_keep = 0;
	uint32_t slot;
	for (slot = 0u; slot < arena->resident_block_capacity; ++slot) {
		uint32_t idx = arena->resident_slot_logical_block_indices[slot];
		SparkKvCacheBlock *blk;
		if (idx == SPARK_KV_CACHE_NO_BLOCK)
			continue;
		if (idx >= arena->logical_block_count)
			return 0;
		blk = &arena->blocks[idx];
		if (kvc_victim_eligible(arena, blk, guard, park_failed) == 0u)
			continue;
		if (victim == 0 || kvc_better_victim(arena, victim, victim_keep, blk) != 0u) {
			victim = blk;
			victim_keep = kvc_reuse_keepness(arena, blk);
		}
	}
	return victim;
}

static SparkStatus kvc_spill_victim(SparkKvCacheArena *arena, SparkKvCacheBlock *blk)
{
	SparkStatus st = arena->evict_function(arena->evict_context, blk->logical_block_index,
		blk->resident_slot_index, blk->generation, blk->key_device_address,
		arena->key_block_stride_bytes, blk->value_device_address,
		arena->value_block_stride_bytes);
	if (st == SPARK_STATUS_IO_ERROR) {
		blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED;
		arena->park_failure_count += 1u;
		fprintf(stderr, "KV-PARK-FAILED page=%u generation=%lu failures=%lu\n",
			blk->logical_block_index, (uint64_t)blk->generation,
			(uint64_t)arena->park_failure_count);
		return st;
	}
	if (st == SPARK_STATUS_CAPACITY_EXCEEDED) {
		arena->park_backing_full_count += 1u;
		return st;
	}
	if (st != SPARK_STATUS_OK)
		return st;
	if (arena->park_degraded != 0u) {
		arena->park_degraded = 0u;
		fprintf(stderr,
			"KV-STORE-RECOVERED page=%u: parks succeed again and prefix pages spill again\n",
			blk->logical_block_index);
	}
	blk->flags |= SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
	blk->flags &= ~(SPARK_KV_CACHE_BLOCK_FLAG_DIRTY | SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED);
	return SPARK_STATUS_OK;
}

static SparkStatus kvc_evict_block(SparkKvCacheArena *arena, SparkKvCacheBlock *blk)
{
	SparkStatus st;
	if (arena == 0 || blk == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
		(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) != 0u ||
		blk->residency_reference_count != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (arena->evict_function != 0 &&
		((blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) != 0u ||
		 (blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) == 0u)) {
		st = kvc_spill_victim(arena, blk);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	st = kvc_release_slot(arena, blk);
	if (st != SPARK_STATUS_OK)
		return st;
	blk->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	if (arena->resident_block_count != 0u)
		arena->resident_block_count -= 1u;
	arena->epoch += 1u;
	blk->last_used_epoch = arena->epoch;
	arena->resident_evicted_block_count += 1u;
	return SPARK_STATUS_OK;
}

static uint32_t kvc_park_failed_cnt(const SparkKvCacheArena *arena)
{
	uint32_t slot;
	uint32_t count = 0u;
	for (slot = 0u; slot < arena->resident_block_capacity; ++slot) {
		uint32_t idx = arena->resident_slot_logical_block_indices[slot];
		if (idx < arena->logical_block_count &&
			(arena->blocks[idx].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u)
			count += 1u;
	}
	return count;
}

static void kvc_note_park_stall(SparkKvCacheArena *arena, const SparkKvCacheBlock *victim)
{
	arena->park_stall_count += 1u;
	fprintf(stderr, "KV-PARK-STALLED page=%u park_failed=%u stalls=%lu\n",
		victim->logical_block_index, kvc_park_failed_cnt(arena),
		(uint64_t)arena->park_stall_count);
	if (arena->park_degraded == 0u) {
		arena->park_degraded = 1u;
		arena->park_degraded_count += 1u;
		fprintf(stderr, "KV-STORE-DEGRADED parks fail with an I/O error: "
			"unused prefix pages are discarded instead of spilled and new work "
			"waits for running sequences until a park succeeds\n");
	}
}

static SparkStatus kvc_trim_one(SparkKvCacheArena *arena, const KvEvictGuard *guard,
	uint32_t *retried_out)
{
	SparkKvCacheBlock *victim = kvc_select_victim(arena, guard, 0u);
	uint32_t last_resort = 0u;
	SparkStatus st;
	*retried_out = 0u;
	if (victim == 0 && arena->evict_function != 0) {
		victim = kvc_select_victim(arena, guard, 1u);
		last_resort = victim != 0 ? 1u : 0u;
	}
	if (victim == 0) {
		arena->resident_capacity_stall_count += 1u;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	st = kvc_evict_block(arena, victim);
	if (st == SPARK_STATUS_IO_ERROR && last_resort == 0u) {
		*retried_out = 1u;
		return SPARK_STATUS_OK;
	}
	if (st == SPARK_STATUS_IO_ERROR)
		kvc_note_park_stall(arena, victim);
	return st;
}

static uint32_t kvc_victim_is_better(const SparkKvCacheArena *arena,
	uint32_t ref_idx, uint32_t cand_idx)
{
	const SparkKvCacheBlock *ref = &arena->blocks[ref_idx];
	int64_t ref_keep = arena->eviction_policy == SPARK_KV_CACHE_EVICTION_POLICY_REUSE_VALUE
		? kvc_reuse_keepness(arena, ref) : 0;
	return kvc_better_victim(arena, ref, ref_keep, &arena->blocks[cand_idx]);
}

static void kvc_batch_sift_down(const SparkKvCacheArena *arena, uint32_t *heap,
	uint32_t count, uint32_t root)
{
	for (;;) {
		uint32_t worst = root;
		uint32_t left = root * 2u + 1u;
		uint32_t right = left + 1u;
		uint32_t tmp;
		if (left < count && kvc_victim_is_better(arena, heap[left], heap[worst]) != 0u)
			worst = left;
		if (right < count && kvc_victim_is_better(arena, heap[right], heap[worst]) != 0u)
			worst = right;
		if (worst == root)
			return;
		tmp = heap[root];
		heap[root] = heap[worst];
		heap[worst] = tmp;
		root = worst;
	}
}

static void kvc_batch_sort(const SparkKvCacheArena *arena, uint32_t *batch, uint32_t count)
{
	if (count <= 1u)
		return;
	for (uint32_t i = count / 2u; i > 0u; --i)
		kvc_batch_sift_down(arena, batch, count, i - 1u);
	for (uint32_t end = count - 1u; end > 0u; --end) {
		uint32_t tmp = batch[0];
		batch[0] = batch[end];
		batch[end] = tmp;
		kvc_batch_sift_down(arena, batch, end, 0u);
	}
}

static uint32_t kvc_collect_batch(const SparkKvCacheArena *arena, const KvEvictGuard *guard,
	uint32_t *batch, uint32_t cap)
{
	uint32_t count = 0u;
	for (uint32_t slot = 0u; slot < arena->resident_block_capacity; ++slot) {
		uint32_t idx = arena->resident_slot_logical_block_indices[slot];
		if (idx >= arena->logical_block_count ||
			kvc_victim_eligible(arena, &arena->blocks[idx], guard, 0u) == 0u)
			continue;
		if (count < cap) {
			batch[count++] = idx;
			if (count == cap) {
				for (uint32_t i = count / 2u; i > 0u; --i)
					kvc_batch_sift_down(arena, batch, count, i - 1u);
			}
		} else if (kvc_victim_is_better(arena, batch[0], idx) != 0u) {
			batch[0] = idx;
			kvc_batch_sift_down(arena, batch, count, 0u);
		}
	}
	kvc_batch_sort(arena, batch, count);
	return count;
}

static uint32_t kvc_in_batch(const uint32_t *batch, uint32_t count, uint32_t idx)
{
	for (uint32_t i = 0u; i < count; ++i) {
		if (batch[i] == idx)
			return 1u;
	}
	return 0u;
}

static SparkStatus kvc_trim_batch(SparkKvCacheArena *arena, const KvEvictGuard *guard,
	uint32_t target_count, uint32_t *evicted_io)
{
	uint32_t batch[128];
	uint32_t need = arena->resident_block_count - target_count;
	uint32_t cap = need > 128u ? 128u : need;
	uint32_t count = kvc_collect_batch(arena, guard, batch, cap);
	uint32_t progress = 0u;
	uint32_t skipped_io = 0u;
	for (uint32_t i = 0u; i < count && arena->resident_block_count > target_count; ++i) {
		uint32_t before = arena->resident_block_count;
		SparkStatus st = kvc_evict_block(arena, &arena->blocks[batch[i]]);
		if (st == SPARK_STATUS_IO_ERROR) {
			skipped_io += 1u;
			continue;
		}
		if (st != SPARK_STATUS_OK)
			return st;
		if (arena->resident_block_count < before) {
			*evicted_io += 1u;
			progress += 1u;
		}
	}
	if (progress == 0u && skipped_io != 0u) {
		for (uint32_t slot = 0u; slot < arena->resident_block_capacity &&
			arena->resident_block_count > target_count; ++slot) {
			uint32_t idx = arena->resident_slot_logical_block_indices[slot];
			if (idx >= arena->logical_block_count ||
				kvc_in_batch(batch, count, idx) != 0u ||
				kvc_victim_eligible(arena, &arena->blocks[idx], guard, 0u) == 0u)
				continue;
			uint32_t before = arena->resident_block_count;
			SparkStatus st = kvc_evict_block(arena, &arena->blocks[idx]);
			if (st == SPARK_STATUS_IO_ERROR)
				continue;
			if (st != SPARK_STATUS_OK)
				return st;
			if (arena->resident_block_count < before) {
				*evicted_io += 1u;
				progress += 1u;
			}
		}
	}
	return progress == 0u ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_OK;
}

static SparkStatus kvc_trim_step(SparkKvCacheArena *arena, const KvEvictGuard *guard,
	uint32_t target_count, uint32_t *evicted_io)
{
	uint32_t retried = 0u;
	SparkStatus st;
	if (arena->eviction_policy != SPARK_KV_CACHE_EVICTION_POLICY_REUSE_VALUE &&
		arena->resident_block_count - target_count > 1u) {
		st = kvc_trim_batch(arena, guard, target_count, evicted_io);
		if (st != SPARK_STATUS_NOT_FOUND || arena->resident_block_count <= target_count)
			return arena->resident_block_count <= target_count ? SPARK_STATUS_OK : st;
	}
	st = kvc_trim_one(arena, guard, &retried);
	if (st == SPARK_STATUS_OK && retried == 0u)
		*evicted_io += 1u;
	return st;
}

static SparkStatus kvc_trim_guarded(SparkKvCacheArena *arena, const KvEvictGuard *guard,
	uint32_t target_count, uint32_t *evicted_out)
{
	uint32_t evicted = 0u;
	SparkStatus st = kvc_arena_validate(arena);
	if (st != SPARK_STATUS_OK)
		return st;
	if ((guard != 0 && guard->count != 0u && guard->indices == 0) ||
		target_count > arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while (arena->resident_block_count > target_count) {
		st = kvc_trim_step(arena, guard, target_count, &evicted);
		if (st != SPARK_STATUS_OK)
			break;
	}
	if (evicted_out != 0)
		*evicted_out = evicted;
	return arena->resident_block_count <= target_count ? SPARK_STATUS_OK : st;
}

static SparkStatus kvc_make_room(SparkKvCacheArena *arena, const KvEvictGuard *guard,
	uint32_t new_blocks)
{
	uint32_t unassigned = atomic_load(&arena->unassigned_resident_block_count);
	uint64_t pinned = (uint64_t)arena->reserved_block_count + unassigned + new_blocks;
	uint32_t target;
	if (new_blocks > arena->resident_block_capacity ||
		pinned > arena->resident_block_capacity) {
		arena->resident_capacity_stall_count += 1u;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ((uint64_t)arena->resident_block_count + pinned <= arena->resident_block_capacity)
		return SPARK_STATUS_OK;
	target = arena->resident_block_capacity - (uint32_t)pinned;
	return kvc_trim_guarded(arena, guard, target, 0);
}

#endif
