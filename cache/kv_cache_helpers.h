#ifndef KV_CACHE_HELPERS_H
#define KV_CACHE_HELPERS_H

typedef struct KvProtectSpec {
	const SparkKvCachePrefetchPlan *plan;
	const uint32_t *indices;
	uint32_t count;
} KvProtectSpec;

static uint64_t cache_mul_u_64(uint64_t left, uint64_t right) {
	uint64_t out = 0u;
	return __builtin_mul_overflow(left, right, &out) ? 0u : out;
}

static int32_t fp_8_bytes_checked(uint64_t elements, uint32_t block_size, uint64_t *out) {
	uint64_t sc = 0u;
	if (__builtin_mul_overflow(SparkCeilDivWide(elements, (uint64_t)block_size), (uint64_t)sizeof(float), &sc))
		return 0;
	return !__builtin_add_overflow(elements, sc, out);
}

static SparkStatus kv_full_fp8_bytes(const SparkKvCacheCapacityRequest *r, uint64_t comp, uint64_t *out) {
	uint64_t hqk = 0u, hv = 0u, b0 = 0u, b1 = 0u, b2 = 0u, tot = 0u;
	if (!r->fp8_scale_block_size) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow((uint64_t)r->head_count, (uint64_t)r->query_key_head_dimension, &hqk))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_mul_overflow((uint64_t)r->head_count, (uint64_t)r->value_head_dimension, &hv))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!fp_8_bytes_checked(comp, r->fp8_scale_block_size, &b0) ||
		!fp_8_bytes_checked(hqk, r->fp8_scale_block_size, &b1) ||
		!fp_8_bytes_checked(hv, r->fp8_scale_block_size, &b2))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (__builtin_add_overflow(b0, b1, &tot) || __builtin_add_overflow(tot, b2, out))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus bytes_per_token_layer(const SparkKvCacheCapacityRequest *r, uint64_t *out) {
	uint64_t comp, hqk = 0u, tot = 0u;
	if (!r || !out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	comp = (uint64_t)r->compressed_dimension + (uint64_t)r->position_dimension;
	switch (r->layout) {
	case SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE:
		if (__builtin_mul_overflow((uint64_t)r->head_count,
				(uint64_t)r->query_key_head_dimension + (uint64_t)r->value_head_dimension, &hqk) ||
			__builtin_add_overflow(comp, hqk, &tot) ||
			__builtin_mul_overflow(tot, (uint64_t)r->bytes_per_scalar, out))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	case SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE:
		if (__builtin_mul_overflow(comp, (uint64_t)r->bytes_per_scalar, out))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	case SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE_FP8_E4M3:
		if (!r->fp8_scale_block_size || !fp_8_bytes_checked(comp, r->fp8_scale_block_size, out))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	case SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE_FP8_E4M3:
		return kv_full_fp8_bytes(r, comp, out);
	default:
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
}

static SparkStatus kv_validate_capacity_req(const SparkKvCacheCapacityRequest *r) {
	if (!r || r->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		r->descriptor_bytes != SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!r->context_token_count || !r->block_token_count || !r->layer_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!r->bytes_per_scalar || !r->cache_bytes_per_rank) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (r->layout == SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE ||
		r->layout == SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE_FP8_E4M3) {
		if (!r->compressed_dimension || !r->position_dimension) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	}
	if (!r->head_count || !r->query_key_head_dimension || !r->value_head_dimension)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static uint64_t default_block_stride_bytes(const SparkKvCacheConfiguration *c) {
	uint64_t s = cache_mul_u_64(c->block_token_count, c->layer_count);
	s = cache_mul_u_64(s, c->kv_head_count);
	s = cache_mul_u_64(s, c->head_dim);
	return cache_mul_u_64(s, c->bytes_per_scalar);
}

static uint32_t configuration_has_value_payload(const SparkKvCacheConfiguration *c) {
	return c && (c->value_device_base || c->value_block_stride_bytes);
}

static uint32_t arena_has_value_payload(const SparkKvCacheArena *a) {
	return a && (a->value_device_base || a->value_block_stride_bytes);
}

static uint32_t cache_configuration_is_valid(const SparkKvCacheConfiguration *c) {
	if (!c || c->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		c->descriptor_bytes != SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES)
		return 0u;
	if (!c->logical_block_count || !c->block_token_count ||
		c->block_token_count > SPARK_KV_CACHE_MAX_BLOCK_TOKENS)
		return 0u;
	if (c->resident_block_capacity > c->logical_block_count || !c->layer_count ||
		c->layer_count > SPARK_KV_CACHE_MAX_LAYER_COUNT)
		return 0u;
	if (!c->kv_head_count || !c->head_dim || !c->bytes_per_scalar) return 0u;
	if (!c->key_device_base || !c->blocks || !c->resident_slot_logical_block_indices) return 0u;
	if (!c->evict_function && c->evict_context) return 0u;
	if (!c->value_device_base && c->value_block_stride_bytes) return 0u;
	return 1u;
}

static SparkStatus SparkKvCacheArenaValidate(const SparkKvCacheArena *a) {
	uint32_t unassigned = a ? atomic_load(&a->unassigned_resident_block_count) : 0u;
	if (!a || a->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		a->descriptor_bytes != SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!a->logical_block_count || !a->block_token_count ||
		a->block_token_count > SPARK_KV_CACHE_MAX_BLOCK_TOKENS)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!a->resident_block_capacity || a->resident_block_capacity > a->logical_block_count ||
		!a->layer_count || a->layer_count > SPARK_KV_CACHE_MAX_LAYER_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!a->kv_head_count || !a->head_dim || !a->bytes_per_scalar || !a->key_device_base)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!a->key_block_stride_bytes || !a->blocks || !a->resident_slot_logical_block_indices)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((uint64_t)a->resident_block_count + a->reserved_block_count + unassigned > a->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((!a->value_device_base) != (!a->value_block_stride_bytes))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static void SparkKvCacheInitializeBlock(SparkKvCacheArena *arena, uint32_t idx) {
	SparkKvCacheBlock *b = &arena->blocks[idx];
	memset(b, 0, sizeof(*b));
	b->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	b->descriptor_bytes = SPARK_KV_CACHE_BLOCK_DESCRIPTOR_BYTES;
	b->logical_block_index = idx;
	b->token_capacity = arena->block_token_count;
	b->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
	b->free_next = idx + 1u < arena->logical_block_count ? idx + 1u : SPARK_KV_CACHE_NO_BLOCK;
}

static SparkStatus remove_unassigned_resident_blocks(SparkKvCacheArena *arena, uint32_t block_count) {
	uint32_t current, next;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if (!block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	current = atomic_load(&arena->unassigned_resident_block_count);
	for (;;) {
		if (current < block_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		next = current - block_count;
		if (atomic_compare_exchange_weak(&arena->unassigned_resident_block_count, &current, next))
			return SPARK_STATUS_OK;
	}
}

static SparkStatus arena_release_resident_slot(SparkKvCacheArena *arena, SparkKvCacheBlock *block) {
	uint32_t slot = block->resident_slot_index;
	if (slot == SPARK_KV_CACHE_NO_RESIDENT_SLOT || (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED)) {
		block->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
		block->key_device_address = 0u;
		block->value_device_address = 0u;
		return SPARK_STATUS_OK;
	}
	if (slot >= arena->resident_block_capacity ||
		arena->resident_slot_logical_block_indices[slot] != block->logical_block_index)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	arena->resident_slot_logical_block_indices[slot] = SPARK_KV_CACHE_NO_BLOCK;
	arena->next_resident_slot_scan = slot;
	block->resident_slot_index = SPARK_KV_CACHE_NO_RESIDENT_SLOT;
	block->key_device_address = 0u;
	block->value_device_address = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus arena_assign_resident_slot(SparkKvCacheArena *arena, SparkKvCacheBlock *block) {
	uint32_t offset, slot;
	if (block->resident_slot_index != SPARK_KV_CACHE_NO_RESIDENT_SLOT) return SPARK_STATUS_OK;
	for (offset = 0u; offset < arena->resident_block_capacity; ++offset) {
		slot = (arena->next_resident_slot_scan + offset) % arena->resident_block_capacity;
		if (arena->resident_slot_logical_block_indices[slot] != SPARK_KV_CACHE_NO_BLOCK) continue;
		arena->resident_slot_logical_block_indices[slot] = block->logical_block_index;
		arena->next_resident_slot_scan = (slot + 1u) % arena->resident_block_capacity;
		block->resident_slot_index = slot;
		block->key_device_address = arena->key_device_base + (uintptr_t)(arena->key_block_stride_bytes * slot);
		block->value_device_address = arena_has_value_payload(arena)
			? arena->value_device_base + (uintptr_t)(arena->value_block_stride_bytes * slot) : 0u;
		return SPARK_STATUS_OK;
	}
	arena->resident_capacity_stall_count += 1u;
	SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

static uint32_t prefetch_plan_contains_block(const SparkKvCachePrefetchPlan *plan, uint32_t idx) {
	uint32_t i;
	if (!plan) return 0u;
	for (i = 0u; i < plan->prefetch_block_count; ++i)
		if (plan->blocks[i].logical_block_index == idx) return 1u;
	return 0u;
}

static uint32_t protected_from_resident_eviction(const KvProtectSpec *prot, uint32_t idx) {
	if (!prot) return 0u;
	return prefetch_plan_contains_block(prot->plan, idx) ||
		SparkKvProtectedHasBlock(prot->indices, prot->count, idx);
}

static int64_t cache_reuse_value_keepness(const SparkKvCacheArena *arena, const SparkKvCacheBlock *block) {
	uint64_t age = arena->epoch - block->last_used_epoch;
	uint64_t restores = block->restore_count;
	int64_t keepness;
	if (age > SPARK_KV_CACHE_REUSE_VALUE_AGE_CLAMP) age = SPARK_KV_CACHE_REUSE_VALUE_AGE_CLAMP;
	if (restores > SPARK_KV_CACHE_REUSE_VALUE_RESTORE_CLAMP) restores = SPARK_KV_CACHE_REUSE_VALUE_RESTORE_CLAMP;
	keepness = (int64_t)(restores * SPARK_KV_CACHE_REUSE_VALUE_RESTORE_WEIGHT) - (int64_t)age;
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY)
		keepness += (int64_t)SPARK_KV_CACHE_REUSE_VALUE_DIRTY_BONUS;
	return keepness;
}

static uint32_t is_better_eviction_victim(
	const SparkKvCacheArena *arena, const SparkKvCacheBlock *v, int64_t v_keep, const SparkKvCacheBlock *b) {
	if (b->keep_priority != v->keep_priority) return b->keep_priority < v->keep_priority;
	if (b->keep_deadline_ns != v->keep_deadline_ns)
		return v->keep_deadline_ns && (!b->keep_deadline_ns || b->keep_deadline_ns > v->keep_deadline_ns);
	if (b->reference_count != v->reference_count) return b->reference_count < v->reference_count;
	if (arena->eviction_policy == SPARK_KV_CACHE_EVICTION_POLICY_REUSE_VALUE) {
		int64_t keep = cache_reuse_value_keepness(arena, b);
		if (keep != v_keep) return keep < v_keep;
	}
	return b->last_used_epoch < v->last_used_epoch;
}

static uint32_t kv_block_eligible_victim(
	const SparkKvCacheArena *arena, const SparkKvCacheBlock *b, const KvProtectSpec *prot, uint32_t park_failed) {
	uint32_t req = SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	if ((b->flags & req) != req) return 0u;
	if ((b->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) || b->residency_reference_count) return 0u;
	if (((b->flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u) != (park_failed != 0u)) return 0u;
	if (!arena->evict_function && b->reference_count) return 0u;
	return !protected_from_resident_eviction(prot, b->logical_block_index);
}

static SparkKvCacheBlock *select_resident_eviction_victim(
	SparkKvCacheArena *arena, const KvProtectSpec *prot, uint32_t park_failed) {
	SparkKvCacheBlock *victim = 0;
	uint32_t slot, idx;
	int64_t v_keep = 0;
	for (slot = 0u; slot < arena->resident_block_capacity; ++slot) {
		SparkKvCacheBlock *b;
		idx = arena->resident_slot_logical_block_indices[slot];
		if (idx == SPARK_KV_CACHE_NO_BLOCK) continue;
		if (idx >= arena->logical_block_count) return 0;
		b = &arena->blocks[idx];
		if (!kv_block_eligible_victim(arena, b, prot, park_failed)) continue;
		if (!victim || is_better_eviction_victim(arena, victim, v_keep, b)) {
			victim = b;
			v_keep = cache_reuse_value_keepness(arena, b);
		}
	}
	return victim;
}

static SparkStatus kv_run_evict_callback(SparkKvCacheArena *arena, SparkKvCacheBlock *block) {
	SparkStatus status = arena->evict_function(arena->evict_context, block->logical_block_index,
		block->resident_slot_index, block->generation, block->key_device_address, arena->key_block_stride_bytes,
		block->value_device_address, arena->value_block_stride_bytes);
	if (status == SPARK_STATUS_IO_ERROR) {
		block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED;
		arena->park_failure_count += 1u;
		fprintf(stderr, "KV-PARK-FAILED page=%u generation=%llu failures=%llu\n", block->logical_block_index,
			(uint64_t)block->generation, (uint64_t)arena->park_failure_count);
		return status;
	}
	if (status == SPARK_STATUS_CAPACITY_EXCEEDED) {
		arena->park_backing_full_count += 1u;
		return status;
	}
	if (status != SPARK_STATUS_OK) return status;
	if (arena->park_degraded) {
		arena->park_degraded = 0u;
		fprintf(stderr, "KV-STORE-RECOVERED page=%u: parks succeed again and prefix pages spill again\n",
			block->logical_block_index);
	}
	block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
	block->flags &= ~(SPARK_KV_CACHE_BLOCK_FLAG_DIRTY | SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED);
	return SPARK_STATUS_OK;
}

static SparkStatus arena_evict_resident_block(SparkKvCacheArena *arena, SparkKvCacheBlock *block) {
	SparkStatus status;
	uint32_t req = SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	if (!arena || !block || (block->flags & req) != req) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) || block->residency_reference_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (arena->evict_function &&
		((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) || !(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID))) {
		status = kv_run_evict_callback(arena, block);
		if (status != SPARK_STATUS_OK) return status;
	}
	status = arena_release_resident_slot(arena, block);
	if (status != SPARK_STATUS_OK) return status;
	block->flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	if (arena->resident_block_count) arena->resident_block_count -= 1u;
	arena->epoch += 1u;
	block->last_used_epoch = arena->epoch;
	arena->resident_evicted_block_count += 1u;
	return SPARK_STATUS_OK;
}

static uint32_t arena_park_failed_count(const SparkKvCacheArena *arena) {
	uint32_t slot, count = 0u;
	for (slot = 0u; slot < arena->resident_block_capacity; ++slot) {
		uint32_t idx = arena->resident_slot_logical_block_indices[slot];
		if (idx < arena->logical_block_count &&
			(arena->blocks[idx].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED))
			count += 1u;
	}
	return count;
}

static void kv_report_park_stall(SparkKvCacheArena *arena, uint32_t page) {
	arena->park_stall_count += 1u;
	fprintf(stderr, "KV-PARK-STALLED page=%u park_failed=%u stalls=%llu\n", page,
		arena_park_failed_count(arena), (uint64_t)arena->park_stall_count);
	if (arena->park_degraded) return;
	arena->park_degraded = 1u;
	arena->park_degraded_count += 1u;
	fprintf(stderr, "KV-STORE-DEGRADED parks fail with an I/O error: unused prefix pages are discarded "
		"instead of spilled and new work waits for running sequences until a park succeeds\n");
}

static SparkStatus kv_evict_one_for_trim(SparkKvCacheArena *arena, const KvProtectSpec *prot, uint32_t *retry_out) {
	SparkKvCacheBlock *victim = select_resident_eviction_victim(arena, prot, 0u);
	uint32_t last_resort = 0u;
	SparkStatus status;
	*retry_out = 0u;
	if (!victim && arena->evict_function) {
		victim = select_resident_eviction_victim(arena, prot, 1u);
		last_resort = victim != 0 ? 1u : 0u;
	}
	if (!victim) {
		arena->resident_capacity_stall_count += 1u;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	status = arena_evict_resident_block(arena, victim);
	if (status == SPARK_STATUS_IO_ERROR && !last_resort) {
		*retry_out = 1u;
		return SPARK_STATUS_OK;
	}
	if (status == SPARK_STATUS_IO_ERROR) kv_report_park_stall(arena, victim->logical_block_index);
	return status;
}

static SparkStatus blocks_with_prefetch_protection(
	SparkKvCacheArena *arena, const KvProtectSpec *prot, uint32_t target, uint32_t *evicted_out) {
	uint32_t evicted = 0u;
	SparkStatus status = SparkKvCacheArenaValidate(arena);
	if (status != SPARK_STATUS_OK) return status;
	if ((prot && prot->count && !prot->indices) || target > arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while (arena->resident_block_count > target) {
		uint32_t retry = 0u;
		status = kv_evict_one_for_trim(arena, prot, &retry);
		if (status != SPARK_STATUS_OK) {
			if (evicted_out) *evicted_out = evicted;
			return status;
		}
		if (!retry) evicted += 1u;
	}
	if (evicted_out) *evicted_out = evicted;
	return SPARK_STATUS_OK;
}

static SparkStatus room_for_resident_blocks(
	SparkKvCacheArena *arena, const KvProtectSpec *prot, uint32_t new_count) {
	uint32_t target, unassigned = atomic_load(&arena->unassigned_resident_block_count);
	if (new_count > arena->resident_block_capacity) {
		arena->resident_capacity_stall_count += 1u;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ((uint64_t)arena->resident_block_count + arena->reserved_block_count + unassigned + new_count <=
		arena->resident_block_capacity)
		return SPARK_STATUS_OK;
	if ((uint64_t)arena->reserved_block_count + unassigned + new_count > arena->resident_block_capacity) {
		arena->resident_capacity_stall_count += 1u;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	target = arena->resident_block_capacity - (uint32_t)arena->reserved_block_count - unassigned - new_count;
	return blocks_with_prefetch_protection(arena, prot, target, 0);
}

static void cache_prefetch_plan_initialize(
	SparkKvCachePrefetchPlan *plan, uint32_t lane_count, uint32_t requested_count) {
	memset(plan, 0, sizeof(*plan));
	plan->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	plan->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES;
	plan->lane_count = lane_count;
	plan->requested_logical_block_count = requested_count;
}

static void initialize_from_logical_block(
	SparkKvCachePrefetchSourceBlock *sb, uint32_t idx, uint32_t include_value) {
	memset(sb, 0, sizeof(*sb));
	sb->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	sb->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES;
	sb->logical_block_index = idx;
	sb->flags = SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_KEY;
	if (include_value) sb->flags |= SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE;
}

static SparkStatus validate_prefetch_source_block(
	const SparkKvCacheArena *arena, const SparkKvCachePrefetchSourceBlock *sb) {
	if (!sb || sb->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		sb->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sb->logical_block_index >= arena->logical_block_count ||
		!(sb->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS) ||
		(sb->flags & ~SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((sb->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE) && !arena_has_value_payload(arena))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sb->token_capacity && sb->token_count > sb->token_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static void plan_add_source_block(
	SparkKvCachePrefetchPlan *plan, const SparkKvCacheBlock *b, const SparkKvCachePrefetchSourceBlock *sb) {
	uint32_t lane = plan->prefetch_block_count % plan->lane_count;
	SparkKvCachePrefetchBlock *pb = &plan->blocks[plan->prefetch_block_count];
	memset(pb, 0, sizeof(*pb));
	pb->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	pb->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES;
	pb->lane_index = lane;
	pb->logical_block_index = b->logical_block_index;
	pb->resident_slot_index = b->resident_slot_index;
	pb->token_capacity = b->token_capacity;
	pb->first_token_index = sb->first_token_index;
	pb->token_count = sb->token_count;
	pb->flags = sb->flags;
	pb->generation = b->generation;
	pb->parent_hash = sb->parent_hash;
	pb->block_hash = sb->block_hash;
	pb->content_hash = sb->content_hash;
	pb->key_device_address = b->key_device_address;
	pb->value_device_address = b->value_device_address;
	plan->prefetch_block_count += 1u;
	plan->lane_block_counts[lane] += 1u;
}

static SparkStatus arena_reserve_block_residency(
	SparkKvCacheArena *arena, SparkKvCacheBlock *block, const SparkKvCachePrefetchPlan *plan) {
	SparkStatus status;
	KvProtectSpec prot = {plan, 0, 0u};
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) return SPARK_STATUS_OK;
	if (block->residency_reference_count == UINT32_MAX) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED)) {
		status = room_for_resident_blocks(arena, &prot, 1u);
		if (status != SPARK_STATUS_OK) return status;
		status = arena_assign_resident_slot(arena, block);
		if (status != SPARK_STATUS_OK) return status;
		block->flags |= SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
		arena->reserved_block_count += 1u;
	}
	block->residency_reference_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus kv_prefetch_add_one(
	SparkKvCacheArena *arena, const SparkKvCachePrefetchSourceBlock *sb, SparkKvCachePrefetchPlan *plan) {
	SparkKvCacheBlock *block;
	uint32_t idx;
	SparkStatus status = validate_prefetch_source_block(arena, sb);
	if (status != SPARK_STATUS_OK) return status;
	idx = sb->logical_block_index;
	if (prefetch_plan_contains_block(plan, idx)) {
		plan->duplicate_block_count += 1u;
		return SPARK_STATUS_OK;
	}
	block = &arena->blocks[idx];
	if (!(block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) {
		plan->missing_block_count += 1u;
		return SPARK_STATUS_NOT_FOUND;
	}
	if (sb->generation && sb->generation != block->generation) return SPARK_STATUS_HASH_MISMATCH;
	if (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) {
		plan->resident_block_count += 1u;
		return SPARK_STATUS_OK;
	}
	if (plan->prefetch_block_count >= SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	status = arena_reserve_block_residency(arena, block, plan);
	if (status != SPARK_STATUS_OK) return status;
	plan_add_source_block(plan, block, sb);
	plan->reserved_block_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus kv_validate_plan_entry(const SparkKvCachePrefetchBlock *pb, uint32_t lane_count) {
	if (pb->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		pb->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (pb->lane_index >= lane_count || pb->resident_slot_index == SPARK_KV_CACHE_NO_RESIDENT_SLOT ||
		!pb->key_device_address || pb->reserved0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!(pb->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS) ||
		(pb->flags & ~SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus cache_validate_prefetch_plan(const SparkKvCachePrefetchPlan *plan) {
	uint32_t i;
	if (!plan || plan->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		plan->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!plan->lane_count || plan->lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT ||
		plan->prefetch_block_count > SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (i = 0u; i < plan->prefetch_block_count; ++i) {
		SparkStatus st = kv_validate_plan_entry(&plan->blocks[i], plan->lane_count);
		if (st != SPARK_STATUS_OK) return st;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arena_validate_plan_block(
	const SparkKvCacheArena *arena, const SparkKvCachePrefetchBlock *pb) {
	const SparkKvCacheBlock *b;
	uint32_t res_mask = SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED;
	if (pb->logical_block_index >= arena->logical_block_count ||
		pb->resident_slot_index >= arena->resident_block_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	b = &arena->blocks[pb->logical_block_index];
	if (!(b->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED)) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if (b->generation != pb->generation) SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
	if (b->resident_slot_index != pb->resident_slot_index || b->key_device_address != pb->key_device_address ||
		b->value_device_address != pb->value_device_address)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (!b->residency_reference_count || !(b->flags & res_mask) ||
		arena->resident_slot_logical_block_indices[b->resident_slot_index] != b->logical_block_index)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t source_mode_is_valid(uint32_t flags) {
	uint32_t count = ((flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) != 0u) +
		((flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_POSIX_FD_SOURCE) != 0u);
	return count == 1u;
}

static uint32_t copy_flags_are_valid(uint32_t flags) {
	return (flags & SPARK_KV_CACHE_PREFETCH_BACKEND_DEFAULT_COPY_FLAGS) != 0u;
}

static SparkStatus kv_backend_validate_one(
	uint32_t flags, uint64_t stride, uint64_t xfer, const void *base, int32_t fd) {
	if (!stride || !xfer || xfer > stride) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) && !base)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_POSIX_FD_SOURCE) && fd < 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus kv_backend_validate_sources(const SparkKvCacheAsyncPrefetchBackendConfiguration *c) {
	SparkStatus st;
	if (c->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS) {
		st = kv_backend_validate_one(c->flags, c->key_source_stride_bytes, c->key_transfer_bytes,
			c->key_source_base, c->key_file_descriptor);
		if (st != SPARK_STATUS_OK) return st;
	}
	if (c->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS) {
		st = kv_backend_validate_one(c->flags, c->value_source_stride_bytes, c->value_transfer_bytes,
			c->value_source_base, c->value_file_descriptor);
		if (st != SPARK_STATUS_OK) return st;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus prefetch_backend_validate_configuration(
	const SparkKvCacheAsyncPrefetchBackendConfiguration *c) {
	if (!c || c->abi_version != SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION ||
		c->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BACKEND_CONFIGURATION_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((c->flags & ~SPARK_KV_CACHE_PREFETCH_BACKEND_KNOWN_FLAGS) ||
		!source_mode_is_valid(c->flags) || !copy_flags_are_valid(c->flags))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!c->lane_count || c->lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT ||
		!c->max_inflight_prefetch_count ||
		c->max_inflight_prefetch_count > SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!c->logical_block_count || (c->source_entry_count && !c->source_entries))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return kv_backend_validate_sources(c);
}

static SparkStatus async_prefetch_backend_validate(const SparkKvCacheAsyncPrefetchBackend *b) {
	if (!b || b->abi_version != SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION ||
		b->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BACKEND_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((b->flags & ~SPARK_KV_CACHE_PREFETCH_BACKEND_KNOWN_FLAGS) ||
		!source_mode_is_valid(b->flags) || !copy_flags_are_valid(b->flags))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!b->lane_count || b->lane_count > SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT ||
		!b->max_inflight_prefetch_count ||
		b->max_inflight_prefetch_count > SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!b->logical_block_count || !b->blocks_per_poll) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS) &&
		(!b->key_source_stride_bytes || !b->key_transfer_bytes))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS) &&
		(!b->value_source_stride_bytes || !b->value_transfer_bytes))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkKvCacheAsyncPrefetchRequest *prefetch_backend_find_request(
	SparkKvCacheAsyncPrefetchBackend *b, uint64_t prefetch_id) {
	uint32_t i;
	for (i = 0u; i < b->max_inflight_prefetch_count; ++i)
		if (b->requests[i].active && b->requests[i].prefetch_id == prefetch_id) return &b->requests[i];
	return 0;
}

static SparkKvCacheAsyncPrefetchRequest *backend_find_free_request(SparkKvCacheAsyncPrefetchBackend *b) {
	uint32_t i;
	for (i = 0u; i < b->max_inflight_prefetch_count; ++i)
		if (!b->requests[i].active) return &b->requests[i];
	return 0;
}

static void prefetch_backend_clear_request(SparkKvCacheAsyncPrefetchRequest *req) {
	if (!req) return;
	memset(req, 0, sizeof(*req));
	req->abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
	req->descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_REQUEST_DESCRIPTOR_BYTES;
}

static uint32_t backend_source_entry_matches(
	const SparkKvCachePrefetchBackendSourceEntry *e, const SparkKvCachePrefetchBlock *pb) {
	if (e->abi_version != SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION ||
		e->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BACKEND_SOURCE_ENTRY_DESCRIPTOR_BYTES)
		return 0u;
	if (e->content_hash && e->content_hash == pb->content_hash) return 1u;
	if (e->block_hash && e->block_hash == pb->block_hash &&
		(!e->parent_hash || e->parent_hash == pb->parent_hash))
		return 1u;
	return e->logical_block_index != SPARK_KV_CACHE_NO_BLOCK &&
		e->logical_block_index == pb->logical_block_index;
}

static const SparkKvCachePrefetchBackendSourceEntry *backend_find_source_entry(
	const SparkKvCacheAsyncPrefetchBackend *b, const SparkKvCachePrefetchBlock *pb) {
	uint32_t i;
	if (!b->source_entries || !b->source_entry_count) return 0;
	for (i = 0u; i < b->source_entry_count; ++i)
		if (backend_source_entry_matches(&b->source_entries[i], pb)) return &b->source_entries[i];
	return 0;
}

static SparkStatus prefetch_backend_resolve_source(
	const SparkKvCacheAsyncPrefetchBackend *b, const SparkKvCachePrefetchBlock *pb, uint32_t key_src,
	const void **mem_out, uint64_t *off_out) {
	const SparkKvCachePrefetchBackendSourceEntry *e;
	uint64_t stride = key_src ? b->key_source_stride_bytes : b->value_source_stride_bytes;
	uint64_t off = (uint64_t)pb->logical_block_index * stride;
	const void *base = key_src ? b->key_source_base : b->value_source_base;
	if (!mem_out || !off_out || pb->logical_block_index >= b->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	e = backend_find_source_entry(b, pb);
	if (e) {
		const void *addr = key_src ? e->key_source_address : e->value_source_address;
		off = key_src ? e->key_source_offset_bytes : e->value_source_offset_bytes;
		if ((b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) && addr) {
			*mem_out = addr;
			*off_out = off;
			return SPARK_STATUS_OK;
		}
	}
	*off_out = off;
	if (b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) {
		if (!base) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		*mem_out = (const void *)((const uint8_t *)base + off);
	} else {
		*mem_out = 0;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus backend_copy_one_payload(
	SparkKvCacheAsyncPrefetchBackend *b, const SparkKvCachePrefetchBlock *pb, uint32_t key_payload) {
	const void *mem_src = 0;
	uint64_t off = 0u;
	uint64_t xfer = key_payload ? b->key_transfer_bytes : b->value_transfer_bytes;
	uintptr_t dst = key_payload ? pb->key_device_address : pb->value_device_address;
	SparkStatus status;
	if (!dst) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = prefetch_backend_resolve_source(b, pb, key_payload, &mem_src, &off);
	if (status != SPARK_STATUS_OK) return status;
	if (b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE) {
		memcpy((void *)dst, mem_src, (size_t)xfer);
	} else {
		int32_t fd = key_payload ? b->key_file_descriptor : b->value_file_descriptor;
		if (fd < 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		status = SparkIoPreadAll(fd, (void *)dst, (size_t)xfer, off);
		if (status != SPARK_STATUS_OK) return status;
	}
	if (key_payload) b->copied_key_block_count += 1u;
	else b->copied_value_block_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus backend_copy_one_block(
	SparkKvCacheAsyncPrefetchBackend *b, const SparkKvCachePrefetchBlock *pb) {
	SparkStatus status;
	if (!pb || pb->abi_version != SPARK_KV_CACHE_ABI_VERSION ||
		pb->descriptor_bytes != SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES ||
		pb->logical_block_index >= b->logical_block_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS) &&
		(pb->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_KEY)) {
		status = backend_copy_one_payload(b, pb, 1u);
		if (status != SPARK_STATUS_OK) return status;
	}
	if ((b->flags & SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS) &&
		(pb->flags & SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE)) {
		status = backend_copy_one_payload(b, pb, 0u);
		if (status != SPARK_STATUS_OK) return status;
	}
	return SPARK_STATUS_OK;
}

#endif
