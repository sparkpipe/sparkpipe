#pragma once

#include <stdatomic.h>
#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_KV_CACHE_ABI_VERSION 7u
#define SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheConfiguration))
#define SPARK_KV_CACHE_ARENA_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheArena))
#define SPARK_KV_CACHE_BLOCK_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheBlock))
#define SPARK_KV_CACHE_BLOCK_VIEW_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheBlockView))
#define SPARK_KV_BLOCK_TABLE_VIEW_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvBlockTableView))

#define SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED 0x00000001u
#define SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT 0x00000002u
#define SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED 0x00000004u
#define SPARK_KV_CACHE_BLOCK_FLAG_DIRTY 0x00000008u
#define SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID 0x00000010u
#define SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED 0x00000020u
#define SPARK_KV_CACHE_BLOCK_FLAG_SHARED 0x00000040u

#define SPARK_KV_CACHE_NO_BLOCK 0xffffffffu
#define SPARK_KV_CACHE_NO_RESIDENT_SLOT 0xffffffffu

#define SPARK_KV_CACHE_EVICTION_POLICY_LRU 0u
#define SPARK_KV_CACHE_EVICTION_POLICY_REUSE_VALUE 1u

#define SPARK_KV_CACHE_REUSE_VALUE_RESTORE_WEIGHT (1ULL << 40)
#define SPARK_KV_CACHE_REUSE_VALUE_DIRTY_BONUS (1ULL << 20)
#define SPARK_KV_CACHE_REUSE_VALUE_AGE_CLAMP (1ULL << 54)
#define SPARK_KV_CACHE_REUSE_VALUE_RESTORE_CLAMP (1ULL << 16)

#define SPARK_KV_CACHE_MAX_BLOCK_TOKENS 256u

#define SPARK_KV_CACHE_MAX_LAYER_COUNT 256u

#define SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE 1u
#define SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE 2u
#define SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE_FP8_E4M3 3u
#define SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE_FP8_E4M3 4u

#define SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheCapacityRequest))
#define SPARK_KV_CACHE_CAPACITY_ESTIMATE_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheCapacityEstimate))

typedef struct SparkKvCacheCapacityRequest {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t layout;
    uint32_t context_token_count;
    uint32_t block_token_count;
    uint32_t layer_count;
    uint32_t head_count;
    uint32_t query_key_head_dimension;
    uint32_t value_head_dimension;
    uint32_t compressed_dimension;
    uint32_t position_dimension;
    uint32_t bytes_per_scalar;
    uint32_t fp8_scale_block_size;
    uint32_t index_key_layer_count;
    uint32_t index_key_dimension;
    uint32_t index_key_bytes_per_scalar;
    uint64_t cache_bytes_per_rank;
} SparkKvCacheCapacityRequest;

typedef struct SparkKvCacheCapacityEstimate {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t layout;
    uint32_t context_token_count;
    uint32_t block_token_count;
    uint32_t layer_count;
    uint32_t block_count_per_context;
    uint32_t contexts_per_rank;
    uint32_t reserved0;
    uint64_t attention_bytes_per_token_per_layer;
    uint64_t index_key_bytes_per_token;
    uint64_t bytes_per_block_per_layer;
    uint64_t bytes_per_context_per_rank;
    uint64_t unused_cache_bytes_per_rank;
} SparkKvCacheCapacityEstimate;

#define SPARK_KV_CACHE_PREFETCH_SOURCE_BLOCK_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCachePrefetchSourceBlock))
#define SPARK_KV_CACHE_PREFETCH_BLOCK_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCachePrefetchBlock))
#define SPARK_KV_CACHE_PREFETCH_PLAN_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCachePrefetchPlan))
#define SPARK_KV_CACHE_PREFETCH_CURSOR_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCachePrefetchCursor))
#define SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT 1024u
#define SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY 4096u

#define SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_KEY 0x00000001u
#define SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE 0x00000002u
#define SPARK_KV_CACHE_PREFETCH_BLOCK_DEFAULT_FLAGS \
    (SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_KEY | \
     SPARK_KV_CACHE_PREFETCH_BLOCK_FLAG_VALUE)

#define SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION 1u
#define SPARK_KV_CACHE_PREFETCH_BACKEND_CONFIGURATION_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheAsyncPrefetchBackendConfiguration))
#define SPARK_KV_CACHE_PREFETCH_BACKEND_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheAsyncPrefetchBackend))
#define SPARK_KV_CACHE_PREFETCH_BACKEND_SOURCE_ENTRY_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCachePrefetchBackendSourceEntry))
#define SPARK_KV_CACHE_PREFETCH_BACKEND_REQUEST_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkKvCacheAsyncPrefetchRequest))
#define SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY 8u

#define SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE 0x00000001u
#define SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_POSIX_FD_SOURCE 0x00000002u
#define SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS 0x00000004u
#define SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS 0x00000008u
#define SPARK_KV_CACHE_PREFETCH_BACKEND_DEFAULT_COPY_FLAGS \
    (SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS | \
     SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_VALUE_BLOCKS)
#define SPARK_KV_CACHE_PREFETCH_BACKEND_KNOWN_FLAGS \
    (SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE | \
     SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_POSIX_FD_SOURCE | \
     SPARK_KV_CACHE_PREFETCH_BACKEND_DEFAULT_COPY_FLAGS)

typedef struct SparkKvCachePrefetchSourceBlock {
    uint32_t abi_version, descriptor_bytes;
    uint32_t logical_block_index, token_capacity;
    uint32_t first_token_index, token_count;
    uint32_t flags, reserved0;
    uint64_t generation;
    uint64_t parent_hash, block_hash, content_hash;
} SparkKvCachePrefetchSourceBlock;

typedef struct SparkKvCachePrefetchBlock {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t lane_index;
    uint32_t logical_block_index;
    uint32_t resident_slot_index;
    uint32_t token_capacity;
    uint32_t first_token_index;
    uint32_t token_count;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t generation;
    uint64_t parent_hash;
    uint64_t block_hash;
    uint64_t content_hash;
    uintptr_t key_device_address;
    uintptr_t value_device_address;
} SparkKvCachePrefetchBlock;

typedef struct SparkKvCachePrefetchPlan {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t lane_count;
    uint32_t requested_logical_block_count;
    uint32_t prefetch_block_count;
    uint32_t resident_block_count;
    uint32_t reserved_block_count;
    uint32_t duplicate_block_count;
    uint32_t missing_block_count;
    uint32_t lane_block_counts[SPARK_KV_CACHE_MAX_PREFETCH_LANE_COUNT];
    SparkKvCachePrefetchBlock blocks[
        SPARK_KV_CACHE_PREFETCH_BLOCK_CAPACITY];
} SparkKvCachePrefetchPlan;

typedef struct SparkKvCachePrefetchCursor {
    uint32_t abi_version, descriptor_bytes;
    uint32_t logical_block_count;
    uint32_t next_logical_block_index;
} SparkKvCachePrefetchCursor;

typedef struct SparkKvCachePrefetchBackendSourceEntry {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t logical_block_index;
    uint32_t reserved0;
    uint64_t parent_hash;
    uint64_t block_hash;
    uint64_t content_hash;
    uint64_t key_source_offset_bytes;
    uint64_t value_source_offset_bytes;
    const void *key_source_address;
    const void *value_source_address;
} SparkKvCachePrefetchBackendSourceEntry;

typedef struct SparkKvCacheAsyncPrefetchBackendConfiguration {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t flags;
    uint32_t lane_count;
    uint32_t max_inflight_prefetch_count;
    uint32_t logical_block_count;
    uint32_t source_entry_count;
    uint32_t blocks_per_poll;
    uint64_t key_source_stride_bytes;
    uint64_t value_source_stride_bytes;
    uint64_t key_transfer_bytes;
    uint64_t value_transfer_bytes;
    const void *key_source_base;
    const void *value_source_base;
    const SparkKvCachePrefetchBackendSourceEntry *source_entries;
    int32_t key_file_descriptor;
    int32_t value_file_descriptor;
} SparkKvCacheAsyncPrefetchBackendConfiguration;

typedef struct SparkKvCacheAsyncPrefetchRequest {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t active;
    uint32_t completed_block_count;
    uint64_t prefetch_id;
    SparkStatus terminal_status;
    uint32_t reserved0;
    SparkKvCachePrefetchPlan prefetch_plan;
} SparkKvCacheAsyncPrefetchRequest;

typedef struct SparkKvCacheAsyncPrefetchBackend {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t flags;
    uint32_t lane_count;
    uint32_t max_inflight_prefetch_count;
    uint32_t logical_block_count;
    uint32_t source_entry_count;
    uint32_t blocks_per_poll;
    uint64_t key_source_stride_bytes;
    uint64_t value_source_stride_bytes;
    uint64_t key_transfer_bytes;
    uint64_t value_transfer_bytes;
    const void *key_source_base;
    const void *value_source_base;
    const SparkKvCachePrefetchBackendSourceEntry *source_entries;
    int32_t key_file_descriptor;
    int32_t value_file_descriptor;
    uint64_t started_prefetch_count;
    uint64_t completed_prefetch_count;
    uint64_t failed_prefetch_count;
    uint64_t copied_key_block_count;
    uint64_t copied_value_block_count;
    uint64_t busy_poll_count;
    SparkKvCacheAsyncPrefetchRequest requests[
        SPARK_KV_CACHE_PREFETCH_BACKEND_INFLIGHT_CAPACITY];
} SparkKvCacheAsyncPrefetchBackend;

typedef struct SparkKvCacheBlock {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t flags;
    uint32_t logical_block_index;
    uint32_t token_capacity;
    uint32_t reference_count;
    uint32_t resident_slot_index;
    uint32_t residency_reference_count;
    uint32_t free_next;
    uint32_t restore_count;
    uint64_t generation;
    uint64_t last_used_epoch;
    uintptr_t key_device_address;
    uintptr_t value_device_address;
    uint32_t keep_priority;
    uint32_t keep_reserved;
    uint64_t keep_deadline_ns;
} SparkKvCacheBlock;

typedef SparkStatus (*SparkKvCacheEvictFunction)(void *context, uint32_t logical_block_index,
    uint32_t resident_slot_index,
    uint64_t generation, uintptr_t key_device_address, uint64_t key_bytes, uintptr_t value_device_address,
    uint64_t value_bytes);

typedef struct SparkKvCacheConfiguration {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t logical_block_count;
    uint32_t block_token_count;
    uint32_t resident_block_capacity;
    uint32_t layer_count;
    uint32_t kv_head_count;
    uint32_t head_dim;
    uint32_t bytes_per_scalar;
    uint64_t key_block_stride_bytes;
    uint64_t value_block_stride_bytes;
    void *key_device_base;
    void *value_device_base;
    SparkKvCacheBlock *blocks;
    uint32_t *resident_slot_logical_block_indices;
    SparkKvCacheEvictFunction evict_function;
    void *evict_context;
} SparkKvCacheConfiguration;

typedef struct SparkKvCacheBlockView {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t logical_block_index;
    uint32_t resident_slot_index;
    uint32_t flags;
    uint32_t token_capacity;
    uint32_t layer_count;
    uint32_t kv_head_count;
    uint32_t head_dim;
    uint32_t bytes_per_scalar;
    uint64_t generation;
    uint64_t key_block_stride_bytes;
    uint64_t value_block_stride_bytes;
    uintptr_t key_device_address;
    uintptr_t value_device_address;
} SparkKvCacheBlockView;

typedef struct SparkKvBlockTableView {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t block_token_count;
    uint32_t lane_count;
    uint32_t lane_stride;
    uint32_t lane_capacity;
    const uint32_t *logical_block_indices;
    const uint32_t *resident_slot_indices;
    const uint32_t *lane_logical_block_counts;
    const uint32_t *host_logical_block_indices;
    const uint32_t *host_resident_slot_indices;
    const uint32_t *host_lane_logical_block_counts;
} SparkKvBlockTableView;

typedef struct SparkKvCacheArena {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t logical_block_count;
    uint32_t block_token_count;
    uint32_t resident_block_capacity;
    uint32_t layer_count;
    uint32_t kv_head_count;
    uint32_t head_dim;
    uint32_t bytes_per_scalar;
    uint64_t key_block_stride_bytes;
    uint64_t value_block_stride_bytes;
    uintptr_t key_device_base;
    uintptr_t value_device_base;
    SparkKvCacheBlock *blocks;
    uint32_t *resident_slot_logical_block_indices;
    SparkKvCacheEvictFunction evict_function;
    void *evict_context;
    uint32_t free_logical_block_head;
    uint32_t next_resident_slot_scan;
    uint32_t eviction_policy;
    atomic_uint unassigned_resident_block_count;
    uint64_t park_failure_count;
    uint64_t park_backing_full_count;
    uint64_t park_stall_count;
    uint64_t epoch;
    uint64_t allocated_block_count;
    uint64_t recycled_block_count;
    uint64_t resident_block_count;
    uint64_t reserved_block_count;
    uint64_t resident_evicted_block_count;
    uint64_t resident_capacity_stall_count;
    uint64_t retained_block_count;
    uint64_t released_reference_count;
    uint32_t park_degraded;
    uint64_t park_degraded_count;
    uint32_t shared_page_base;
    uint32_t shared_page_count;
    uint32_t shared_block_count;
} SparkKvCacheArena;

SparkStatus SparkKvCacheEstimateCapacity(const SparkKvCacheCapacityRequest *request,
    SparkKvCacheCapacityEstimate *estimate);

SparkStatus SparkKvCacheArenaInitialize(SparkKvCacheArena *arena,
    const SparkKvCacheConfiguration *configuration);

SparkStatus SparkKvArenaReserveUnassigned(SparkKvCacheArena *arena, uint32_t block_count);
#define SparkKvCacheArenaReserveUnassignedResidentBlocks SparkKvArenaReserveUnassigned
SparkStatus SparkKvArenaConsumeUnassigned(SparkKvCacheArena *arena, uint32_t block_count);
#define SparkKvCacheArenaConsumeUnassignedResidentBlocks SparkKvArenaConsumeUnassigned
SparkStatus SparkKvArenaReleaseUnassigned(SparkKvCacheArena *arena, uint32_t block_count);
#define SparkKvCacheArenaReleaseUnassignedResidentBlocks SparkKvArenaReleaseUnassigned
uint32_t SparkKvArenaUnassignedCount(const SparkKvCacheArena *arena);
#define SparkKvCacheArenaUnassignedResidentBlockCount SparkKvArenaUnassignedCount

SparkStatus SparkKvArenaAcquireBlock(SparkKvCacheArena *arena, uint32_t *logical_block_index_out);
#define SparkKvCacheArenaAcquireBlock SparkKvArenaAcquireBlock
SparkStatus SparkKvArenaRecycleBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaRecycleBlock SparkKvArenaRecycleBlock
SparkStatus SparkKvArenaRetainBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaRetainBlock SparkKvArenaRetainBlock
SparkStatus SparkKvArenaReleaseRef(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaReleaseBlockReference SparkKvArenaReleaseRef
SparkStatus SparkKvArenaPinBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaPinResidentBlock SparkKvArenaPinBlock
SparkStatus SparkKvArenaUnpinBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaUnpinResidentBlock SparkKvArenaUnpinBlock
SparkStatus SparkKvArenaMarkDirty(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaMarkBlockDirty SparkKvArenaMarkDirty
SparkStatus SparkKvArenaMarkResident(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaMarkBlockResident SparkKvArenaMarkResident
SparkStatus SparkKvArenaAdoptSlot(SparkKvCacheArena *arena,
    uint32_t logical_block_index, uint32_t resident_slot_index);
#define SparkKvCacheArenaAdoptResidentSlot SparkKvArenaAdoptSlot
SparkStatus SparkKvArenaParkBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaParkResidentBlock SparkKvArenaParkBlock
SparkStatus SparkKvArenaRestoreParked(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaMarkParkedBlockResident SparkKvArenaRestoreParked
uint32_t SparkKvArenaIsParkable(const SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaBlockIsParkable SparkKvArenaIsParkable
SparkStatus SparkKvArenaSetWindow(SparkKvCacheArena *arena,
    uint32_t shared_page_base, uint32_t shared_page_count);
#define SparkKvCacheArenaSetSharedWindow SparkKvArenaSetWindow
SparkStatus SparkKvArenaAdoptShared(SparkKvCacheArena *arena,
    uint32_t window_slot, uint32_t *logical_block_index_out);
#define SparkKvCacheArenaAdoptSharedBlock SparkKvArenaAdoptShared
SparkStatus SparkKvArenaFreeBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaFreeBlock SparkKvArenaFreeBlock
SparkStatus SparkKvArenaEvictBlock(SparkKvCacheArena *arena, uint32_t logical_block_index);
#define SparkKvCacheArenaMarkBlockNonResident SparkKvArenaEvictBlock

SparkStatus SparkKvArenaBuildPlan(SparkKvCacheArena *arena,
    const uint32_t *logical_block_indices, uint32_t logical_block_count,
    uint32_t lane_count, SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheArenaBuildPrefetchPlan SparkKvArenaBuildPlan
SparkStatus SparkKvPrefetchCursorInit(SparkKvCachePrefetchCursor *cursor,
    uint32_t logical_block_count);
#define SparkKvCachePrefetchCursorInitialize SparkKvPrefetchCursorInit
SparkStatus SparkKvArenaNextPlan(SparkKvCacheArena *arena,
    const uint32_t *logical_block_indices, uint32_t lane_count,
    SparkKvCachePrefetchCursor *cursor, SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheArenaBuildNextPrefetchPlan SparkKvArenaNextPlan
SparkStatus SparkKvArenaPlanSources(SparkKvCacheArena *arena,
    const SparkKvCachePrefetchSourceBlock *source_blocks, uint32_t source_block_count,
    uint32_t lane_count, SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheArenaBuildPrefetchPlanFromSourceBlocks SparkKvArenaPlanSources
SparkStatus SparkKvArenaCommitPlan(SparkKvCacheArena *arena,
    const SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheArenaMarkPrefetchPlanResident SparkKvArenaCommitPlan
SparkStatus SparkKvArenaCommitGuarded(SparkKvCacheArena *arena,
    const SparkKvCachePrefetchPlan *prefetch_plan,
    const uint32_t *protected_logical_block_indices, uint32_t protected_logical_block_count);
#define SparkKvCacheArenaMarkPrefetchPlanResidentWithProtectedBlocks SparkKvArenaCommitGuarded
SparkStatus SparkKvArenaCancelPlan(SparkKvCacheArena *arena,
    const SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheArenaCancelPrefetchPlan SparkKvArenaCancelPlan
SparkStatus SparkKvArenaTrimBlocks(SparkKvCacheArena *arena,
    const uint32_t *protected_logical_block_indices, uint32_t protected_logical_block_count,
    uint32_t target_resident_block_count, uint32_t *evicted_block_count_out);
#define SparkKvCacheArenaTrimResidentBlocks SparkKvArenaTrimBlocks
SparkStatus SparkKvArenaResolveBlock(const SparkKvCacheArena *arena,
    uint32_t logical_block_index, SparkKvCacheBlockView *block_view);
#define SparkKvCacheArenaResolveBlock SparkKvArenaResolveBlock
SparkStatus SparkKvArenaPinTable(SparkKvCacheArena *arena,
    const uint32_t *logical_block_indices, uint32_t block_count, uint32_t *resident_slot_indices);
#define SparkKvCacheArenaPinResidentTable SparkKvArenaPinTable
SparkStatus SparkKvArenaUnpinTable(SparkKvCacheArena *arena,
    const uint32_t *logical_block_indices, uint32_t block_count);
#define SparkKvCacheArenaUnpinResidentTable SparkKvArenaUnpinTable

SparkStatus SparkKvPrefetchBackendInit(SparkKvCacheAsyncPrefetchBackend *backend,
    const SparkKvCacheAsyncPrefetchBackendConfiguration *configuration);
#define SparkKvCacheAsyncPrefetchBackendInitialize SparkKvPrefetchBackendInit
SparkStatus SparkKvPrefetchBackendStart(void *context,
    uint64_t prefetch_id, const SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheAsyncPrefetchBackendStart SparkKvPrefetchBackendStart
SparkStatus SparkKvPrefetchBackendPoll(void *context,
    uint64_t prefetch_id, const SparkKvCachePrefetchPlan *prefetch_plan);
#define SparkKvCacheAsyncPrefetchBackendPoll SparkKvPrefetchBackendPoll

SparkStatus SparkKvCacheArenaReset(SparkKvCacheArena *arena);

#ifdef __cplusplus
}
#endif

static inline uint32_t SparkKvProtectedHasBlock(const uint32_t *protected_indices,
    uint32_t protected_count, uint32_t logical_block_index)
{
    uint32_t idx;
    if (protected_count != 0u && protected_indices == 0) {
        return 0u;
    }
    for (idx = 0u; idx < protected_count; ++idx) {
        if (protected_indices[idx] == logical_block_index) {
            return 1u;
        }
    }
    return 0u;
}

#define SparkKvProtectedBlockListContainsBlock SparkKvProtectedHasBlock
