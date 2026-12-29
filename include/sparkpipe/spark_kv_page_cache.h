#pragma once

#include <stdint.h>

#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_kv_page_store.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_model_driver.h"
#include "sparkpipe/spark_status.h"

struct SparkKvSharedIndex;

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_KV_PAGE_CACHE_ABI_VERSION 18u
#define SPARK_KV_PAGE_CACHE_NO_INDEX UINT32_MAX
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID UINT32_C(0x00000001)
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS UINT32_C(0x00000002)
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED UINT32_C(0x00000004)
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE UINT32_C(0x00000008)
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED_STATE UINT32_C(0x00000010)
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PERSIST_STATE UINT32_C(0x00000020)
#define SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED UINT32_C(0x00000040)
#define SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES 256u
#define SPARK_KV_PAGE_CACHE_RECENT_STATES 4u
#define SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_PAGES 2u
#define SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_STATE 3u
#define SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE UINT32_C(0x00000001)
#define SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE UINT32_C(0x00000002)
#define SPARK_KV_PAGE_CACHE_MUTATION_EXTENDED_MUTABLE UINT32_C(0x00000004)
#define SPARK_KV_PAGE_CACHE_KNOWN_MUTATIONS \
	(SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE | \
	 SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE | \
	 SPARK_KV_PAGE_CACHE_MUTATION_EXTENDED_MUTABLE)

typedef struct SparkKvPageCacheEntry {
	uint32_t flags;
	uint32_t token_count;
	uint32_t page_count;
	uint32_t parent_entry_index;
	uint32_t logical_page_index;
	uint32_t reference_count;
	uint32_t hash_next;
	uint32_t free_next;
	uint32_t lru_prev;
	uint32_t lru_next;
	uint32_t priority;
	uint32_t state_mark;
	uint64_t last_used_epoch;
	uint64_t used_seconds;
	SparkModelDriverCacheIdentity identity;
} SparkKvPageCacheEntry;

typedef struct SparkKvPageCacheSequence {
	uint64_t sequence_id;
	uint64_t generation;
	uint32_t next_token_position;
	uint32_t terminal_entry_index;
	uint32_t mutable_logical_page_index;
	uint32_t mutable_first_token_index;
	uint32_t mutable_page_count;
	uint32_t mutable_following_pages[SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES - 1u];
	uint32_t mutable_block_identity_count;
	SparkModelDriverCacheIdentity mutable_block_identities[SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES - 1u];
} SparkKvPageCacheSequence;

typedef struct SparkKvPageCacheSnapshotLink {
	uint32_t token_count;
	uint32_t reserved0;
	SparkModelDriverCacheIdentity identity;
} SparkKvPageCacheSnapshotLink;

typedef struct SparkKvPageCacheSnapshot {
	SparkKvSnapshotStore *store;
	uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES];
	uint32_t page_capacity;
	uint32_t reserved0;
	SparkKvPageCacheSnapshotLink *links;
	uint8_t *page;
	uint8_t *state;
	uint64_t save_count;
	uint64_t save_page_count;
	uint64_t save_ns;
	uint64_t save_failure_count;
	uint64_t save_deferred_count;
	uint64_t restore_count;
	uint64_t restore_page_count;
	uint64_t restore_ns;
	uint64_t restore_miss_count;
	uint64_t restore_corrupt_count;
	uint64_t restore_read_error_count;
	uint64_t restore_failure_count;
	SparkStatus last_save_status;
	SparkStatus last_restore_status;
	uint32_t *pending_terminals;
	uint32_t pending_capacity;
	uint32_t pending_head;
	uint32_t pending_count;
	uint32_t in_flight;
	uint32_t full_logged;
	uint32_t head_saved_pages;
	uint32_t in_flight_entry;
	uint64_t head_start_ns;
	uint64_t save_mark_count;
	uint64_t save_skipped_count;
	uint64_t save_cancelled_count;
	uint64_t evicted_unsaved_count;
	uint64_t demote_queued_count;
	uint64_t park_save_queued_count;
	uint64_t write_failed_count;
	uint64_t write_resaved_count;
} SparkKvPageCacheSnapshot;

#define SPARK_KV_PAGE_CACHE_RESTORE_DONE 0u
#define SPARK_KV_PAGE_CACHE_RESTORE_NEED_PAGE 1u
#define SPARK_KV_PAGE_CACHE_RESTORE_NEED_STATE 2u

typedef struct SparkKvPageCacheRestoreJob {
	SparkModelDriverCacheIdentity identity;
	uint32_t token_count;
	uint32_t page_count;
	uint32_t next_page;
	uint32_t parent;
	uint32_t need;
	uint32_t imported_pages;
	uint32_t read_errors;
	uint32_t reserved0;
	uint64_t start_ns;
	SparkKvPageCacheSnapshotLink *links;
	uint8_t *page;
	uint8_t *state;
} SparkKvPageCacheRestoreJob;

typedef struct SparkKvPageCacheResidentRecord {
	SparkModelDriverCacheIdentity identity;
	uint32_t token_count;
	uint32_t page_count;
	uint32_t resident_slot;
	uint32_t parent_record;
	uint32_t flags;
	uint32_t reserved0;
	uint64_t used_seconds;
} SparkKvPageCacheResidentRecord;

typedef struct SparkKvPageCacheSaveOrder {
	uint64_t last_used_epoch;
	uint32_t entry_index;
	uint32_t reserved0;
} SparkKvPageCacheSaveOrder;

#define SPARK_KV_PAGE_CACHE_SAVE_DEVICE 1u
#define SPARK_KV_PAGE_CACHE_SAVE_BACKING 2u

typedef struct SparkKvPageCacheSaveWork {
	uint32_t terminal_entry_index;
	uint32_t entry_index;
	uint32_t logical_page_index;
	uint32_t source;
	uint32_t pinned;
	uint32_t file_kind;
	uint64_t generation;
	uintptr_t key_device_address;
	uint64_t key_bytes;
	uintptr_t value_device_address;
	uint64_t value_bytes;
	uint8_t *page;
	uint8_t *state;
	SparkKvSnapshotWriteTicket ticket;
} SparkKvPageCacheSaveWork;

typedef struct SparkKvPageCacheUnread {
	uint32_t tag;
	uint32_t used_seconds;
} SparkKvPageCacheUnread;

typedef struct SparkKvPageCacheConfiguration {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t sequence_capacity;
	uint32_t entry_capacity;
	uint32_t hash_bucket_count;
	uint32_t reserved0;
	SparkKvCacheArena *kv_cache_arena;
	SparkKvPageStore *page_store;
	SparkKvPageCacheEntry *entries;
	SparkKvPageCacheSequence *sequences;
	uint32_t *hash_bucket_heads;
	uint32_t *entry_indices_by_logical_page;
} SparkKvPageCacheConfiguration;

typedef SparkStatus (*SparkKvPageCacheCopyPageFunction)(
    void *context,
    uint32_t source_logical_page,
    uint32_t destination_logical_page);
typedef SparkStatus (*SparkKvPageCacheRetireCopiesFunction)(void *context, uint32_t require_all);
typedef uint32_t (*SparkKvPageCacheCopyPinsFunction)(void *context, uint32_t logical_page);
typedef SparkStatus (*SparkKvPageCacheDeferFreeFunction)(void *context, uint32_t logical_page);

typedef struct SparkKvPageCacheDeviceCopy {
	SparkKvPageCacheCopyPageFunction copy_page;
	SparkKvPageCacheRetireCopiesFunction retire_copies;
	SparkKvPageCacheCopyPinsFunction destination_pins;
	SparkKvPageCacheDeferFreeFunction defer_free;
	void *context;
} SparkKvPageCacheDeviceCopy;

typedef struct SparkKvPageCache {
	uint32_t abi_version;
	uint32_t descriptor_bytes;
	uint32_t sequence_capacity;
	uint32_t entry_capacity;
	uint32_t hash_bucket_count;
	uint32_t free_entry_head;
	uint32_t live_sequence_count;
	uint32_t lru_head;
	uint32_t lru_tail;
	SparkKvCacheArena *kv_cache_arena;
	SparkKvPageStore *page_store;
	SparkKvPageStore *state_store;
	SparkKvPageCacheSnapshot *snapshot;
	SparkKvWriteMeter *write_meter;
	uint32_t admission_priority;
	uint64_t admission_deadline_ns;
	uint32_t reserved_priority;
	SparkKvPageCacheEntry *entries;
	SparkKvPageCacheSequence *sequences;
	uint32_t *hash_bucket_heads;
	uint32_t *entry_indices_by_logical_page;
	uint64_t epoch;
	uint64_t prefix_hit_count;
	uint64_t prefix_miss_count;
	uint64_t published_page_count;
	uint64_t deduplicated_page_count;
	uint64_t stateful_dedup_lost_count;
	uint64_t state_demoted_count;
	uint64_t state_promoted_count;
	uint32_t state_anchor_token_count;
	uint32_t state_pass;
	uint64_t state_superseded_count;
	uint64_t state_pressure_demoted_count;
	uint64_t state_rekeyed_count;
	uint64_t state_pinned_skip_count;
	uint64_t state_spill_queued_count;
	uint64_t checkpoint_persist_count;
	uint64_t state_dropped_unsaved_count;
	uint64_t evicted_entry_count;
	uint64_t released_sequence_count;
	SparkKvPageCacheDeviceCopy device_copy;
	uint32_t copy_unavailable_logged;
	uint32_t backing_full_logged;
	uint64_t backing_reclaim_count;
	uint64_t backing_full_count;
	uint64_t backing_full_queued_count;
	uint64_t park_stall_queued_count;
	uint64_t degraded_discard_count;
	struct SparkKvSharedIndex *shared_index;
	uint64_t *shared_generations;
	uint32_t *shared_chain_slots;
	uint64_t *shared_chain_generations;
	uint32_t shared_chain_capacity;
	uint64_t shared_allocated_count;
	uint64_t shared_published_count;
	uint64_t shared_import_count;
	uint64_t shared_imported_page_count;
	uint64_t shared_import_miss_count;
	SparkKvPageCacheUnread *unread;
	uint32_t unread_capacity;
	uint32_t reserved_unread;
	uint64_t unread_discard_count;
	uint64_t unread_return_count;
} SparkKvPageCache;

typedef struct SparkKvPageCacheMarkSpec {
	SparkKvPageCacheSaveOrder *order;
	uint32_t order_capacity;
	uint32_t reserved0;
	uint32_t *marked_out;
	uint32_t *deferred_out;
	uint32_t *ineligible_out;
} SparkKvPageCacheMarkSpec;

typedef struct SparkKvPageCacheSharedSpec {
	struct SparkKvSharedIndex *index;
	uint64_t *generations;
	uint32_t *chain_slots;
	uint64_t *chain_generations;
	uint32_t chain_capacity;
	uint32_t reserved0;
} SparkKvPageCacheSharedSpec;

typedef struct SparkKvPageCacheTableSpec {
	uint32_t resident_sequence_slot;
	uint32_t logical_page_capacity;
	uint64_t sequence_id;
	uint32_t *logical_page_indices;
	uint32_t *logical_page_count_out;
} SparkKvPageCacheTableSpec;

typedef struct SparkKvPageCachePinnedSpec {
	const SparkModelDriverCacheLane *lane;
	uint32_t *logical_pages;
	uint32_t *physical_pages;
	uint32_t page_capacity;
	uint32_t reserved0;
	uint32_t *page_count_out;
	uint32_t *mutation_flags_out;
} SparkKvPageCachePinnedSpec;

#define SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES \
	((uint32_t)sizeof(SparkKvPageCacheConfiguration))
#define SPARK_KV_PAGE_CACHE_BYTES \
	((uint32_t)sizeof(SparkKvPageCache))

SparkStatus SparkKvPageCacheInitialize(
    SparkKvPageCache *cache,
    const SparkKvPageCacheConfiguration *configuration);
SparkStatus SparkPcacheAttachState(
    SparkKvPageCache *cache,
    SparkKvPageStore *store,
    uint32_t anchor_token_count);
SparkStatus SparkPcacheAttachSnapshot(
    SparkKvPageCache *cache,
    SparkKvPageCacheSnapshot *snapshot);
SparkStatus SparkPcacheAttachCopy(
    SparkKvPageCache *cache,
    const SparkKvPageCacheDeviceCopy *copy);
SparkStatus SparkPcacheAttachUnread(
    SparkKvPageCache *cache,
    SparkKvPageCacheUnread *slots,
    uint32_t capacity);
SparkStatus SparkPcacheSavePrefix(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count);
SparkStatus SparkPcacheSaveTake(SparkKvPageCache *cache, SparkKvPageCacheSaveWork *work);
SparkStatus SparkPcacheSaveFinish(
    SparkKvPageCache *cache,
    SparkKvPageCacheSaveWork *work,
    SparkStatus copy_status);
SparkStatus SparkPcacheSaveCopy(SparkKvPageCache *cache, SparkKvPageCacheSaveWork *work);
SparkStatus SparkPcacheDrainSaves(SparkKvPageCache *cache);
uint32_t SparkPcacheSavePending(const SparkKvPageCache *cache);
void SparkPcacheCancelSaves(SparkKvPageCache *cache);
SparkStatus SparkPcacheMarkUnsaved(
    SparkKvPageCache *cache,
    const SparkKvPageCacheMarkSpec *spec);
SparkStatus SparkPcacheCountUnsaved(
    const SparkKvPageCache *cache,
    uint32_t *unsaved_out,
    uint32_t *ineligible_out);
SparkStatus SparkPcacheRestorePrefix(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count);
SparkStatus SparkPcacheRestoreBegin(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count);
uint32_t SparkPcacheHasEntry(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count);
uint32_t SparkPcachePrefixReady(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count);
void SparkPcacheProbePrefix(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count,
    SparkModelDriverCacheProbe *probe);
SparkStatus SparkPcacheReadChain(
    const SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job);
SparkStatus SparkPcacheRestoreStep(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job);
SparkStatus SparkPcacheRestoreRead(
    const SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job);
SparkStatus SparkPcacheRestoreApply(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job);
SparkStatus SparkPcacheRestoreEnd(
    SparkKvPageCache *cache,
    SparkKvPageCacheRestoreJob *job,
    SparkStatus status);
SparkStatus SparkPcacheExportResident(
    const SparkKvPageCache *cache,
    SparkKvPageCacheResidentRecord *records,
    uint32_t capacity,
    uint32_t *count_out);
SparkStatus SparkPcacheAdoptResident(
    SparkKvPageCache *cache,
    const SparkKvPageCacheResidentRecord *records,
    uint32_t count,
    uint32_t *adopted_out);
SparkStatus SparkPcacheEvictUnused(SparkKvPageCache *cache);
SparkStatus SparkPcacheDemoteState(
    SparkKvPageCache *cache,
    const uint32_t *protected_pages,
    uint32_t protected_count);
void SparkPcacheSpillStates(SparkKvPageCache *cache);
void SparkPcachePersistStates(SparkKvPageCache *cache);
void SparkPcachePersistCkpt(SparkKvPageCache *cache, uint32_t resident_sequence_slot);
SparkStatus SparkPcachePromoteState(SparkKvPageCache *cache, uint32_t logical_page_index);
uint32_t SparkPcacheSaveParked(SparkKvPageCache *cache, uint32_t logical_page_index);
SparkStatus SparkPcacheVacateResident(
    SparkKvPageCache *cache,
    uint32_t limit,
    uint32_t *kept_limit,
    uint32_t *vacated_pages);
SparkStatus SparkPcachePrepareLane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *logical_page_indices,
    uint32_t logical_page_capacity,
    uint32_t *logical_page_count_out);
SparkStatus SparkPcacheResolvePages(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *logical_page_indices,
    uint32_t logical_page_capacity,
    uint32_t *logical_page_count_out);
SparkStatus SparkPcacheMutableDemand(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_page_demand_out);
SparkStatus SparkPcacheBeginLane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_logical_page_index_out);
SparkStatus SparkPcacheBeginTx(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t *mutable_logical_page_index_out,
    uint32_t *mutation_flags_out);
SparkStatus SparkPcacheRollbackTx(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint32_t mutation_flags);
SparkStatus SparkPcacheAttachShared(
    SparkKvPageCache *cache,
    const SparkKvPageCacheSharedSpec *spec);
SparkStatus SparkPcacheImportShared(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheIdentity *identity,
    uint32_t token_count);
SparkStatus SparkPcacheCompleteLane(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane);
SparkStatus SparkPcacheCompleteVerify(
    SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane,
    uint64_t kept_context_token_count);
SparkStatus SparkPcacheReleaseLane(
    SparkKvPageCache *cache,
    uint32_t resident_sequence_slot,
    uint64_t sequence_id);
SparkStatus SparkPcacheReleaseSeqs(SparkKvPageCache *cache);
SparkStatus SparkPcacheReleaseAll(SparkKvPageCache *cache);
SparkStatus SparkPcacheBuildTable(
    SparkKvPageCache *cache,
    const SparkKvPageCacheTableSpec *spec);
SparkStatus SparkPcacheBeginPinned(
    SparkKvPageCache *cache,
    const SparkKvPageCachePinnedSpec *spec);

#define SparkKvPageCacheAttachStateStore SparkPcacheAttachState
#define SparkKvPageCacheAttachSnapshot SparkPcacheAttachSnapshot
#define SparkKvPageCacheAttachDeviceCopy SparkPcacheAttachCopy
#define SparkKvPageCacheAttachUnread SparkPcacheAttachUnread
#define SparkKvPageCacheSavePrefix SparkPcacheSavePrefix
#define SparkKvPageCacheSaveTake SparkPcacheSaveTake
#define SparkKvPageCacheSaveFinish SparkPcacheSaveFinish
#define SparkKvPageCacheSaveCopy SparkPcacheSaveCopy
#define SparkKvPageCacheSaveDrain SparkPcacheDrainSaves
#define SparkKvPageCacheSavePending SparkPcacheSavePending
#define SparkKvPageCacheSaveCancelAll SparkPcacheCancelSaves
#define SparkKvPageCacheMarkAllUnsaved(c_p, ord_p, cap_v, mk_p, df_p, in_p) \
    SparkPcacheMarkUnsaved((c_p), &(const SparkKvPageCacheMarkSpec){ \
        .order = (ord_p), .order_capacity = (cap_v), .reserved0 = 0u, \
        .marked_out = (mk_p), .deferred_out = (df_p), .ineligible_out = (in_p)})
#define SparkKvPageCacheCountUnsaved SparkPcacheCountUnsaved
#define SparkKvPageCacheRestorePrefix SparkPcacheRestorePrefix
#define SparkKvPageCacheRestoreBegin SparkPcacheRestoreBegin
#define SparkKvPageCacheHasEntry SparkPcacheHasEntry
#define SparkKvPageCachePrefixReady SparkPcachePrefixReady
#define SparkKvPageCacheProbePrefix SparkPcacheProbePrefix
#define SparkKvPageCacheRestoreReadChain SparkPcacheReadChain
#define SparkKvPageCacheRestoreAdvance SparkPcacheRestoreStep
#define SparkKvPageCacheRestoreRead SparkPcacheRestoreRead
#define SparkKvPageCacheRestoreApply SparkPcacheRestoreApply
#define SparkKvPageCacheRestoreFinish SparkPcacheRestoreEnd
#define SparkKvPageCacheExportResident SparkPcacheExportResident
#define SparkKvPageCacheAdoptResident SparkPcacheAdoptResident
#define SparkKvPageCacheEvictUnused SparkPcacheEvictUnused
#define SparkKvPageCacheDemoteState SparkPcacheDemoteState
#define SparkKvPageCacheSpillStates SparkPcacheSpillStates
#define SparkKvPageCachePersistAllStates SparkPcachePersistStates
#define SparkKvPageCachePersistCheckpoint SparkPcachePersistCkpt
#define SparkKvPageCachePromoteState SparkPcachePromoteState
#define SparkKvPageCacheSaveParked SparkPcacheSaveParked
#define SparkKvPageCacheVacateResident SparkPcacheVacateResident
#define SparkKvPageCachePrepareLane SparkPcachePrepareLane
#define SparkKvPageCacheResolveLanePages SparkPcacheResolvePages
#define SparkKvPageCacheGetLaneMutablePageDemand SparkPcacheMutableDemand
#define SparkKvPageCacheBeginLane SparkPcacheBeginLane
#define SparkKvPageCacheBeginLaneTransaction SparkPcacheBeginTx
#define SparkKvPageCacheRollbackLaneTransaction SparkPcacheRollbackTx
#define SparkKvPageCacheAttachShared(c_p, idx_p, gen_p, cs_p, cg_p, cap_v) \
    SparkPcacheAttachShared((c_p), &(const SparkKvPageCacheSharedSpec){ \
        .index = (idx_p), .generations = (gen_p), .chain_slots = (cs_p), \
        .chain_generations = (cg_p), .chain_capacity = (cap_v), .reserved0 = 0u})
#define SparkKvPageCacheImportShared SparkPcacheImportShared
#define SparkKvPageCacheCompleteLane SparkPcacheCompleteLane
#define SparkKvPageCacheCompleteVerifyLane SparkPcacheCompleteVerify
#define SparkKvPageCacheReleaseLane SparkPcacheReleaseLane
#define SparkKvPageCacheReleaseSequences SparkPcacheReleaseSeqs
#define SparkKvPageCacheReleaseAll SparkPcacheReleaseAll
#define SparkKvPageCacheBuildLaneTable(c_p, sl_v, sid_v, lp_p, cap_v, cnt_p) \
    SparkPcacheBuildTable((c_p), &(const SparkKvPageCacheTableSpec){ \
        .resident_sequence_slot = (sl_v), .logical_page_capacity = (cap_v), \
        .sequence_id = (sid_v), .logical_page_indices = (lp_p), \
        .logical_page_count_out = (cnt_p)})
#define SparkKvPageCacheBeginPinnedLaneTransaction(c_p, ln_p, lg_p, ph_p, cap_v, cnt_p, mf_p) \
    SparkPcacheBeginPinned((c_p), &(const SparkKvPageCachePinnedSpec){ \
        .lane = (ln_p), .logical_pages = (lg_p), .physical_pages = (ph_p), \
        .page_capacity = (cap_v), .reserved0 = 0u, \
        .page_count_out = (cnt_p), .mutation_flags_out = (mf_p)})

#define SPARK_KV_LANE_TRANSACTION_EMPTY 0u
#define SPARK_KV_LANE_TRANSACTION_PREPARED 1u
#define SPARK_KV_LANE_TRANSACTION_COMMITTED 2u
#define SPARK_KV_LANE_TRANSACTION_EXECUTING 3u

typedef struct SparkKvLaneTransaction {
	SparkModelDriverAdmissionRequest request;
	SparkModelDriverCacheLane lane;
	uint64_t validation_epoch;
	uint64_t executing_since_ns;
	uint64_t prepared_since_ns;
	uint32_t phase;
	uint32_t page_count;
	uint32_t mutation_flags;
	SparkModelDriverCacheIdentity block_identities[SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES - 1u];
} SparkKvLaneTransaction;

typedef struct SparkKvLaneTransactions {
	SparkKvPageCache *cache;
	SparkKvLaneTransaction *lanes;
	uint32_t *logical_pages;
	uint32_t *physical_pages;
	uint32_t page_capacity;
	uint32_t restore_async;
	uint64_t validation_epoch;
} SparkKvLaneTransactions;

static inline uint32_t SparkLaneRestorePending(const SparkKvLaneTransaction *owner)
{
	if (owner == 0 || (owner->mutation_flags & SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE) == 0u) {
		return 0u;
	}
	return ((owner->lane.flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX) != 0u &&
	        owner->lane.sequence_position != 0u) ? 1u : 0u;
}

#define SparkKvLaneTransactionPrefixRestorePending SparkLaneRestorePending

SparkStatus SparkKvLaneTransactionsAdmit(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request);
SparkStatus SparkKvLaneTransactionsClaim(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverFrame *frame);
SparkStatus SparkKvLaneTransactionsReset(SparkKvLaneTransactions *transactions);
SparkStatus SparkKvLaneTransactionsFinish(
    SparkKvLaneTransactions *transactions,
    const uint32_t *resident_slots,
    uint32_t lane_count,
    SparkStatus execution_status,
    uint32_t extra_tokens);
SparkStatus SparkLaneFinishVerify(
    SparkKvLaneTransactions *transactions,
    const uint32_t *resident_slots,
    uint32_t lane_count,
    SparkStatus execution_status,
    const uint64_t *kept_contexts);

#define SparkKvLaneTransactionsFinishVerify SparkLaneFinishVerify

#ifdef __cplusplus
}
#endif
