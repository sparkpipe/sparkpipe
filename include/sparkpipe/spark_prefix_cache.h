#ifndef SPARKPIPE_SPARK_PREFIX_CACHE_H
#define SPARKPIPE_SPARK_PREFIX_CACHE_H

#include <stdint.h>

#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_PREFIX_CACHE_ABI_VERSION 7u
#define SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCacheConfiguration))
#define SPARK_PREFIX_CACHE_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCache))
#define SPARK_PREFIX_CACHE_ENTRY_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCacheEntry))
#define SPARK_PREFIX_CACHE_BINDING_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCacheSequenceBinding))
#define SPARK_PREFIX_CACHE_LOOKUP_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCacheLookup))
#define SPARK_PREFIX_CACHE_RESERVATION_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCacheReservation))
#define SPARK_PREFIX_CACHE_PROMPT_HASH_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCachePromptHash))
#define SPARK_PREFIX_CACHE_HASH_DESCRIPTOR_BYTES \
    ((uint32_t)sizeof(SparkPrefixCachePromptHash))

#define SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID 0x00000001u
#define SPARK_PREFIX_CACHE_ENTRY_FLAG_REUSABLE 0x00000002u
#define SPARK_PREFIX_CACHE_ENTRY_FLAG_PENDING 0x00000004u
#define SPARK_PREFIX_CACHE_ENTRY_FLAG_LIVE_ONLY 0x00000008u
#define SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE 0x00000010u
#define SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME 0x00000020u
#define SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME_CHILD 0x00000040u
#define SPARK_PREFIX_CACHE_RESUME_RECENT_MAXIMUM 16u

#define SPARK_PREFIX_CACHE_BINDING_FLAG_VALID 0x00000001u
#define SPARK_PREFIX_CACHE_BINDING_FLAG_PENDING 0x00000002u

#define SPARK_PREFIX_CACHE_EMPTY_PARENT_HASH 1469598103934665603ull
#define SPARK_PREFIX_CACHE_NO_LOGICAL_BLOCK 0xffffffffu
#define SPARK_PREFIX_CACHE_NO_ENTRY 0xffffffffu

#define SPARK_PREFIX_CACHE_MAX_BLOCK_TOKENS 256u

typedef struct SparkPrefixCacheEntry {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t flags;
    uint32_t token_count;
    uint32_t first_token_index;
    uint32_t logical_block_index;
    uint32_t reference_count;
    uint32_t reserved;
    uint32_t lookahead_priority;
    uint32_t lookahead_request_count;
    uint64_t parent_hash;
    uint64_t block_hash;
    uint64_t content_hash;
    uint64_t last_used_tick;
    uint64_t reservation_epoch;
    uint64_t committed_epoch;
    uint64_t lookahead_protection_epoch;
    uint32_t hash_next;
    uint32_t used_seconds;
    uint8_t content_digest[32];
    uint32_t parent_bucket_head;
    uint32_t parent_chain_next;
} SparkPrefixCacheEntry;

typedef struct SparkPrefixCacheSequenceBinding {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t flags;
    uint32_t entry_index;
    uint32_t first_token_index;
    uint32_t token_count;
    uint32_t logical_block_index;
    uint32_t reserved;
    uint64_t sequence_id;
    uint64_t parent_hash;
    uint64_t block_hash;
    uint64_t acquire_epoch;
    uint32_t lookup_hash_next;
    uint32_t sequence_hash_next;
} SparkPrefixCacheSequenceBinding;

typedef struct SparkPrefixCachePromptHash {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t token_count;
    uint32_t hashed_token_count;
    uint32_t block_count;
    uint32_t last_block_token_count;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t parent_hash;
    uint64_t prompt_hash;
} SparkPrefixCachePromptHash;

typedef struct SparkPrefixCacheConfiguration {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t block_token_count;
    uint32_t entry_count;
    uint32_t logical_block_count;
    uint32_t sequence_binding_count;
    SparkPrefixCacheEntry *entries;
    SparkPrefixCacheSequenceBinding *sequence_bindings;
    SparkKvCacheArena *kv_cache_arena;
    uint32_t entry_hash_bucket_count;
    uint32_t binding_hash_bucket_count;
    uint32_t *entry_hash_bucket_heads;
    uint32_t *binding_lookup_hash_bucket_heads;
    uint32_t *binding_sequence_hash_bucket_heads;
} SparkPrefixCacheConfiguration;

typedef struct SparkPrefixCacheLookup {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t requested_token_count;
    uint32_t matched_token_count;
    uint32_t matched_block_count;
    uint32_t next_token_index;
    uint32_t logical_block_index;
    uint32_t reserved;
    uint64_t sequence_id;
    uint64_t last_block_hash;
} SparkPrefixCacheLookup;

typedef struct SparkPrefixCacheReservation {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t requested_token_count;
    uint32_t reserved_token_count;
    uint32_t reusable_token_count;
    uint32_t logical_block_count;
    uint32_t cached_logical_block_count;
    uint32_t pending_logical_block_count;
    uint32_t logical_block_capacity;
    uint32_t reserved0;
    uint64_t sequence_id;
    uint64_t reservation_epoch;
    uint64_t last_block_hash;
    uint32_t *logical_block_indices;
} SparkPrefixCacheReservation;

typedef struct SparkPrefixCache {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    uint32_t block_token_count;
    uint32_t entry_count;
    uint32_t logical_block_count;
    uint32_t sequence_binding_count;
    SparkPrefixCacheEntry *entries;
    SparkPrefixCacheSequenceBinding *sequence_bindings;
    SparkKvCacheArena *kv_cache_arena;
    uint32_t entry_hash_bucket_count;
    uint32_t binding_hash_bucket_count;
    uint32_t *entry_hash_bucket_heads;
    uint32_t *binding_lookup_hash_bucket_heads;
    uint32_t *binding_sequence_hash_bucket_heads;
    uint32_t free_entry_head;
    uint32_t free_binding_head;
    uint64_t tick;
    uint64_t operation_epoch;
    uint64_t lookup_count;
    uint64_t hit_count;
    uint64_t miss_count;
    uint64_t inserted_block_count;
    uint64_t evicted_block_count;
    uint64_t acquired_block_count;
    uint64_t released_block_count;
    uint64_t reserved_block_count;
    uint64_t committed_reserved_block_count;
    uint64_t cancelled_reserved_block_count;
    uint64_t live_only_block_count;
    uint64_t lookahead_protection_epoch;
    uint64_t lookahead_protected_block_count;
    uint64_t lookahead_protected_eviction_skip_count;
    uint64_t reuse_scored_resident_eviction_count;
    uint64_t reuse_scored_lookahead_eviction_count;
    uint64_t reuse_scored_untracked_eviction_count;
    uint64_t reuse_scored_capacity_stall_count;
    uint64_t partial_entry_count;
} SparkPrefixCache;

typedef struct SparkPrefixTableProbe {
    const uint32_t *token_ids;
    uint32_t *logical_block_indices;
    uint32_t *matched_token_count_out;
    uint32_t *logical_block_count_out;
    uint32_t token_count;
    uint32_t logical_block_capacity;
} SparkPrefixTableProbe;

typedef struct SparkPrefixPrefetchProbe {
    const uint32_t *token_ids;
    SparkKvCachePrefetchSourceBlock *source_blocks;
    uint32_t *matched_token_count_out;
    uint32_t *source_block_count_out;
    uint32_t token_count;
    uint32_t source_block_capacity;
} SparkPrefixPrefetchProbe;

typedef struct SparkPrefixLookaheadReq {
    const uint32_t *token_ids;
    uint32_t *protected_token_count_out;
    uint32_t *protected_block_count_out;
    uint32_t token_count;
    uint32_t demand_weight;
} SparkPrefixLookaheadReq;

typedef struct SparkPrefixCommitReq {
    uint64_t sequence_id;
    const uint32_t *token_ids;
    SparkPrefixCacheLookup *lookup;
    uint32_t committed_token_count;
    uint32_t token_count;
} SparkPrefixCommitReq;

typedef struct SparkPrefixTableBuild {
    uint64_t sequence_id;
    uint32_t *logical_block_indices;
    uint32_t *logical_block_count_out;
    uint32_t token_count;
    uint32_t logical_block_capacity;
} SparkPrefixTableBuild;

typedef struct SparkPrefixSupersedeReq {
    const uint32_t *token_ids;
    uint32_t *superseded_out;
    uint32_t token_count;
    uint32_t recent_count;
    uint32_t anchor_token_count;
    uint32_t reserved_pad;
} SparkPrefixSupersedeReq;

typedef struct SparkPrefixCacheCommittedRecord {
    uint32_t first_token_index;
    uint32_t token_count;
    uint64_t parent_hash;
    uint64_t block_hash;
    uint64_t content_hash;
    uint8_t content_digest[SPARK_SHA256_DIGEST_BYTES];
    uint32_t flags;
    uint32_t used_seconds;
} SparkPrefixCacheCommittedRecord;

SparkStatus SparkPrefixCacheInitialize(
    SparkPrefixCache *cache, const SparkPrefixCacheConfiguration *configuration);

uint64_t SparkPrefixCacheHashBlock(
    const uint32_t *token_ids, uint32_t token_count, uint64_t parent_hash);

SparkStatus SparkPrefixCacheProbePrompt(SparkPrefixCache *cache, uint64_t sequence_id,
    const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheLookup *lookup);

SparkStatus SparkPrefixCacheLookupPrompt(SparkPrefixCache *cache, uint64_t sequence_id,
    const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheLookup *lookup);

SparkStatus SparkPrefixProbeTable(
    SparkPrefixCache *cache, const SparkPrefixTableProbe *request);

#define SparkPrefixCacheProbeLogicalBlockTable(c, t, n, idx, cap, m_out, b_out) \
    SparkPrefixProbeTable((c), &(const SparkPrefixTableProbe){ \
        .token_ids = (t), .logical_block_indices = (idx), \
        .matched_token_count_out = (m_out), .logical_block_count_out = (b_out), \
        .token_count = (n), .logical_block_capacity = (cap) })

SparkStatus SparkPrefixProbeSources(
    SparkPrefixCache *cache, const SparkPrefixPrefetchProbe *request);

#define SparkPrefixCacheProbeReusablePrefixPrefetchSources(c, t, n, s, cap, m_out, s_out) \
    SparkPrefixProbeSources((c), &(const SparkPrefixPrefetchProbe){ \
        .token_ids = (t), .source_blocks = (s), \
        .matched_token_count_out = (m_out), .source_block_count_out = (s_out), \
        .token_count = (n), .source_block_capacity = (cap) })

SparkStatus SparkPrefixResetLookahead(SparkPrefixCache *cache);

#define SparkPrefixCacheResetLookaheadProtection SparkPrefixResetLookahead

SparkStatus SparkPrefixProtectPrompt(
    SparkPrefixCache *cache, const SparkPrefixLookaheadReq *request);

#define SparkPrefixCacheProtectPromptLookahead(c, t, n, w, pt_out, pb_out) \
    SparkPrefixProtectPrompt((c), &(const SparkPrefixLookaheadReq){ \
        .token_ids = (t), .protected_token_count_out = (pt_out), \
        .protected_block_count_out = (pb_out), \
        .token_count = (n), .demand_weight = (w) })

SparkStatus SparkPrefixCacheCommitReservation(
    SparkPrefixCache *cache, uint64_t sequence_id, uint64_t reservation_epoch);

SparkStatus SparkPrefixCacheCancelReservation(
    SparkPrefixCache *cache, uint64_t sequence_id, uint64_t reservation_epoch);

SparkStatus SparkPrefixCacheCommitPrompt(SparkPrefixCache *cache, uint64_t sequence_id,
    const uint32_t *token_ids, uint32_t token_count, SparkPrefixCacheLookup *lookup);

SparkStatus SparkPrefixCommitAfter(
    SparkPrefixCache *cache, const SparkPrefixCommitReq *request);

#define SparkPrefixCacheCommitPromptAfter(c, seq, t, comm, n, lkp) \
    SparkPrefixCommitAfter((c), &(const SparkPrefixCommitReq){ \
        .sequence_id = (seq), .token_ids = (t), .lookup = (lkp), \
        .committed_token_count = (comm), .token_count = (n) })

SparkStatus SparkPrefixBuildTable(
    SparkPrefixCache *cache, const SparkPrefixTableBuild *request);

#define SparkPrefixCacheBuildLogicalBlockTable(c, seq, n, idx, cap, b_out) \
    SparkPrefixBuildTable((c), &(const SparkPrefixTableBuild){ \
        .sequence_id = (seq), .logical_block_indices = (idx), \
        .logical_block_count_out = (b_out), .token_count = (n), \
        .logical_block_capacity = (cap) })

SparkStatus SparkPrefixCacheReleaseSequence(SparkPrefixCache *cache, uint64_t sequence_id);

SparkStatus SparkPrefixCacheTombstonePrompt(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count);

SparkStatus SparkPrefixCacheReset(SparkPrefixCache *cache);

SparkStatus SparkPrefixCacheMarkResume(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count);

SparkStatus SparkPrefixCacheClearResume(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t token_count);

SparkStatus SparkPrefixSupersede(
    SparkPrefixCache *cache, const SparkPrefixSupersedeReq *request);

#define SparkPrefixCacheSupersedeResume(c, t, n, rec, anc, sup_out) \
    SparkPrefixSupersede((c), &(const SparkPrefixSupersedeReq){ \
        .token_ids = (t), .superseded_out = (sup_out), .token_count = (n), \
        .recent_count = (rec), .anchor_token_count = (anc), .reserved_pad = 0u })

uint32_t SparkPrefixResumeTokens(
    SparkPrefixCache *cache, const uint32_t *token_ids, uint32_t matched_token_count);

#define SparkPrefixCacheResumeTokenCount SparkPrefixResumeTokens

SparkStatus SparkPrefixCacheExportCommitted(const SparkPrefixCache *cache,
    SparkPrefixCacheCommittedRecord *records, uint32_t record_capacity,
    uint32_t *record_count_out);

SparkStatus SparkPrefixCacheImportCommitted(SparkPrefixCache *cache,
    const SparkPrefixCacheCommittedRecord *records, uint32_t record_count,
    uint32_t *imported_out, uint32_t *skipped_out);

#ifdef __cplusplus
}
#endif

#endif
