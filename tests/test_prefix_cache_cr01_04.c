#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_prefix_cache.h"

#define TEST_BLOCK_TOKENS 4u
#define TEST_BLOCK_BYTES 32u
#define TEST_LOGICAL_BLOCKS 16u
#define TEST_RESIDENT_SLOTS 2u

typedef struct TestKvFixture {
	SparkKvCacheArena arena;
	SparkKvCacheBlock blocks[TEST_LOGICAL_BLOCKS];
	uint32_t resident_owners[TEST_RESIDENT_SLOTS];
	uint8_t device[TEST_RESIDENT_SLOTS * TEST_BLOCK_BYTES];
	uint32_t evict_count;
	SparkStatus evict_status;
} TestKvFixture;

static SparkStatus test_kv_evict(void *ctx, uint32_t logical_block_index, uint32_t resident_slot_index,
	uint64_t generation, uintptr_t key_addr, uint64_t key_bytes, uintptr_t val_addr, uint64_t val_bytes)
{
	TestKvFixture *fx = (TestKvFixture *)ctx;
	(void)logical_block_index;
	(void)resident_slot_index;
	(void)generation;
	(void)key_addr;
	(void)key_bytes;
	(void)val_addr;
	(void)val_bytes;
	fx->evict_count += 1u;
	return fx->evict_status;
}

static void test_kv_init(TestKvFixture *fx)
{
	SparkKvCacheConfiguration cfg;
	memset(fx, 0, sizeof(*fx));
	fx->evict_status = SPARK_STATUS_OK;
	memset(&cfg, 0, sizeof(cfg));
	cfg.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	cfg.logical_block_count = TEST_LOGICAL_BLOCKS;
	cfg.block_token_count = TEST_BLOCK_TOKENS;
	cfg.resident_block_capacity = TEST_RESIDENT_SLOTS;
	cfg.layer_count = 1u;
	cfg.kv_head_count = 1u;
	cfg.head_dim = 8u;
	cfg.bytes_per_scalar = 1u;
	cfg.key_block_stride_bytes = TEST_BLOCK_BYTES;
	cfg.key_device_base = fx->device;
	cfg.blocks = fx->blocks;
	cfg.resident_slot_logical_block_indices = fx->resident_owners;
	cfg.evict_function = test_kv_evict;
	cfg.evict_context = fx;
	assert(SparkKvCacheArenaInitialize(&fx->arena, &cfg) == SPARK_STATUS_OK);
}

static uint32_t count_valid_entries(const SparkPrefixCacheEntry *entries, uint32_t count)
{
	uint32_t n = 0u;
	for (uint32_t i = 0u; i < count; ++i)
		n += (entries[i].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u ? 1u : 0u;
	return n;
}

static void test_cr01_hashed_orphan_and_corrupt_binding(void)
{
	for (uint32_t hashed = 0u; hashed < 2u; ++hashed) {
		TestKvFixture fx;
		SparkPrefixCache cache;
		SparkPrefixCacheConfiguration cfg = {0};
		SparkPrefixCacheEntry entries[4];
		SparkPrefixCacheSequenceBinding bindings[1];
		SparkPrefixCacheLookup lookup;
		uint32_t entry_heads[8], lookup_heads[8], seq_heads[8];
		uint32_t tokens[16];
		for (uint32_t i = 0u; i < 16u; ++i)
			tokens[i] = 7700u + i;
		test_kv_init(&fx);
		cfg.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
		cfg.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
		cfg.block_token_count = TEST_BLOCK_TOKENS;
		cfg.entry_count = 4u;
		cfg.logical_block_count = TEST_LOGICAL_BLOCKS;
		cfg.sequence_binding_count = 1u;
		cfg.entries = entries;
		cfg.sequence_bindings = bindings;
		cfg.kv_cache_arena = &fx.arena;
		if (hashed != 0u) {
			cfg.entry_hash_bucket_count = 8u;
			cfg.binding_hash_bucket_count = 8u;
			cfg.entry_hash_bucket_heads = entry_heads;
			cfg.binding_lookup_hash_bucket_heads = lookup_heads;
			cfg.binding_sequence_hash_bucket_heads = seq_heads;
		}
		assert(SparkPrefixCacheInitialize(&cache, &cfg) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPrompt(&cache, 1u, tokens, 2u * TEST_BLOCK_TOKENS, &lookup) ==
			SPARK_STATUS_CAPACITY_EXCEEDED);
		assert(count_valid_entries(entries, 4u) == 0u);
		assert(cache.cancelled_reserved_block_count == 2u);
		assert(cache.partial_entry_count == 0u);
		uint32_t check_blocks[TEST_LOGICAL_BLOCKS];
		for (uint32_t i = 0u; i < TEST_LOGICAL_BLOCKS; ++i)
			assert(SparkKvCacheArenaAcquireBlock(&fx.arena, &check_blocks[i]) == SPARK_STATUS_OK);
		for (uint32_t i = 0u; i < TEST_LOGICAL_BLOCKS; ++i)
			assert(SparkKvCacheArenaFreeBlock(&fx.arena, check_blocks[i]) == SPARK_STATUS_OK);

		assert(SparkPrefixCacheCommitPrompt(&cache, 1u, tokens, TEST_BLOCK_TOKENS, &lookup) == SPARK_STATUS_OK);
		bindings[0].entry_index = 99u;
		assert(SparkPrefixCacheCommitPromptAfter(&cache, 1u, tokens, TEST_BLOCK_TOKENS,
			2u * TEST_BLOCK_TOKENS, &lookup) == SPARK_STATUS_SCHEMA_ERROR);
		assert(count_valid_entries(entries, 4u) == 1u);
	}
}

static void test_cr04_two_phase_commit_and_backed_import(void)
{
	for (uint32_t hashed = 0u; hashed < 2u; ++hashed) {
		TestKvFixture fx;
		SparkPrefixCache cache;
		SparkPrefixCacheConfiguration cfg = {0};
		SparkPrefixCacheEntry entries[8];
		SparkPrefixCacheSequenceBinding bindings[8];
		SparkPrefixCacheLookup lookup;
		uint32_t entry_heads[8], lookup_heads[8], seq_heads[8];
		uint32_t tokens[16];
		for (uint32_t i = 0u; i < 16u; ++i)
			tokens[i] = 8800u + i;
		test_kv_init(&fx);
		fx.evict_status = SPARK_STATUS_IO_ERROR;
		cfg.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
		cfg.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
		cfg.block_token_count = TEST_BLOCK_TOKENS;
		cfg.entry_count = 8u;
		cfg.logical_block_count = TEST_LOGICAL_BLOCKS;
		cfg.sequence_binding_count = 8u;
		cfg.entries = entries;
		cfg.sequence_bindings = bindings;
		cfg.kv_cache_arena = &fx.arena;
		if (hashed != 0u) {
			cfg.entry_hash_bucket_count = 8u;
			cfg.binding_hash_bucket_count = 8u;
			cfg.entry_hash_bucket_heads = entry_heads;
			cfg.binding_lookup_hash_bucket_heads = lookup_heads;
			cfg.binding_sequence_hash_bucket_heads = seq_heads;
		}
		assert(SparkPrefixCacheInitialize(&cache, &cfg) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPrompt(&cache, 1u, tokens, 3u * TEST_BLOCK_TOKENS, &lookup) ==
			SPARK_STATUS_IO_ERROR);
		assert(count_valid_entries(entries, 8u) == 0u);
		assert(fx.arena.resident_block_count == 0u);
		assert(SparkPrefixCacheProbePrompt(&cache, 2u, tokens, 3u * TEST_BLOCK_TOKENS, &lookup) ==
			SPARK_STATUS_OK && lookup.matched_token_count == 0u);

		fx.evict_status = SPARK_STATUS_OK;
		assert(SparkPrefixCacheCommitPrompt(&cache, 1u, tokens, TEST_BLOCK_TOKENS + 2u, &lookup) ==
			SPARK_STATUS_OK);
		assert(cache.partial_entry_count == 1u);
		assert(SparkPrefixCacheProbePrompt(&cache, 2u, tokens, TEST_BLOCK_TOKENS + 3u, &lookup) ==
			SPARK_STATUS_OK && lookup.matched_token_count == TEST_BLOCK_TOKENS + 2u);
		assert(SparkPrefixCacheTombstonePrompt(&cache, tokens, TEST_BLOCK_TOKENS + 2u) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheReleaseSequence(&cache, 1u) == SPARK_STATUS_OK);
		assert(cache.partial_entry_count == 0u);
	}

	TestKvFixture src_fx, unb_fx, bak_fx;
	SparkPrefixCache src_c, unb_c, bak_c;
	SparkPrefixCacheConfiguration cfg = {0};
	SparkPrefixCacheEntry src_e[8], unb_e[8], bak_e[8];
	SparkPrefixCacheSequenceBinding src_b[16], unb_b[16], bak_b[16];
	SparkPrefixCacheCommittedRecord recs[8];
	SparkPrefixCacheLookup lookup;
	uint32_t tokens[16], count = 0u, added = 0u, skipped = 0u;
	for (uint32_t i = 0u; i < 16u; ++i)
		tokens[i] = 9900u + i;
	test_kv_init(&src_fx);
	cfg.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	cfg.block_token_count = TEST_BLOCK_TOKENS;
	cfg.entry_count = 8u;
	cfg.logical_block_count = TEST_LOGICAL_BLOCKS;
	cfg.sequence_binding_count = 16u;
	cfg.entries = src_e;
	cfg.sequence_bindings = src_b;
	cfg.kv_cache_arena = &src_fx.arena;
	assert(SparkPrefixCacheInitialize(&src_c, &cfg) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&src_c, 1u, tokens, 3u * TEST_BLOCK_TOKENS, &lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheMarkResume(&src_c, tokens, 2u * TEST_BLOCK_TOKENS) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheExportCommitted(&src_c, recs, 8u, &count) == SPARK_STATUS_OK && count == 3u);
	assert(recs[0].first_token_index == 0u && recs[1].first_token_index == 4u && recs[2].first_token_index == 8u);

	test_kv_init(&unb_fx);
	unb_fx.arena.evict_function = 0;
	cfg.entries = unb_e;
	cfg.sequence_bindings = unb_b;
	cfg.kv_cache_arena = &unb_fx.arena;
	assert(SparkPrefixCacheInitialize(&unb_c, &cfg) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheImportCommitted(&unb_c, recs, count, &added, &skipped) ==
		SPARK_STATUS_OK && added == 0u && skipped == count);

	test_kv_init(&bak_fx);
	cfg.entries = bak_e;
	cfg.sequence_bindings = bak_b;
	cfg.kv_cache_arena = &bak_fx.arena;
	assert(SparkPrefixCacheInitialize(&bak_c, &cfg) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheImportCommitted(&bak_c, recs, count, &added, &skipped) ==
		SPARK_STATUS_OK && added == count && skipped == 0u);
	assert((bak_fx.blocks[bak_e[0].logical_block_index].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert(SparkPrefixCacheResumeTokenCount(&bak_c, tokens, 3u * TEST_BLOCK_TOKENS) == 2u * TEST_BLOCK_TOKENS);
	bak_fx.blocks[bak_e[0].logical_block_index].flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
	assert(SparkPrefixCacheProbePrompt(&bak_c, 2u, tokens, 4u * TEST_BLOCK_TOKENS, &lookup) ==
		SPARK_STATUS_OK && lookup.matched_token_count == 0u);
}

static void test_import_scale_zero_alloc(void)
{
	enum { total = 120000 };
	const uint32_t buckets = 2u * total;
	SparkPrefixCache cache;
	SparkPrefixCacheConfiguration cfg = {0};
	SparkPrefixCacheEntry *entries = (SparkPrefixCacheEntry *)calloc(total, sizeof(*entries));
	SparkPrefixCacheSequenceBinding *bindings = (SparkPrefixCacheSequenceBinding *)calloc(16u, sizeof(*bindings));
	SparkPrefixCacheCommittedRecord *recs = (SparkPrefixCacheCommittedRecord *)calloc(total, sizeof(*recs));
	uint32_t *eheads = (uint32_t *)malloc(buckets * sizeof(uint32_t));
	uint32_t *lheads = (uint32_t *)malloc(buckets * sizeof(uint32_t));
	uint32_t *sheads = (uint32_t *)malloc(buckets * sizeof(uint32_t));
	assert(entries && bindings && recs && eheads && lheads && sheads);
	cfg.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	cfg.block_token_count = TEST_BLOCK_TOKENS;
	cfg.entry_count = total;
	cfg.logical_block_count = total;
	cfg.sequence_binding_count = 16u;
	cfg.entries = entries;
	cfg.sequence_bindings = bindings;
	cfg.entry_hash_bucket_count = buckets;
	cfg.binding_hash_bucket_count = buckets;
	cfg.entry_hash_bucket_heads = eheads;
	cfg.binding_lookup_hash_bucket_heads = lheads;
	cfg.binding_sequence_hash_bucket_heads = sheads;
	assert(SparkPrefixCacheInitialize(&cache, &cfg) == SPARK_STATUS_OK);
	uint32_t now = (uint32_t)time(0);
	for (uint32_t i = 0u; i < total; ++i) {
		recs[i].first_token_index = i * TEST_BLOCK_TOKENS;
		recs[i].token_count = TEST_BLOCK_TOKENS;
		recs[i].parent_hash = i == 0u ? 0u : UINT64_C(0x1000000000000000) + i;
		recs[i].block_hash = UINT64_C(0x1000000000000001) + i;
		recs[i].content_hash = i;
		recs[i].used_seconds = now;
	}
	uint32_t added = 0u, skipped = 0u;
	assert(SparkPrefixCacheImportCommitted(&cache, recs, total, &added, &skipped) == SPARK_STATUS_OK);
	assert(added == total && skipped == 0u);
	for (uint32_t i = 0u; i < total; ++i)
		assert(entries[i].parent_bucket_head == 0u && entries[i].parent_chain_next == 0u);
	free(entries);
	free(bindings);
	free(recs);
	free(eheads);
	free(lheads);
	free(sheads);
}

int main(void)
{
	test_cr01_hashed_orphan_and_corrupt_binding();
	test_cr04_two_phase_commit_and_backed_import();
	test_import_scale_zero_alloc();
	printf("PASS test_prefix_cache_cr01_04 (CR0104-B1..B5 verified)\n");
	return 0;
}
