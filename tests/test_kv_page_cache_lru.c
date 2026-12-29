#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sparkpipe/spark_kv_page_cache.h"
#include "sparkpipe/spark_kv_page_store.h"
#include "sparkpipe/spark_model_driver.h"

#define LRU_SEQUENCES 6u
#define LRU_BLOCKS 24u
#define LRU_BLOCK_TOKENS 4u
#define LRU_ROUNDS 300u
#define LRU_STEPS 600u
#define LRU_ALPHABET 3u
#define CR17_LARGE_PAGES 320u
#define CR17_PAGE_BYTES 32u

#define CHECK(cond) \
	do { \
		if (!(cond)) { \
			fprintf( \
			    stderr, \
			    "FAIL seed=%" PRIu64 " step=%" PRIu32 " line=%" PRIu32 " %s\n", \
			    lru_seed, lru_step, (uint32_t)__LINE__, #cond); \
			exit(1); \
		} \
	} while (0)

typedef struct LruHarness {
	SparkKvCacheArena arena;
	SparkKvCacheBlock blocks[LRU_BLOCKS];
	SparkKvPageCacheEntry entries[LRU_BLOCKS];
	SparkKvPageCacheSequence sequences[LRU_SEQUENCES];
	uint32_t bucket_heads[LRU_BLOCKS];
	uint32_t resident_slots[LRU_BLOCKS];
	uint32_t entry_map[LRU_BLOCKS];
	uint8_t device[LRU_BLOCKS * 4u];
	SparkKvPageCache cache;
	SparkModelDriverCacheIdentity identity[LRU_SEQUENCES];
	uint64_t next_sequence_id;
} LruHarness;

typedef struct Cr17StateHarness {
	SparkKvCacheArena arena;
	SparkKvCacheBlock blocks[CR17_LARGE_PAGES];
	uint32_t resident_slots[CR17_LARGE_PAGES];
	uint8_t device[CR17_LARGE_PAGES * CR17_PAGE_BYTES];
	SparkKvPageCache cache;
	SparkKvPageCacheEntry entries[CR17_LARGE_PAGES];
	SparkKvPageCacheSequence sequences[2];
	uint32_t bucket_heads[CR17_LARGE_PAGES];
	uint32_t entry_map[CR17_LARGE_PAGES];
	SparkKvPageStore stores[2];
	uint8_t staging[2][CR17_PAGE_BYTES];
	char paths[2][64];
	SparkKvPageCacheSnapshot snapshot;
	SparkKvSnapshotStore snap_store;
	SparkKvPageCacheSnapshotLink links[4];
	uint32_t pending[CR17_LARGE_PAGES];
	uint8_t snap_page[CR17_PAGE_BYTES];
	uint8_t snap_state[CR17_PAGE_BYTES];
} Cr17StateHarness;

static uint64_t lru_seed;
static uint64_t lru_state;
static uint32_t lru_step;
static uint32_t lru_evictions;
static uint32_t lru_refusals;
static uint32_t lru_prefix_binds;
static uint32_t lru_release_all;
static uint32_t lru_aged;

static uint32_t LruRand(uint32_t bound)
{
	lru_state = lru_state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
	return (uint32_t)(lru_state >> 33u) % bound;
}

static void LruInit(LruHarness *h)
{
	SparkKvCacheConfiguration arena = {0};
	SparkKvPageCacheConfiguration config = {0};
	memset(h, 0, sizeof(*h));
	arena.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	arena.logical_block_count = LRU_BLOCKS;
	arena.resident_block_capacity = LRU_BLOCKS;
	arena.block_token_count = LRU_BLOCK_TOKENS;
	arena.layer_count = 1u;
	arena.kv_head_count = 1u;
	arena.head_dim = 1u;
	arena.bytes_per_scalar = 1u;
	arena.key_block_stride_bytes = 4u;
	arena.key_device_base = h->device;
	arena.blocks = h->blocks;
	arena.resident_slot_logical_block_indices = h->resident_slots;
	CHECK(SparkKvCacheArenaInitialize(&h->arena, &arena) == SPARK_STATUS_OK);
	config.abi_version = SPARK_KV_PAGE_CACHE_ABI_VERSION;
	config.descriptor_bytes = SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES;
	config.sequence_capacity = LRU_SEQUENCES;
	config.entry_capacity = LRU_BLOCKS;
	config.hash_bucket_count = LRU_BLOCKS;
	config.kv_cache_arena = &h->arena;
	config.entries = h->entries;
	config.sequences = h->sequences;
	config.hash_bucket_heads = h->bucket_heads;
	config.entry_indices_by_logical_page = h->entry_map;
	CHECK(SparkKvPageCacheInitialize(&h->cache, &config) == SPARK_STATUS_OK);
	h->next_sequence_id = 1000u;
}

static uint32_t LruUnreferenced(const SparkKvPageCacheEntry *entry)
{
	return ((entry->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u &&
	        entry->reference_count == 0u) ? 1u : 0u;
}

static uint32_t LruDiscardable(const LruHarness *h, uint32_t page)
{
	const SparkKvCacheBlock *block = &h->blocks[page];
	if ((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u ||
	    block->reference_count != 1u) {
		return 0u;
	}
	return (block->residency_reference_count == 0u &&
	        (block->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENCY_RESERVED) == 0u) ? 1u : 0u;
}

static void LruCheckList(const LruHarness *h)
{
	uint32_t index;
	uint32_t count = 0u;
	uint32_t members = 0u;
	uint32_t previous = SPARK_KV_PAGE_CACHE_NO_INDEX;
	uint64_t epoch = 0u;
	for (index = h->cache.lru_head;
	     index != SPARK_KV_PAGE_CACHE_NO_INDEX;
	     index = h->entries[index].lru_next) {
		CHECK(index < LRU_BLOCKS && count < LRU_BLOCKS);
		CHECK(h->entries[index].lru_prev == previous && LruUnreferenced(&h->entries[index]) != 0u);
		CHECK(count == 0u || h->entries[index].last_used_epoch > epoch);
		epoch = h->entries[index].last_used_epoch;
		previous = index;
		count++;
	}
	CHECK(h->cache.lru_tail == previous);
	for (index = 0u; index < LRU_BLOCKS; index++) {
		members += LruUnreferenced(&h->entries[index]);
		if (LruUnreferenced(&h->entries[index]) == 0u) {
			CHECK(h->entries[index].lru_prev == SPARK_KV_PAGE_CACHE_NO_INDEX);
			CHECK(h->entries[index].lru_next == SPARK_KV_PAGE_CACHE_NO_INDEX);
		}
	}
	CHECK(members == count);
}

static uint32_t LruReferenceVictim(const LruHarness *h)
{
	uint32_t index;
	uint32_t victim = SPARK_KV_PAGE_CACHE_NO_INDEX;
	for (index = 0u; index < LRU_BLOCKS; index++) {
		if (LruUnreferenced(&h->entries[index]) == 0u ||
		    LruDiscardable(h, h->entries[index].logical_page_index) == 0u) {
			continue;
		}
		if (victim == SPARK_KV_PAGE_CACHE_NO_INDEX ||
		    h->entries[index].last_used_epoch < h->entries[victim].last_used_epoch) {
			victim = index;
		}
	}
	return victim;
}

static uint32_t LruValidCount(const LruHarness *h)
{
	uint32_t index;
	uint32_t count = 0u;
	for (index = 0u; index < LRU_BLOCKS; index++) {
		count += (h->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u ? 1u : 0u;
	}
	return count;
}

static void LruEvict(LruHarness *h)
{
	uint32_t victim = LruReferenceVictim(h);
	uint32_t valid = LruValidCount(h);
	SparkStatus status = SparkKvPageCacheEvictUnused(&h->cache);
	if (victim == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		CHECK(status == SPARK_STATUS_CAPACITY_EXCEEDED);
		lru_refusals++;
		return;
	}
	CHECK(status == SPARK_STATUS_OK);
	CHECK((h->entries[victim].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u);
	CHECK(LruValidCount(h) == valid - 1u);
	lru_evictions++;
}

static void LruAge(LruHarness *h)
{
	const uint64_t now = UINT64_C(2000000000);
	const uint64_t ages[3] = {0u, UINT64_C(86400), UINT64_C(400) * UINT64_C(86400)};
	uint32_t index;
	for (index = 0u; index < LRU_BLOCKS; index++) {
		if ((h->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) == 0u) {
			continue;
		}
		h->entries[index].used_seconds = now - ages[LruRand(3u)];
		lru_aged++;
	}
}

static void LruIdentity(
    SparkModelDriverCacheIdentity *identity,
    const SparkModelDriverCacheIdentity *parent,
    uint32_t token,
    uint32_t context)
{
	uint64_t state = UINT64_C(1469598103934665603) ^ ((uint64_t)token << 32u) ^ context;
	uint32_t index;
	for (index = 0u; index < sizeof(*parent); index++) {
		state = (state ^ ((const uint8_t *)parent)[index]) * UINT64_C(1099511628211);
	}
	for (index = 0u; index < sizeof(*identity); index++) {
		state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
		((uint8_t *)identity)[index] = (uint8_t)(state >> 56u);
	}
}

static uint32_t LruPrefixEntry(const LruHarness *h)
{
	uint32_t start = LruRand(LRU_BLOCKS);
	uint32_t index;
	for (index = 0u; index < LRU_BLOCKS; index++) {
		uint32_t candidate = (start + index) % LRU_BLOCKS;
		if ((h->entries[candidate].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u &&
		    h->entries[candidate].token_count % LRU_BLOCK_TOKENS == 0u) {
			return candidate;
		}
	}
	return SPARK_KV_PAGE_CACHE_NO_INDEX;
}

static void LruStartLane(LruHarness *h, SparkModelDriverCacheLane *lane, uint32_t slot)
{
	uint32_t prefix;
	memset(&h->identity[slot], 0, sizeof(h->identity[slot]));
	lane->sequence_id = h->next_sequence_id++;
	lane->sequence_position = 0u;
	prefix = LruRand(2u) == 0u ? LruPrefixEntry(h) : SPARK_KV_PAGE_CACHE_NO_INDEX;
	if (prefix == SPARK_KV_PAGE_CACHE_NO_INDEX) {
		return;
	}
	lane->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	lane->prefix_token_count = h->entries[prefix].token_count;
	lane->prefix_identity = h->entries[prefix].identity;
	lane->sequence_position = h->entries[prefix].token_count;
	h->identity[slot] = h->entries[prefix].identity;
	lru_prefix_binds++;
}

static void LruStep(LruHarness *h, uint32_t slot)
{
	SparkModelDriverCacheLane lane;
	SparkKvPageCacheSequence *sequence = &h->sequences[slot];
	uint32_t page;
	uint32_t room;
	memset(&lane, 0, sizeof(lane));
	lane.request_generation = 1u;
	lane.step_generation = 1u;
	lane.resident_sequence_slot = slot;
	lane.sequence_id = sequence->sequence_id;
	lane.sequence_position = sequence->next_token_position;
	if (sequence->sequence_id == 0u) {
		LruStartLane(h, &lane, slot);
	}
	room = LRU_BLOCK_TOKENS - (uint32_t)(lane.sequence_position % LRU_BLOCK_TOKENS);
	lane.context_token_count = (uint32_t)lane.sequence_position + 1u + LruRand(room);
	lane.publish_token_count = lane.context_token_count;
	lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	LruIdentity(&lane.publish_identity, &h->identity[slot], LruRand(LRU_ALPHABET), lane.context_token_count);
	if (SparkKvPageCacheBeginLane(&h->cache, &lane, &page) != SPARK_STATUS_OK) {
		return;
	}
	CHECK(SparkKvPageCacheCompleteLane(&h->cache, &lane) == SPARK_STATUS_OK);
	if (lane.context_token_count % LRU_BLOCK_TOKENS == 0u) {
		h->identity[slot] = lane.publish_identity;
	}
}

static void LruRelease(LruHarness *h, uint32_t slot)
{
	if (h->sequences[slot].sequence_id != 0u) {
		CHECK(SparkKvPageCacheReleaseLane(&h->cache, slot, h->sequences[slot].sequence_id) ==
		      SPARK_STATUS_OK);
	}
}

static void LruReleaseAll(LruHarness *h)
{
	uint32_t slot;
	uint32_t page;
	CHECK(SparkKvPageCacheReleaseAll(&h->cache) == SPARK_STATUS_OK);
	LruCheckList(h);
	CHECK(LruValidCount(h) == 0u);
	CHECK(h->cache.lru_head == SPARK_KV_PAGE_CACHE_NO_INDEX && h->cache.live_sequence_count == 0u);
	for (slot = 0u; slot < LRU_SEQUENCES; slot++) {
		CHECK(h->sequences[slot].sequence_id == 0u);
	}
	for (page = 0u; page < LRU_BLOCKS; page++) {
		CHECK((h->blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u);
	}
	CHECK(SparkKvPageCacheReleaseAll(&h->cache) == SPARK_STATUS_OK);
	CHECK(SparkKvPageCacheReleaseAll(0) == SPARK_STATUS_INVALID_ARGUMENT);
	for (slot = 0u; slot < LRU_SEQUENCES; slot++) {
		LruStep(h, slot);
	}
	CHECK(h->cache.live_sequence_count == LRU_SEQUENCES);
	lru_release_all++;
}

static void LruRound(void)
{
	LruHarness h;
	uint32_t slot;
	LruInit(&h);
	for (lru_step = 0u; lru_step < LRU_STEPS; lru_step++) {
		uint32_t operation = LruRand(10u);
		slot = LruRand(LRU_SEQUENCES);
		if (operation < 6u) {
			LruStep(&h, slot);
		} else if (operation < 8u) {
			LruRelease(&h, slot);
		} else if (operation < 9u) {
			LruEvict(&h);
		} else {
			LruAge(&h);
		}
		LruCheckList(&h);
	}
	if ((lru_seed & 1u) != 0u) {
		LruReleaseAll(&h);
		return;
	}
	for (slot = 0u; slot < LRU_SEQUENCES; slot++) {
		LruRelease(&h, slot);
	}
	LruCheckList(&h);
	while (LruReferenceVictim(&h) != SPARK_KV_PAGE_CACHE_NO_INDEX) {
		LruEvict(&h);
		LruCheckList(&h);
	}
	CHECK(LruValidCount(&h) == 0u && h.cache.lru_head == SPARK_KV_PAGE_CACHE_NO_INDEX);
}

static void LruTestZeroedGuards(void)
{
	SparkKvPageCache zero_cache = {0};
	SparkModelDriverCacheIdentity id = {{7u}};
	SparkModelDriverCacheProbe probe;
	SparkKvPageCacheRestoreJob job = {0};
	SparkKvLaneTransaction lane_tx = {0};
	SparkKvLaneTransactions txs = {0};
	SparkModelDriverCacheLane lane = {0};
	SparkModelDriverFrame frame = {0};
	uint32_t logical = 0u;
	uint32_t physical = 0u;

	CHECK(SparkKvPageCacheHasEntry(0, &id, 4u) == 0u);
	CHECK(SparkKvPageCacheHasEntry(&zero_cache, &id, 4u) == 0u);
	CHECK(SparkKvPageCacheHasEntry(&zero_cache, 0, 4u) == 0u);
	CHECK(SparkKvPageCachePrefixReady(0, &id, 4u) == 0u);
	CHECK(SparkKvPageCachePrefixReady(&zero_cache, &id, 4u) == 0u);
	SparkKvPageCacheProbePrefix(&zero_cache, &id, 4u, 0);
	memset(&probe, 0xA5, sizeof(probe));
	SparkKvPageCacheProbePrefix(&zero_cache, &id, 4u, &probe);
	CHECK(probe.held_token_count == 0u && probe.saved_token_count == 0u);
	CHECK(probe.resident_token_count == 0u && probe.state_token_count == 0u);

	CHECK(SparkKvPageCacheRestoreReadChain(&zero_cache, &job) == SPARK_STATUS_INVALID_ARGUMENT);
	CHECK(SparkKvPageCacheRestoreAdvance(&zero_cache, &job) == SPARK_STATUS_INVALID_ARGUMENT);
	CHECK(SparkKvPageCacheRestoreRead(&zero_cache, &job) == SPARK_STATUS_INVALID_ARGUMENT);
	CHECK(SparkKvPageCacheRestoreApply(&zero_cache, &job) == SPARK_STATUS_INVALID_ARGUMENT);
	CHECK(SparkKvPageCacheRestoreFinish(&zero_cache, &job, SPARK_STATUS_OK) ==
	      SPARK_STATUS_INVALID_ARGUMENT);

	txs.cache = &zero_cache;
	txs.lanes = &lane_tx;
	txs.logical_pages = &logical;
	txs.physical_pages = &physical;
	txs.page_capacity = 1u;
	frame.cache_lanes = &lane;
	frame.cache_lane_count = 1u;
	CHECK(SparkKvLaneTransactionsClaim(&txs, &frame) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void LruPublishThreePageChain(
    LruHarness *h,
    uint32_t slot,
    uint32_t tag,
    uint32_t private_root,
    SparkModelDriverCacheIdentity ids_out[3])
{
	SparkModelDriverCacheIdentity zero_id = {{0u}};
	uint32_t depth;
	for (depth = 0u; depth < 3u; depth++) {
		SparkModelDriverCacheLane lane;
		uint32_t page = 0u;
		uint32_t tokens = (depth + 1u) * LRU_BLOCK_TOKENS;
		memset(&lane, 0, sizeof(lane));
		lane.request_generation = 1u;
		lane.step_generation = depth + 1u;
		lane.resident_sequence_slot = slot;
		lane.sequence_id = 500u + tag;
		lane.sequence_position = depth * LRU_BLOCK_TOKENS;
		lane.context_token_count = tokens;
		lane.publish_token_count = tokens;
		lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
		LruIdentity(&ids_out[depth], depth == 0u ? &zero_id : &ids_out[depth - 1u], tag, tokens);
		lane.publish_identity = ids_out[depth];
		CHECK(SparkKvPageCacheBeginLane(&h->cache, &lane, &page) == SPARK_STATUS_OK);
		CHECK(SparkKvPageCacheCompleteLane(&h->cache, &lane) == SPARK_STATUS_OK);
		if (depth == 0u && private_root != 0u) {
			uint32_t root_idx = h->sequences[slot].terminal_entry_index;
			h->entries[root_idx].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE;
		}
	}
	LruRelease(h, slot);
}

static void LruTestZeroHeapExportAdopt(void)
{
	LruHarness src;
	LruHarness dst;
	SparkModelDriverCacheIdentity pub_a[3];
	SparkModelDriverCacheIdentity pub_b[3];
	SparkModelDriverCacheIdentity priv_c[3];
	SparkKvPageCacheResidentRecord records[LRU_BLOCKS];
	SparkKvPageCacheResidentRecord trunc_records[3];
	SparkKvPageCacheResidentRecord adv_records[3];
	uint32_t count = 0u;
	uint32_t trunc_count = 0u;
	uint32_t adopted = 0u;
	uint32_t idx;

	LruInit(&src);
	LruPublishThreePageChain(&src, 0u, 11u, 0u, pub_a);
	LruPublishThreePageChain(&src, 1u, 22u, 0u, pub_b);
	LruPublishThreePageChain(&src, 2u, 33u, 1u, priv_c);

	CHECK(SparkKvPageCacheExportResident(&src.cache, records, LRU_BLOCKS, &count) ==
	      SPARK_STATUS_OK);
	CHECK(count == 6u);
	for (idx = 0u; idx < count; idx++) {
		CHECK(records[idx].reserved0 == 0u);
		if (records[idx].page_count > 1u) {
			CHECK(records[idx].parent_record < idx);
		}
	}

	CHECK(SparkKvPageCacheExportResident(&src.cache, trunc_records, 3u, &trunc_count) ==
	      SPARK_STATUS_OK);
	CHECK(trunc_count == 3u);
	for (idx = 0u; idx < trunc_count; idx++) {
		if (trunc_records[idx].page_count > 1u) {
			CHECK(trunc_records[idx].parent_record < idx);
		}
	}

	LruInit(&dst);
	CHECK(SparkKvPageCacheAdoptResident(&dst.cache, records, count, &adopted) == SPARK_STATUS_OK);
	CHECK(adopted == 6u);
	LruCheckList(&dst);
	for (idx = 0u; idx < 3u; idx++) {
		uint32_t tok = (idx + 1u) * LRU_BLOCK_TOKENS;
		CHECK(SparkKvPageCacheHasEntry(&dst.cache, &pub_a[idx], tok) == 1u);
		CHECK(SparkKvPageCacheHasEntry(&dst.cache, &pub_b[idx], tok) == 1u);
		CHECK(SparkKvPageCacheHasEntry(&dst.cache, &priv_c[idx], tok) == 0u);
	}

	LruInit(&dst);
	adv_records[0] = records[0];
	adv_records[1] = records[0];
	LruIdentity(&adv_records[1].identity, &pub_a[0], 99u, LRU_BLOCK_TOKENS);
	adv_records[2] = records[2].parent_record == 0u ? records[2] : records[3];
	adv_records[2].parent_record = 1u;
	CHECK(SparkKvPageCacheAdoptResident(&dst.cache, adv_records, 3u, &adopted) == SPARK_STATUS_OK);
	CHECK(adopted == 1u);
	LruCheckList(&dst);
}

static void Cr17OpenStateStore(Cr17StateHarness *h, uint32_t idx, uint32_t max_pages)
{
	static const char tmpl[] = "/tmp/sparkpipe-cr17-XXXXXX";
	SparkKvPageStoreConfiguration store = {0};
	int32_t fd;
	memcpy(h->paths[idx], tmpl, sizeof(tmpl));
	fd = mkstemp(h->paths[idx]);
	CHECK(fd >= 0 && close(fd) == 0 && unlink(h->paths[idx]) == 0);
	store.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	store.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	store.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	store.logical_page_capacity = CR17_LARGE_PAGES;
	store.transfer_capacity = 1u;
	store.page_bytes = CR17_PAGE_BYTES;
	store.staging_bytes = CR17_PAGE_BYTES;
	store.backing_path = h->paths[idx];
	store.staging_address = h->staging[idx];
	store.maximum_backing_bytes = (uint64_t)max_pages * CR17_PAGE_BYTES;
	CHECK(SparkKvPageStoreInitialize(&h->stores[idx], &store) == SPARK_STATUS_OK);
}

static void Cr17InitLargeState(Cr17StateHarness *h)
{
	SparkKvCacheConfiguration arena = {0};
	SparkKvPageCacheConfiguration cfg = {0};
	memset(h, 0, sizeof(*h));
	arena.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	arena.logical_block_count = CR17_LARGE_PAGES;
	arena.resident_block_capacity = CR17_LARGE_PAGES;
	arena.block_token_count = LRU_BLOCK_TOKENS;
	arena.layer_count = 1u;
	arena.kv_head_count = 1u;
	arena.head_dim = 8u;
	arena.bytes_per_scalar = 1u;
	arena.key_block_stride_bytes = CR17_PAGE_BYTES;
	arena.key_device_base = h->device;
	arena.blocks = h->blocks;
	arena.resident_slot_logical_block_indices = h->resident_slots;
	CHECK(SparkKvCacheArenaInitialize(&h->arena, &arena) == SPARK_STATUS_OK);

	Cr17OpenStateStore(h, 0u, CR17_LARGE_PAGES);
	Cr17OpenStateStore(h, 1u, 300u);

	cfg.abi_version = SPARK_KV_PAGE_CACHE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES;
	cfg.sequence_capacity = 2u;
	cfg.entry_capacity = CR17_LARGE_PAGES;
	cfg.hash_bucket_count = CR17_LARGE_PAGES;
	cfg.kv_cache_arena = &h->arena;
	cfg.page_store = &h->stores[0];
	cfg.entries = h->entries;
	cfg.sequences = h->sequences;
	cfg.hash_bucket_heads = h->bucket_heads;
	cfg.entry_indices_by_logical_page = h->entry_map;
	CHECK(SparkKvPageCacheInitialize(&h->cache, &cfg) == SPARK_STATUS_OK);
	CHECK(SparkKvPageCacheAttachStateStore(&h->cache, &h->stores[1], 16u) == SPARK_STATUS_OK);

	h->snap_store.abi_version = SPARK_KV_SNAPSHOT_ABI_VERSION;
	h->snapshot.store = &h->snap_store;
	h->snapshot.page_capacity = 4u;
	h->snapshot.links = h->links;
	h->snapshot.page = h->snap_page;
	h->snapshot.state = h->snap_state;
	h->snapshot.pending_terminals = h->pending;
	h->snapshot.pending_capacity = CR17_LARGE_PAGES;
	CHECK(SparkKvPageCacheAttachSnapshot(&h->cache, &h->snapshot) == SPARK_STATUS_OK);
}

static void LruTestLargeStateDemote(void)
{
	static Cr17StateHarness h;
	SparkModelDriverCacheIdentity zero_id = {{0u}};
	uint8_t state_buf[CR17_PAGE_BYTES];
	uint32_t idx;

	memset(state_buf, 0x5Au, sizeof(state_buf));
	Cr17InitLargeState(&h);
	for (idx = 0u; idx < 300u; idx++) {
		SparkModelDriverCacheLane lane;
		uint32_t page = 0u;
		memset(&lane, 0, sizeof(lane));
		lane.request_generation = 1u;
		lane.step_generation = 1u;
		lane.resident_sequence_slot = 0u;
		lane.sequence_id = 1000u + idx;
		lane.context_token_count = LRU_BLOCK_TOKENS;
		lane.publish_token_count = LRU_BLOCK_TOKENS;
		lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
		LruIdentity(&lane.publish_identity, &zero_id, idx + 1u, LRU_BLOCK_TOKENS);
		SparkStatus wb;
		CHECK(SparkKvPageCacheBeginLane(&h.cache, &lane, &page) == SPARK_STATUS_OK);
		wb = SparkKvPageStoreWriteback(
		    &h.stores[1], page, h.blocks[page].resident_slot_index,
		    h.blocks[page].generation, (uintptr_t)state_buf,
		    CR17_PAGE_BYTES, 0u, 0u);
		while (wb == SPARK_STATUS_BUSY) {
			CHECK(SparkKvPageStoreWaitForTransfers(&h.stores[1]) == SPARK_STATUS_OK);
			wb = SparkKvPageStoreWriteback(
			    &h.stores[1], page, h.blocks[page].resident_slot_index,
			    h.blocks[page].generation, (uintptr_t)state_buf,
			    CR17_PAGE_BYTES, 0u, 0u);
		}
		CHECK(wb == SPARK_STATUS_OK);
		CHECK(SparkKvPageStoreWaitForTransfers(&h.stores[1]) == SPARK_STATUS_OK);
		CHECK(SparkKvPageCacheCompleteLane(&h.cache, &lane) == SPARK_STATUS_OK);
		CHECK(SparkKvPageCacheReleaseLane(&h.cache, 0u, lane.sequence_id) == SPARK_STATUS_OK);
		h.entries[h.entry_map[page]].flags |= SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED;
	}
	SparkKvPageCacheSpillStates(&h.cache);
	CHECK(h.cache.state_spill_queued_count > 0u);
	SparkKvPageCacheSaveCancelAll(&h.cache);
	for (idx = 0u; idx < 8u; idx++) {
		CHECK(SparkKvPageCacheDemoteState(&h.cache, 0, 0u) == SPARK_STATUS_OK);
	}
	CHECK(h.cache.state_pressure_demoted_count == 8u);
	(void)SparkKvPageStoreDestroy(&h.stores[1]);
	(void)SparkKvPageStoreDestroy(&h.stores[0]);
}

static void LruTestExtendedRollback(void)
{
	LruHarness h;
	SparkModelDriverCacheLane lane;
	uint32_t first_page = 0u;
	uint32_t tx_page = 0u;
	uint32_t flags = 0u;
	uint32_t page0;
	uint32_t page1;
	LruInit(&h);
	memset(&lane, 0, sizeof(lane));
	lane.request_generation = 1u;
	lane.step_generation = 1u;
	lane.sequence_id = 5001u;
	lane.resident_sequence_slot = 0u;
	lane.context_token_count = 2u * LRU_BLOCK_TOKENS;
	CHECK(SparkKvPageCacheBeginLane(&h.cache, &lane, &first_page) == SPARK_STATUS_OK);
	page0 = h.sequences[0].mutable_logical_page_index;
	page1 = h.sequences[0].mutable_following_pages[0];
	CHECK(h.sequences[0].mutable_page_count == 2u && h.arena.allocated_block_count == 2u);
	lane.context_token_count = 4u * LRU_BLOCK_TOKENS;
	CHECK(SparkKvPageCacheBeginLaneTransaction(&h.cache, &lane, &tx_page, &flags) == SPARK_STATUS_OK);
	CHECK(flags == SPARK_KV_PAGE_CACHE_MUTATION_EXTENDED_MUTABLE && h.sequences[0].mutable_page_count == 4u);
	CHECK(SparkKvPageCacheRollbackLaneTransaction(&h.cache, &lane, flags) == SPARK_STATUS_OK);
	CHECK(h.sequences[0].mutable_page_count == 2u && h.sequences[0].mutable_block_identity_count == 0u);
	CHECK(h.sequences[0].mutable_logical_page_index == page0 && h.sequences[0].mutable_following_pages[0] == page1);
	CHECK(h.blocks[page0].reference_count == 1u && h.blocks[page1].reference_count == 1u);
	lane.context_token_count = 2u * LRU_BLOCK_TOKENS;
	CHECK(SparkKvPageCacheCompleteLane(&h.cache, &lane) == SPARK_STATUS_OK);
	CHECK(SparkKvPageCacheReleaseLane(&h.cache, 0u, lane.sequence_id) == SPARK_STATUS_OK);
}

int main(void)
{
	uint32_t round;
	LruTestZeroedGuards();
	LruTestZeroHeapExportAdopt();
	LruTestLargeStateDemote();
	LruTestExtendedRollback();
	for (round = 0u; round < LRU_ROUNDS; round++) {
		lru_seed = 17u + round;
		lru_state = lru_seed;
		LruRound();
	}
	CHECK(lru_evictions > 1000u && lru_refusals > 0u && lru_prefix_binds > 1000u);
	CHECK(lru_release_all == LRU_ROUNDS / 2u && lru_aged > 1000u);
	printf(
	    "test_kv_page_cache_lru PASS rounds=%" PRIu32 " evictions=%" PRIu32
	    " refusals=%" PRIu32 " prefix_binds=%" PRIu32 " release_all=%" PRIu32
	    " aged=%" PRIu32 "; cr17_guards_export_adopt_large_state=PASS\n",
	    LRU_ROUNDS, lru_evictions, lru_refusals, lru_prefix_binds, lru_release_all, lru_aged);
	return 0;
}
