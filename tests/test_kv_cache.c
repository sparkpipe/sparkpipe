#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_kv_page_cache.h"
#include "sparkpipe/spark_kv_shared_index.h"
#include "sparkpipe/spark_kv_page_store.h"
#include "sparkpipe/spark_prefix_cache.h"
#include "kv_device_copy_test_hook.h"

#define SPARK_TEST_LOGICAL_BLOCK_COUNT 8u
#define SPARK_TEST_RESIDENT_SLOT_COUNT 2u
#define SPARK_TEST_BLOCK_TOKENS 4u
#define SPARK_TEST_BLOCK_BYTES 32u
#define SPARK_TEST_BUSY_LIMIT_NANOSECONDS UINT64_C(10000000000)

typedef struct SparkTestKvFixture
{
	SparkKvCacheArena arena;
	SparkKvCacheBlock blocks[SPARK_TEST_LOGICAL_BLOCK_COUNT];
	uint32_t resident_owners[SPARK_TEST_RESIDENT_SLOT_COUNT];
	uint8_t device[SPARK_TEST_RESIDENT_SLOT_COUNT * SPARK_TEST_BLOCK_BYTES];
	uint8_t backing[SPARK_TEST_LOGICAL_BLOCK_COUNT * SPARK_TEST_BLOCK_BYTES];
	SparkStatus evict_status;
	uint32_t evict_count;
	uint32_t evicted_logical_block;
}
SparkTestKvFixture;

static uint64_t spark_test_busy_deadline;

static uint64_t SparkTestNowNanoseconds(void)
{
	struct timespec now;
	assert(clock_gettime(CLOCK_MONOTONIC,&now) == 0);
	return((uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec);
}

static void SparkTestBusyStart(void)
{
	spark_test_busy_deadline = SparkTestNowNanoseconds() + SPARK_TEST_BUSY_LIMIT_NANOSECONDS;
}

static void SparkTestYieldBusy(void)
{
	assert(SparkTestNowNanoseconds() < spark_test_busy_deadline);
	(void)sched_yield();
}

static SparkStatus SparkTestKvEvict(
	void *context,
	uint32_t logical_block_index,
	uint32_t resident_slot_index,
	uint64_t generation,
	uintptr_t key_device_address,
	uint64_t key_bytes,
	uintptr_t value_device_address,
	uint64_t value_bytes)
{
	SparkTestKvFixture *fixture;
	(void)generation;
	fixture = (SparkTestKvFixture *)context;
	assert(fixture != 0);
	assert(resident_slot_index < SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(key_device_address == (uintptr_t)(fixture->device +
		((uint64_t)resident_slot_index * SPARK_TEST_BLOCK_BYTES)));
	assert(key_bytes == SPARK_TEST_BLOCK_BYTES);
	assert(value_device_address == 0u && value_bytes == 0u);
	fixture->evict_count++;
	fixture->evicted_logical_block = logical_block_index;
	return(fixture->evict_status);
}

static void SparkTestKvInitialize(SparkTestKvFixture *fixture)
{
	SparkKvCacheConfiguration configuration;
	uint32_t index;
	memset(fixture,0,sizeof(*fixture));
	for (index=0u; index<sizeof(fixture->backing); index++)
		fixture->backing[index] = (uint8_t)(index + 1u);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	configuration.logical_block_count = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.block_token_count = SPARK_TEST_BLOCK_TOKENS;
	configuration.resident_block_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.layer_count = 1u;
	configuration.kv_head_count = 1u;
	configuration.head_dim = 8u;
	configuration.bytes_per_scalar = 1u;
	configuration.key_block_stride_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.key_device_base = fixture->device;
	configuration.blocks = fixture->blocks;
	configuration.resident_slot_logical_block_indices = fixture->resident_owners;
	configuration.evict_function = SparkTestKvEvict;
	configuration.evict_context = fixture;
	assert(SparkKvCacheArenaInitialize(&fixture->arena,&configuration) == SPARK_STATUS_OK);
}

static uint32_t SparkTestKvAcquire(SparkTestKvFixture *fixture)
{
	uint32_t logical_block_index;
	assert(SparkKvCacheArenaAcquireBlock(&fixture->arena,&logical_block_index) == SPARK_STATUS_OK);
	return(logical_block_index);
}

static void SparkTestKvLogicalBlocksReuseBoundedResidentSlots(void)
{
	SparkTestKvFixture fixture;
	SparkKvCacheBlockView view;
	uint32_t block0,block1,block2,slot0;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) == SPARK_STATUS_OK);
	slot0 = fixture.blocks[block0].resident_slot_index;
	assert(slot0 < SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) == SPARK_STATUS_OK);
	assert(fixture.arena.resident_block_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(fixture.blocks[block0].resident_slot_index == SPARK_KV_CACHE_NO_RESIDENT_SLOT);
	assert(fixture.blocks[block0].key_device_address == 0u);
	assert(fixture.blocks[block2].resident_slot_index == slot0);
	assert(fixture.evict_count == 1u);
	assert(fixture.evicted_logical_block == block0);
	assert(SparkKvCacheArenaResolveBlock(&fixture.arena,block2,&view) == SPARK_STATUS_OK);
	assert(view.resident_slot_index == slot0);
	assert(view.key_device_address == (uintptr_t)(fixture.device + ((uint64_t)slot0 * SPARK_TEST_BLOCK_BYTES)));
}

static void SparkTestKvEvictionBackpressurePreservesResidentOwner(void)
{
	SparkTestKvFixture fixture;
	uint32_t block0,block1,block2,owner0,owner1;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) == SPARK_STATUS_OK);
	owner0 = fixture.resident_owners[0];
	owner1 = fixture.resident_owners[1];
	fixture.evict_status = SPARK_STATUS_BUSY;
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) == SPARK_STATUS_BUSY);
	assert(fixture.resident_owners[0] == owner0);
	assert(fixture.resident_owners[1] == owner1);
	assert(fixture.blocks[block2].resident_slot_index == SPARK_KV_CACHE_NO_RESIDENT_SLOT);
	fixture.evict_status = SPARK_STATUS_OK;
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) == SPARK_STATUS_OK);
	assert(fixture.evict_count == 2u);
}

static uint32_t SparkTestKvParkedBetween(uint32_t priority0,uint64_t deadline0,uint32_t priority1,uint64_t deadline1)
{
	SparkTestKvFixture fixture;
	uint32_t block0,block1,block2;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) == SPARK_STATUS_OK);
	fixture.blocks[block0].keep_priority = priority0;
	fixture.blocks[block0].keep_deadline_ns = deadline0;
	fixture.blocks[block1].keep_priority = priority1;
	fixture.blocks[block1].keep_deadline_ns = deadline1;
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) == SPARK_STATUS_OK);
	assert(fixture.evict_count == 1u && (fixture.evicted_logical_block == block0 || fixture.evicted_logical_block == block1));
	return(fixture.evicted_logical_block == block0 ? 0u : 1u);
}

static void SparkTestKvParkRanksPriorityThenDeadline(void)
{
	assert(SparkTestKvParkedBetween(0u,0u,0u,0u) == 0u);
	assert(SparkTestKvParkedBetween(5u,0u,1u,0u) == 1u);
	assert(SparkTestKvParkedBetween(1u,100u,5u,0u) == 0u);
	assert(SparkTestKvParkedBetween(3u,100u,3u,200u) == 1u);
	assert(SparkTestKvParkedBetween(3u,0u,3u,200u) == 0u);
	assert(SparkTestKvParkedBetween(3u,200u,3u,0u) == 1u);
	printf("PASS kv arena parks the lowest priority, then the latest deadline, before recency\n");
}

static void SparkTestKvSharedBlocksLiveOutsideTheSlots(void)
{
	SparkTestKvFixture fixture;
	SparkKvCacheBlockView view;
	uint32_t shared,block0,block1,block2,physical;
	SparkTestKvInitialize(&fixture);
	assert(SparkKvCacheArenaAdoptSharedBlock(&fixture.arena,0u,&shared) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvCacheArenaSetSharedWindow(&fixture.arena,SPARK_TEST_RESIDENT_SLOT_COUNT - 1u,2u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvCacheArenaSetSharedWindow(&fixture.arena,SPARK_TEST_RESIDENT_SLOT_COUNT,2u) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaAdoptSharedBlock(&fixture.arena,2u,&shared) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvCacheArenaAdoptSharedBlock(&fixture.arena,1u,&shared) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaSetSharedWindow(&fixture.arena,SPARK_TEST_RESIDENT_SLOT_COUNT,3u) == SPARK_STATUS_BUSY);
	assert(SparkKvCacheArenaResolveBlock(&fixture.arena,shared,&view) == SPARK_STATUS_OK);
	assert((view.flags & (SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_SHARED)) == (SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT | SPARK_KV_CACHE_BLOCK_FLAG_SHARED));
	assert(view.resident_slot_index == SPARK_TEST_RESIDENT_SLOT_COUNT + 1u);
	assert(view.key_device_address == fixture.arena.key_device_base + (uintptr_t)((SPARK_TEST_RESIDENT_SLOT_COUNT + 1u) * SPARK_TEST_BLOCK_BYTES));
	assert(fixture.arena.resident_block_count == 0u && fixture.arena.shared_block_count == 1u);
	assert(SparkKvCacheArenaPinResidentTable(&fixture.arena,&shared,1u,&physical) == SPARK_STATUS_OK && physical == SPARK_TEST_RESIDENT_SLOT_COUNT + 1u);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.arena,&shared,1u) == SPARK_STATUS_OK);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) == SPARK_STATUS_OK);
	assert(fixture.evict_count == 1u && fixture.evicted_logical_block == block0);
	assert((fixture.blocks[shared].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert(SparkKvCacheArenaParkResidentBlock(&fixture.arena,shared) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvCacheArenaMarkBlockNonResident(&fixture.arena,shared) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,shared) == SPARK_STATUS_OK);
	assert(fixture.arena.shared_block_count == 0u && fixture.arena.resident_block_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(fixture.resident_owners[0] != shared && fixture.resident_owners[1] != shared);
	printf("PASS kv arena shared blocks: resident in the window past the slots, never parked or counted, freed without a slot\n");
}

static void SparkTestKvParkFailureKeepsPage(void)
{
	SparkTestKvFixture fixture;
	SparkKvCacheBlockView view;
	uint32_t block0,block1,block2;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	fixture.evict_status = SPARK_STATUS_IO_ERROR;
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) ==
		SPARK_STATUS_IO_ERROR);
	assert(fixture.evict_count == 3u);
	assert(fixture.evicted_logical_block == block0);
	assert(fixture.arena.park_failure_count == 3u);
	assert(fixture.arena.park_stall_count == 1u);
	assert(fixture.arena.park_degraded == 1u && fixture.arena.park_degraded_count == 1u);
	assert(fixture.arena.resident_block_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(SparkKvCacheArenaResolveBlock(&fixture.arena,block0,&view) ==
		SPARK_STATUS_OK);
	assert((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) != 0u);
	assert((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u);
	assert(SparkKvCacheArenaResolveBlock(&fixture.arena,block1,&view) ==
		SPARK_STATUS_OK);
	assert((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) != 0u);
	assert((view.flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u);
	assert((fixture.blocks[block2].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	fixture.evict_status = SPARK_STATUS_OK;
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) ==
		SPARK_STATUS_OK);
	assert(fixture.evict_count == 4u);
	assert(fixture.evicted_logical_block == block0);
	assert(fixture.arena.park_degraded == 0u && fixture.arena.park_degraded_count == 1u);
	assert((fixture.blocks[block0].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	assert((fixture.blocks[block0].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert((fixture.blocks[block0].flags &
		(SPARK_KV_CACHE_BLOCK_FLAG_DIRTY | SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED)) == 0u);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block1) == SPARK_STATUS_OK);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) == 0u);
	assert(fixture.arena.park_failure_count == 3u);
	assert(fixture.arena.park_stall_count == 1u);
}

static void SparkTestKvEvictionInternalErrorStaysLoud(void)
{
	SparkTestKvFixture fixture;
	uint32_t block0,block1,block2;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	fixture.evict_status = SPARK_STATUS_INTERNAL_ERROR;
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) ==
		SPARK_STATUS_INTERNAL_ERROR);
	assert((fixture.blocks[block1].flags &
		SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((fixture.blocks[block1].flags &
		SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) != 0u);
	assert(fixture.arena.park_failure_count == 0u);
	assert(fixture.arena.resident_block_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
}

static SparkStatus SparkTestKvMarkResidentUntilSettled(SparkTestKvFixture *fixture,uint32_t block)
{
	SparkStatus status;
	status = SparkKvCacheArenaMarkBlockResident(&fixture->arena,block);
	SparkTestBusyStart();
	while ( status == SPARK_STATUS_BUSY )
	{
		SparkTestYieldBusy();
		status = SparkKvCacheArenaMarkBlockResident(&fixture->arena,block);
	}
	return(status);
}

static void SparkTestKvPageStoreFullDiskKeepsPagesAndRecovers(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	char path[] = "/tmp/sparkpipe-kv-full-disk-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES],expected[SPARK_TEST_BLOCK_BYTES];
	uint32_t block0,block1,block2,block3,index,slot;
	struct rlimit old_limit,full_limit;
	void *old_handler;
	int32_t descriptor;
	descriptor = mkstemp(path);
	assert(descriptor >= 0);
	assert(close(descriptor) == 0);
	assert(unlink(path) == 0);
	old_handler = signal(SIGXFSZ,SIG_IGN);
	assert(old_handler != SIG_ERR);
	assert(getrlimit(RLIMIT_FSIZE,&old_limit) == 0);
	full_limit.rlim_cur = SPARK_TEST_BLOCK_BYTES;
	full_limit.rlim_max = old_limit.rlim_max;
	SparkTestKvInitialize(&fixture);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = 2u * SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	assert(setrlimit(RLIMIT_FSIZE,&full_limit) == 0);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_CAPACITY_EXCEEDED);
	(void)unlink(path);
	assert(setrlimit(RLIMIT_FSIZE,&old_limit) == 0);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	assert(setrlimit(RLIMIT_FSIZE,&full_limit) == 0);
	fixture.arena.evict_function = SparkKvPageStoreWriteback;
	fixture.arena.evict_context = &store;
	block0 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	slot = fixture.blocks[block0].resident_slot_index;
	for ( index=0u; index<sizeof(expected); index++ )
		expected[index] = fixture.device[(uint64_t)slot * SPARK_TEST_BLOCK_BYTES +
			index] = (uint8_t)(0x5au + index);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	block1 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,block2) == SPARK_STATUS_OK);
	assert(store.write_count == 1u);
	assert((fixture.blocks[block0].flags &
		SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	block3 = SparkTestKvAcquire(&fixture);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,block3) == SPARK_STATUS_IO_ERROR);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u);
	assert((fixture.blocks[block2].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((fixture.blocks[block2].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u);
	assert((fixture.blocks[block3].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	assert(fixture.arena.park_failure_count == 3u);
	assert(fixture.arena.park_stall_count == 1u);
	assert(store.write_count == 1u);
	assert(setrlimit(RLIMIT_FSIZE,&old_limit) == 0);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,block3) == SPARK_STATUS_OK);
	assert(store.write_count == 2u);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) == 0u);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,block3) == SPARK_STATUS_OK);
	for ( index = 0u; index < 10000u; ++index )
	{
		if ( (fixture.blocks[block0].flags &
				SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u )
			break;
		(void)sched_yield();
		(void)SparkKvPageStoreProgress(&store,&fixture.arena,1u);
		(void)SparkKvPageStorePrefetch(&store,&fixture.arena,block0);
	}
	assert((fixture.blocks[block0].flags &
		SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	slot = fixture.blocks[block0].resident_slot_index;
	assert(memcmp(fixture.device + (uint64_t)slot * SPARK_TEST_BLOCK_BYTES,
		expected,sizeof(expected)) == 0);
	assert(store.read_count == 1u);
	(void)signal(SIGXFSZ,old_handler);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
}

static void SparkTestKvPageStoreRetiredWriteFailureReachesEvictor(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	char path[] = "/tmp/sparkpipe-kv-retired-failure-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	uintptr_t page0,page1;
	struct rlimit old_limit,full_limit;
	void *old_handler;
	int32_t descriptor;
	descriptor = mkstemp(path);
	assert(descriptor >= 0);
	assert(close(descriptor) == 0);
	assert(unlink(path) == 0);
	old_handler = signal(SIGXFSZ,SIG_IGN);
	assert(old_handler != SIG_ERR);
	assert(getrlimit(RLIMIT_FSIZE,&old_limit) == 0);
	full_limit.rlim_cur = SPARK_TEST_BLOCK_BYTES;
	full_limit.rlim_max = old_limit.rlim_max;
	SparkTestKvInitialize(&fixture);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = 2u * SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	assert(setrlimit(RLIMIT_FSIZE,&full_limit) == 0);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_CAPACITY_EXCEEDED);
	(void)unlink(path);
	assert(setrlimit(RLIMIT_FSIZE,&old_limit) == 0);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	assert(setrlimit(RLIMIT_FSIZE,&full_limit) == 0);
	page0 = (uintptr_t)fixture.device;
	page1 = (uintptr_t)(fixture.device + SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvPageStoreWriteback(&store,0u,0u,1u,page0,SPARK_TEST_BLOCK_BYTES,0u,0u) == SPARK_STATUS_BUSY);
	assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
	assert(SparkKvPageStoreWriteback(&store,0u,0u,1u,page0,SPARK_TEST_BLOCK_BYTES,0u,0u) == SPARK_STATUS_OK);
	assert(SparkKvPageStoreWriteback(&store,1u,1u,1u,page1,SPARK_TEST_BLOCK_BYTES,0u,0u) == SPARK_STATUS_BUSY);
	assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
	assert(SparkKvPageStoreProgress(&store,&fixture.arena,SPARK_TEST_RESIDENT_SLOT_COUNT) == SPARK_STATUS_OK);
	assert(SparkKvPageStoreWriteback(&store,1u,1u,1u,page1,SPARK_TEST_BLOCK_BYTES,0u,0u) == SPARK_STATUS_IO_ERROR);
	assert(SparkKvPageStoreWriteback(&store,1u,1u,1u,page1,SPARK_TEST_BLOCK_BYTES,0u,0u) == SPARK_STATUS_BUSY);
	assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
	assert(SparkKvPageStoreWriteback(&store,1u,1u,1u,page1,SPARK_TEST_BLOCK_BYTES,0u,0u) == SPARK_STATUS_IO_ERROR);
	assert(store.write_count == 1u && store.backing_page_count == 1u);
	assert(setrlimit(RLIMIT_FSIZE,&old_limit) == 0);
	(void)signal(SIGXFSZ,old_handler);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
}

static void SparkTestKvLogicalBlockFreeListReusesReleasedHead(void)
{
	SparkTestKvFixture fixture;
	uint32_t block0,block1,reused;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	assert(block0 == 0u && block1 == 1u);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,block0) == SPARK_STATUS_OK);
	reused = SparkTestKvAcquire(&fixture);
	assert(reused == block0);
	assert(fixture.blocks[reused].free_next == SPARK_KV_CACHE_NO_BLOCK);
}

static void SparkTestKvFramePinProtectsResidentBlock(void)
{
	SparkTestKvFixture fixture;
	uint32_t block0,block1,block2;
	SparkTestKvInitialize(&fixture);
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaPinResidentBlock(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(fixture.blocks[block0].residency_reference_count == 1u);
	assert(SparkKvCacheArenaMarkBlockNonResident(&fixture.arena,block0) == SPARK_STATUS_BUSY);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2) == SPARK_STATUS_OK);
	assert((fixture.blocks[block0].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((fixture.blocks[block1].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	assert(SparkKvCacheArenaUnpinResidentBlock(&fixture.arena,block0) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnpinResidentBlock(&fixture.arena,block0) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvCacheArenaMarkBlockNonResident(&fixture.arena,block0) == SPARK_STATUS_OK);
}

static int32_t SparkTestKvPinnedTableUsesPhysicalMapping(void)
{
	SparkTestKvFixture fixture;
	uint32_t blocks[3],pages[3],physical[3],index;
	SparkTestKvInitialize(&fixture);
	for (index=0u; index<3u; index++)
		blocks[index] = SparkTestKvAcquire(&fixture);
	if ( SparkKvCacheArenaMarkBlockResident(&fixture.arena,blocks[2]) != SPARK_STATUS_OK || SparkKvCacheArenaMarkBlockResident(&fixture.arena,blocks[0]) != SPARK_STATUS_OK )
		return(-1);
	pages[0] = blocks[2];
	pages[1] = blocks[0];
	pages[2] = blocks[2];
	if ( SparkKvCacheArenaPinResidentTable(&fixture.arena,pages,3u,physical) != SPARK_STATUS_OK )
		return(-2);
	if ( physical[0] == pages[0] || physical[0] != physical[2] || physical[0] == physical[1] || fixture.blocks[blocks[2]].residency_reference_count != 2u )
		return(-3);
	if ( SparkKvCacheArenaMarkBlockResident(&fixture.arena,blocks[1]) != SPARK_STATUS_CAPACITY_EXCEEDED )
		return(-4);
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.arena,pages,3u) != SPARK_STATUS_OK || fixture.blocks[blocks[2]].residency_reference_count != 0u )
		return(-5);
	if ( SparkKvCacheArenaMarkBlockResident(&fixture.arena,blocks[1]) != SPARK_STATUS_OK )
		return(-6);
	return(0);
}

static int32_t SparkTestKvPinnedTableFailurePreservesOtherOwners(void)
{
	SparkTestKvFixture fixture;
	uint32_t pages[3],physical[3],index;
	SparkTestKvInitialize(&fixture);
	for (index=0u; index<3u; index++)
		pages[index] = SparkTestKvAcquire(&fixture);
	if ( SparkKvCacheArenaMarkBlockResident(&fixture.arena,pages[0]) != SPARK_STATUS_OK || SparkKvCacheArenaMarkBlockResident(&fixture.arena,pages[1]) != SPARK_STATUS_OK )
		return(-7);
	if ( SparkKvCacheArenaPinResidentBlock(&fixture.arena,pages[0]) != SPARK_STATUS_OK )
		return(-8);
	if ( SparkKvCacheArenaPinResidentTable(&fixture.arena,pages,3u,physical) != SPARK_STATUS_BUSY )
		return(-9);
	if ( fixture.blocks[pages[0]].residency_reference_count != 1u || fixture.blocks[pages[1]].residency_reference_count != 0u )
		return(-10);
	fixture.blocks[pages[1]].residency_reference_count = UINT32_MAX;
	if ( SparkKvCacheArenaPinResidentTable(&fixture.arena,pages,2u,physical) != SPARK_STATUS_CAPACITY_EXCEEDED || fixture.blocks[pages[0]].residency_reference_count != 1u )
		return(-11);
	fixture.blocks[pages[1]].residency_reference_count = 0u;
	pages[1] = fixture.arena.logical_block_count;
	if ( SparkKvCacheArenaPinResidentTable(&fixture.arena,pages,2u,physical) != SPARK_STATUS_INVALID_ARGUMENT || fixture.blocks[pages[0]].residency_reference_count != 1u )
		return(-12);
	if ( SparkKvCacheArenaPinResidentTable(&fixture.arena,pages,1u,pages) != SPARK_STATUS_INVALID_ARGUMENT || SparkKvCacheArenaPinResidentTable(&fixture.arena,pages,2u,pages + 1u) != SPARK_STATUS_INVALID_ARGUMENT )
		return(-13);
	if ( SparkKvCacheArenaPinResidentTable(&fixture.arena,0,0u,0) != SPARK_STATUS_OK || SparkKvCacheArenaUnpinResidentTable(&fixture.arena,0,0u) != SPARK_STATUS_OK )
		return(-14);
	pages[1] = pages[0];
	pages[0] = fixture.arena.logical_block_count;
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.arena,pages,2u) != SPARK_STATUS_INVALID_ARGUMENT || fixture.blocks[pages[1]].residency_reference_count != 0u )
		return(-15);
	return(0);
}

static void SparkTestKvUnassignedResidentCapacityOwnership(void)
{
	SparkTestKvFixture fixture;
	uint32_t block;
	SparkTestKvInitialize(&fixture);
	block = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaReserveUnassignedResidentBlocks(&fixture.arena,2u) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnassignedResidentBlockCount(&fixture.arena) == 2u);
	assert(SparkKvCacheArenaReserveUnassignedResidentBlocks(&fixture.arena,1u) ==
		SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block) ==
		SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(SparkKvCacheArenaConsumeUnassignedResidentBlocks(&fixture.arena,1u) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaReleaseUnassignedResidentBlocks(&fixture.arena,1u) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnassignedResidentBlockCount(&fixture.arena) == 0u);
	assert(SparkKvCacheArenaReleaseUnassignedResidentBlocks(&fixture.arena,1u) ==
		SPARK_STATUS_INVALID_ARGUMENT);
}

static void SparkTestKvUnassignedOwnershipEvictsReusableResident(void)
{
	SparkTestKvFixture fixture;
	uint32_t block;
	SparkTestKvInitialize(&fixture);
	block = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaReserveUnassignedResidentBlocks(&fixture.arena,
		SPARK_TEST_RESIDENT_SLOT_COUNT) == SPARK_STATUS_OK);
	assert(fixture.arena.resident_block_count == 0u);
	assert(fixture.evict_count == 1u);
	assert(fixture.evicted_logical_block == block);
	assert(SparkKvCacheArenaUnassignedResidentBlockCount(&fixture.arena) ==
		SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(SparkKvCacheArenaReleaseUnassignedResidentBlocks(&fixture.arena,
		SPARK_TEST_RESIDENT_SLOT_COUNT) == SPARK_STATUS_OK);
}

#define SPARK_TEST_KV_OWNERSHIP_THREAD_COUNT 8u

typedef struct SparkTestKvOwnershipThread
{
	SparkKvCacheArena *arena;
	atomic_uint *ready_count;
	atomic_uint *start;
	SparkStatus status;
}
SparkTestKvOwnershipThread;

static void *SparkTestKvReserveOwnershipThread(void *context)
{
	SparkTestKvOwnershipThread *thread;
	thread = (SparkTestKvOwnershipThread *)context;
	atomic_fetch_add(thread->ready_count,1u);
	while ( atomic_load(thread->start) == 0u )
		(void)sched_yield();
	thread->status = SparkKvCacheArenaReserveUnassignedResidentBlocks(
		thread->arena,1u);
	return(0);
}

static void SparkTestKvConcurrentOwnershipSaturatesExactly(void)
{
	SparkTestKvFixture fixture;
	SparkTestKvOwnershipThread threads[SPARK_TEST_KV_OWNERSHIP_THREAD_COUNT];
	pthread_t handles[SPARK_TEST_KV_OWNERSHIP_THREAD_COUNT];
	atomic_uint ready_count,start;
	uint32_t capacity_count,index;
	SparkTestKvInitialize(&fixture);
	atomic_init(&ready_count,0u);
	atomic_init(&start,0u);
	memset(threads,0,sizeof(threads));
	for (index=0u; index<SPARK_TEST_KV_OWNERSHIP_THREAD_COUNT; index++)
	{
		threads[index].arena = &fixture.arena;
		threads[index].ready_count = &ready_count;
		threads[index].start = &start;
		assert(pthread_create(&handles[index],0,
			SparkTestKvReserveOwnershipThread,&threads[index]) == 0);
	}
	while ( atomic_load(&ready_count) != SPARK_TEST_KV_OWNERSHIP_THREAD_COUNT )
		(void)sched_yield();
	atomic_store(&start,1u);
	capacity_count = 0u;
	for (index=0u; index<SPARK_TEST_KV_OWNERSHIP_THREAD_COUNT; index++)
	{
		assert(pthread_join(handles[index],0) == 0);
		if ( threads[index].status == SPARK_STATUS_OK )
			capacity_count++;
		else
			assert(threads[index].status == SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	assert(capacity_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(SparkKvCacheArenaUnassignedResidentBlockCount(&fixture.arena) ==
		SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(SparkKvCacheArenaReleaseUnassignedResidentBlocks(&fixture.arena,
		SPARK_TEST_RESIDENT_SLOT_COUNT) == SPARK_STATUS_OK);
}

static void SparkTestKvInitializeBackend(
	SparkTestKvFixture *fixture,
	SparkKvCacheAsyncPrefetchBackend *backend)
{
	SparkKvCacheAsyncPrefetchBackendConfiguration configuration;
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_CACHE_PREFETCH_BACKEND_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_CACHE_PREFETCH_BACKEND_CONFIGURATION_DESCRIPTOR_BYTES;
	configuration.flags = SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_MEMORY_SOURCE | SPARK_KV_CACHE_PREFETCH_BACKEND_FLAG_COPY_KEY_BLOCKS;
	configuration.lane_count = 2u;
	configuration.max_inflight_prefetch_count = 2u;
	configuration.logical_block_count = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.blocks_per_poll = 1u;
	configuration.key_source_stride_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.key_transfer_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.key_source_base = fixture->backing;
	assert(SparkKvCacheAsyncPrefetchBackendInitialize(backend,&configuration) == SPARK_STATUS_OK);
}

static void SparkTestKvPrefetchUsesReservedDeviceSlot(void)
{
	SparkTestKvFixture fixture;
	SparkKvCacheAsyncPrefetchBackend backend;
	SparkKvCachePrefetchPlan plan;
	uint32_t block,slot;
	SparkTestKvInitialize(&fixture);
	block = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaBuildPrefetchPlan(&fixture.arena,&block,1u,1u,&plan) == SPARK_STATUS_OK);
	assert(plan.prefetch_block_count == 1u);
	assert(fixture.arena.reserved_block_count == 1u);
	slot = plan.blocks[0u].resident_slot_index;
	assert(slot < SPARK_TEST_RESIDENT_SLOT_COUNT);
	assert(plan.blocks[0u].key_device_address == (uintptr_t)(fixture.device + ((uint64_t)slot * SPARK_TEST_BLOCK_BYTES)));
	SparkTestKvInitializeBackend(&fixture,&backend);
	assert(SparkKvCacheAsyncPrefetchBackendStart(&backend,1u,&plan) == SPARK_STATUS_OK);
	assert(SparkKvCacheAsyncPrefetchBackendPoll(&backend,1u,&plan) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkPrefetchPlanResident(&fixture.arena,&plan) == SPARK_STATUS_OK);
	assert(fixture.arena.reserved_block_count == 0u);
	assert(fixture.arena.resident_block_count == 1u);
	assert(memcmp(fixture.device + ((uint64_t)slot * SPARK_TEST_BLOCK_BYTES),fixture.backing + ((uint64_t)block * SPARK_TEST_BLOCK_BYTES),SPARK_TEST_BLOCK_BYTES) == 0);
}

static void SparkTestKvOverlappingPrefetchReservationsAreReferenceCounted(void)
{
	SparkTestKvFixture fixture;
	SparkKvCachePrefetchPlan first,second;
	uint32_t block,slot;
	SparkTestKvInitialize(&fixture);
	block = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaBuildPrefetchPlan(&fixture.arena,&block,1u,1u,&first) == SPARK_STATUS_OK);
	slot = first.blocks[0u].resident_slot_index;
	assert(SparkKvCacheArenaBuildPrefetchPlan(&fixture.arena,&block,1u,1u,&second) == SPARK_STATUS_OK);
	assert(second.blocks[0u].resident_slot_index == slot);
	assert(fixture.blocks[block].residency_reference_count == 2u);
	assert(fixture.arena.reserved_block_count == 1u);
	assert(SparkKvCacheArenaMarkPrefetchPlanResident(&fixture.arena,&first) == SPARK_STATUS_OK);
	assert(fixture.blocks[block].residency_reference_count == 1u);
	assert(fixture.arena.resident_block_count == 1u);
	assert(fixture.arena.reserved_block_count == 0u);
	assert(SparkKvCacheArenaCancelPrefetchPlan(&fixture.arena,&second) == SPARK_STATUS_OK);
	assert(fixture.blocks[block].residency_reference_count == 0u);
	assert(fixture.blocks[block].resident_slot_index == slot);
}

static void SparkTestKvCancelledPrefetchReleasesDeviceSlot(void)
{
	SparkTestKvFixture fixture;
	SparkKvCachePrefetchPlan plan;
	uint32_t block,slot;
	SparkTestKvInitialize(&fixture);
	block = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaBuildPrefetchPlan(&fixture.arena,&block,1u,1u,&plan) == SPARK_STATUS_OK);
	slot = plan.blocks[0u].resident_slot_index;
	assert(SparkKvCacheArenaCancelPrefetchPlan(&fixture.arena,&plan) == SPARK_STATUS_OK);
	assert(fixture.arena.reserved_block_count == 0u);
	assert(fixture.blocks[block].resident_slot_index == SPARK_KV_CACHE_NO_RESIDENT_SLOT);
	assert(fixture.resident_owners[slot] == SPARK_KV_CACHE_NO_BLOCK);
}

static void SparkTestKvPrefetchCursorOwnsPlanChunking(void)
{
	SparkTestKvFixture fixture;
	SparkKvCachePrefetchCursor cursor;
	SparkKvCachePrefetchPlan plan;
	uint32_t blocks[2u];
	SparkTestKvInitialize(&fixture);
	blocks[0u] = SparkTestKvAcquire(&fixture);
	blocks[1u] = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,blocks[0u]) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,blocks[1u]) == SPARK_STATUS_OK);
	assert(SparkKvCachePrefetchCursorInitialize(&cursor,2u) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaBuildNextPrefetchPlan(&fixture.arena,blocks,1u,&cursor,&plan) == SPARK_STATUS_OK);
	assert(cursor.next_logical_block_index == 2u);
	assert(plan.requested_logical_block_count == 2u);
	assert(plan.resident_block_count == 2u);
	assert(plan.prefetch_block_count == 0u);
	assert(SparkKvCacheArenaBuildNextPrefetchPlan(&fixture.arena,blocks,1u,&cursor,&plan) == SPARK_STATUS_OK);
	assert(plan.requested_logical_block_count == 0u);
}

static void SparkTestKvPageStoreWritesDirtyOnceAndRestores(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	SparkKvCacheBlockView view;
	char path[] = "/tmp/sparkpipe-kv-page-store-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES],expected[SPARK_TEST_BLOCK_BYTES];
	uint32_t block0,block1,block2,index,slot;
	struct stat file_status;
	int32_t descriptor;
	SparkStatus status;
	SparkTestKvInitialize(&fixture);
	descriptor = mkstemp(path);
	assert(descriptor >= 0);
	assert(close(descriptor) == 0);
	assert(unlink(path) == 0);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes =
		2u * SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	fixture.arena.evict_function = SparkKvPageStoreWriteback;
	fixture.arena.evict_context = &store;
	block0 = SparkTestKvAcquire(&fixture);
	block1 = SparkTestKvAcquire(&fixture);
	block2 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	slot = fixture.blocks[block0].resident_slot_index;
	for (index=0u; index<sizeof(expected); index++)
		expected[index] = fixture.device[(uint64_t)slot * SPARK_TEST_BLOCK_BYTES +
			index] = (uint8_t)(0xa0u + index);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block1) ==
		SPARK_STATUS_OK);
	status = SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2);
	assert(status == SPARK_STATUS_BUSY);
	SparkTestBusyStart();
	while ( status == SPARK_STATUS_BUSY )
	{
		SparkTestYieldBusy();
		status = SparkKvCacheArenaMarkBlockResident(&fixture.arena,block2);
	}
	assert(status == SPARK_STATUS_OK);
	assert((fixture.blocks[block0].flags &
		SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert((fixture.blocks[block0].flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) == 0u);
	assert(store.write_count == 1u);
	status = SparkKvPageStorePrefetch(&store,&fixture.arena,block0);
	assert(status == SPARK_STATUS_BUSY);
	SparkTestBusyStart();
	for (;;)
	{
		SparkTestYieldBusy();
		status = SparkKvPageStoreProgress(&store,&fixture.arena,1u);
		assert(status == SPARK_STATUS_OK);
		status = SparkKvPageStorePrefetch(&store,&fixture.arena,block0);
		assert(status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY);
		assert(SparkKvCacheArenaResolveBlock(&fixture.arena,block0,&view) ==
			SPARK_STATUS_OK);
		if ( (view.flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u )
			break;
	}
	slot = fixture.blocks[block0].resident_slot_index;
	assert(memcmp(fixture.device + (uint64_t)slot * SPARK_TEST_BLOCK_BYTES,
		expected,sizeof(expected)) == 0);
	assert(store.write_count == 2u && store.read_count == 1u);
	assert(store.backing_page_count == 2u);
	assert(SparkKvPageStoreWriteback(&store,block2,
		fixture.blocks[block2].resident_slot_index,
		fixture.blocks[block2].generation,
		fixture.blocks[block2].key_device_address,SPARK_TEST_BLOCK_BYTES,
		0u,0u) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(SparkKvCacheArenaMarkBlockNonResident(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	assert(store.write_count == 2u);
	assert(SparkKvPageStoreInvalidate(&store,block0,
		fixture.blocks[block0].generation + 1u) == SPARK_STATUS_NOT_FOUND);
	assert(SparkKvPageStoreInvalidate(&store,block0,
		fixture.blocks[block0].generation) == SPARK_STATUS_OK);
	assert(store.backing_page_count == 1u);
	status = SparkKvPageStoreWriteback(&store,block2,
		fixture.blocks[block2].resident_slot_index,
		fixture.blocks[block2].generation,
		fixture.blocks[block2].key_device_address,SPARK_TEST_BLOCK_BYTES,
		0u,0u);
	SparkTestBusyStart();
	while ( status == SPARK_STATUS_BUSY )
	{
		SparkTestYieldBusy();
		status = SparkKvPageStoreWriteback(&store,block2,
			fixture.blocks[block2].resident_slot_index,
			fixture.blocks[block2].generation,
			fixture.blocks[block2].key_device_address,SPARK_TEST_BLOCK_BYTES,
			0u,0u);
	}
	assert(status == SPARK_STATUS_OK);
	assert(store.backing_page_count == 2u);
	assert(fstat(store.file_descriptor,&file_status) == 0);
	assert((uint64_t)file_status.st_size <= configuration.maximum_backing_bytes);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
}

typedef struct SparkTestKvBlockedCopy
{
	pthread_mutex_t mutex;
	pthread_cond_t condition;
	uint32_t active;
	uint32_t release;
}
SparkTestKvBlockedCopy;

static SparkStatus SparkTestKvBlockedPageCopy(
	void *context,
	uint32_t direction,
	uintptr_t device_address,
	void *host_address,
	uint64_t bytes)
{
	SparkTestKvBlockedCopy *copy;
	copy = (SparkTestKvBlockedCopy *)context;
	assert(copy != 0);
	assert(direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST);
	memcpy(host_address,(const void *)device_address,(size_t)bytes);
	assert(pthread_mutex_lock(&copy->mutex) == 0);
	copy->active = 1u;
	assert(pthread_cond_broadcast(&copy->condition) == 0);
	while ( copy->release == 0u )
		assert(pthread_cond_wait(&copy->condition,&copy->mutex) == 0);
	assert(pthread_mutex_unlock(&copy->mutex) == 0);
	return(SPARK_STATUS_OK);
}

static void SparkTestKvPageStoreInvalidationWaitsForTransfer(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	SparkTestKvBlockedCopy copy;
	char path[] = "/tmp/sparkpipe-kv-page-store-busy-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	uint32_t block;
	int32_t descriptor;
	SparkStatus status;
	SparkTestKvInitialize(&fixture);
	memset(&copy,0,sizeof(copy));
	assert(pthread_mutex_init(&copy.mutex,0) == 0);
	assert(pthread_cond_init(&copy.condition,0) == 0);
	descriptor = mkstemp(path);
	assert(descriptor >= 0);
	assert(close(descriptor) == 0);
	assert(unlink(path) == 0);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	configuration.copy_function = SparkTestKvBlockedPageCopy;
	configuration.copy_context = &copy;
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	block = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block) ==
		SPARK_STATUS_OK);
	assert(SparkKvPageStoreWriteback(&store,block,
		fixture.blocks[block].resident_slot_index,
		fixture.blocks[block].generation,
		fixture.blocks[block].key_device_address,SPARK_TEST_BLOCK_BYTES,0u,0u) ==
		SPARK_STATUS_BUSY);
	assert(pthread_mutex_lock(&copy.mutex) == 0);
	while ( copy.active == 0u )
		assert(pthread_cond_wait(&copy.condition,&copy.mutex) == 0);
	assert(SparkKvPageStoreInvalidate(&store,block,
		fixture.blocks[block].generation) == SPARK_STATUS_BUSY);
	copy.release = 1u;
	assert(pthread_cond_broadcast(&copy.condition) == 0);
	assert(pthread_mutex_unlock(&copy.mutex) == 0);
	status = SPARK_STATUS_BUSY;
	SparkTestBusyStart();
	while ( status == SPARK_STATUS_BUSY )
	{
		SparkTestYieldBusy();
		status = SparkKvPageStoreWriteback(&store,block,
			fixture.blocks[block].resident_slot_index,
			fixture.blocks[block].generation,
			fixture.blocks[block].key_device_address,SPARK_TEST_BLOCK_BYTES,0u,0u);
	}
	assert(status == SPARK_STATUS_OK);
	assert(SparkKvPageStoreInvalidate(&store,block,
		fixture.blocks[block].generation) == SPARK_STATUS_OK);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
	assert(pthread_cond_destroy(&copy.condition) == 0);
	assert(pthread_mutex_destroy(&copy.mutex) == 0);
}

static void SparkTestKvPageStoreDirectIoContract(void)
{
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	void *staging;
	SparkStatus status;
	assert(posix_memalign(&staging,
		(size_t)SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT,
		(size_t)SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT) == 0);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS |
		SPARK_KV_PAGE_STORE_FLAG_DIRECT_IO;
	configuration.logical_page_capacity = 1u;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT;
	configuration.maximum_backing_bytes =
		SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT;
	configuration.backing_path = "/tmp";
	configuration.staging_address = (uint8_t *)staging + 1u;
	configuration.staging_bytes = SPARK_KV_PAGE_STORE_DIRECT_IO_ALIGNMENT;
	assert(SparkKvPageStoreInitialize(&store,&configuration) ==
		SPARK_STATUS_INVALID_ARGUMENT);
	configuration.staging_address = staging;
	status = SparkKvPageStoreInitialize(&store,&configuration);
	assert(status == SPARK_STATUS_OK || status == SPARK_STATUS_UNSUPPORTED);
	if ( status == SPARK_STATUS_OK )
		SparkKvPageStoreDestroy(&store);
	free(staging);
}

static SparkStatus SparkTestKvFailingPrefetchCopy(
	void *context,
	uint32_t direction,
	uintptr_t device_address,
	void *host_address,
	uint64_t bytes)
{
	(void)context;
	if ( direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
		return(SPARK_STATUS_IO_ERROR);
	if ( direction != SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	memcpy(host_address,(const void *)device_address,(size_t)bytes);
	return(SPARK_STATUS_OK);
}

static void SparkTestKvPageStoreFailedPrefetchCancelsReservation(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	char path[] = "/tmp/sparkpipe-kv-page-store-fail-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	uint32_t attempts,block0;
	int32_t descriptor;
	SparkStatus status;
	SparkTestKvInitialize(&fixture);
	descriptor = mkstemp(path);
	assert(descriptor >= 0);
	assert(close(descriptor) == 0);
	assert(unlink(path) == 0);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	configuration.copy_function = SparkTestKvFailingPrefetchCopy;
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	fixture.arena.evict_function = SparkKvPageStoreWriteback;
	fixture.arena.evict_context = &store;
	block0 = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,block0) ==
		SPARK_STATUS_OK);
	status = SparkKvCacheArenaMarkBlockNonResident(&fixture.arena,block0);
	SparkTestBusyStart();
	while ( status == SPARK_STATUS_BUSY )
	{
		SparkTestYieldBusy();
		status = SparkKvCacheArenaMarkBlockNonResident(&fixture.arena,block0);
	}
	assert(status == SPARK_STATUS_OK);
	assert(SparkKvPageStorePrefetch(&store,&fixture.arena,block0) ==
		SPARK_STATUS_BUSY);
	status = SPARK_STATUS_OK;
	for (attempts=0u; attempts<100000u && status==SPARK_STATUS_OK; attempts++)
	{
		(void)sched_yield();
		status = SparkKvPageStoreProgress(&store,&fixture.arena,1u);
		if ( status == SPARK_STATUS_OK )
		{
			status = SparkKvPageStorePrefetch(&store,&fixture.arena,block0);
			if ( status == SPARK_STATUS_BUSY )
				status = SPARK_STATUS_OK;
		}
	}
	assert(status == SPARK_STATUS_IO_ERROR);
	assert(fixture.arena.reserved_block_count == 0u);
	assert((fixture.blocks[block0].flags &
		SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
}

static SparkStatus SparkTestKvRecordWrite(SparkKvPageStore *store,uint32_t logical_page,uint64_t generation,const uint8_t *source)
{
	SparkStatus status;
	status = SparkKvPageStoreWriteback(store,logical_page,0u,generation,(uintptr_t)source,SPARK_TEST_BLOCK_BYTES,0u,0u);
	if ( status == SPARK_STATUS_BUSY )
	{
		status = SparkKvPageStoreWaitForTransfers(store);
		if ( status == SPARK_STATUS_OK )
			status = SparkKvPageStoreWriteback(store,logical_page,0u,generation,(uintptr_t)source,SPARK_TEST_BLOCK_BYTES,0u,0u);
	}
	return(status);
}

static int32_t SparkTestKvRecordRead(SparkKvPageStore *store,uint8_t *source,uint8_t *output,uint8_t *other)
{
	SparkTestKvFixture fixture;
	uint32_t index,attempts;
	SparkStatus status = SPARK_STATUS_BUSY;
	SparkTestKvInitialize(&fixture);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		source[index] = (uint8_t)(index + 7u);
	memset(output,0,SPARK_TEST_BLOCK_BYTES);
	memset(other,0,SPARK_TEST_BLOCK_BYTES);
	if ( SparkTestKvRecordWrite(store,1u,7u,source) != SPARK_STATUS_OK || SparkKvPageStoreReadback(store,1u,6u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_NOT_FOUND || SparkKvPageStoreReadback(store,1u,7u,(uintptr_t)output,1u) != SPARK_STATUS_INVALID_ARGUMENT )
		return(-50);
	if ( SparkKvPageStoreReadback(store,1u,7u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_BUSY || SparkKvPageStoreInvalidate(store,1u,7u) != SPARK_STATUS_BUSY || SparkKvPageStoreReadback(store,1u,7u,(uintptr_t)other,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_BUSY )
		return(-51);
	for (attempts=0u; attempts<100000u && status==SPARK_STATUS_BUSY; attempts++)
	{
		if ( SparkKvPageStoreProgress(store,&fixture.arena,1u) != SPARK_STATUS_OK )
			return(-52);
		status = SparkKvPageStoreReadback(store,1u,7u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES);
		(void)sched_yield();
	}
	if ( status != SPARK_STATUS_OK || memcmp(output,source,SPARK_TEST_BLOCK_BYTES) != 0 || fixture.arena.resident_block_count != 0u || fixture.arena.reserved_block_count != 0u )
		return(-53);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		if ( other[index] != 0u )
			return(-54);
	if ( SparkKvPageStoreInvalidate(store,1u,7u) != SPARK_STATUS_OK || SparkKvPageStoreReadback(store,1u,7u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_NOT_FOUND || SparkTestKvRecordWrite(store,1u,8u,source) != SPARK_STATUS_OK || SparkKvPageStoreReadback(store,1u,7u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_NOT_FOUND )
		return(-55);
	store->copy_function = SparkTestKvFailingPrefetchCopy;
	status = SPARK_STATUS_BUSY;
	for (attempts=0u; attempts<100000u && status==SPARK_STATUS_BUSY; attempts++)
	{
		status = SparkKvPageStoreReadback(store,1u,8u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES);
		(void)sched_yield();
	}
	return(status == SPARK_STATUS_OK && memcmp(output,source,SPARK_TEST_BLOCK_BYTES) == 0 ? 0 : -56);
}

static int32_t SparkTestKvPageStoreReadback(void)
{
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration configuration = {0};
	uint8_t staging[SPARK_TEST_BLOCK_BYTES],source[SPARK_TEST_BLOCK_BYTES],output[SPARK_TEST_BLOCK_BYTES],other[SPARK_TEST_BLOCK_BYTES];
	char path[] = "/tmp/sparkpipe-kv-readback-XXXXXX";
	int32_t descriptor,status;
	descriptor = mkstemp(path);
	if ( descriptor < 0 || close(descriptor) != 0 || unlink(path) != 0 )
		return(-57);
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = 2u;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = configuration.maximum_backing_bytes = sizeof(staging);
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	if ( SparkKvPageStoreInitialize(&store,&configuration) != SPARK_STATUS_OK )
		return(-58);
	status = SparkTestKvRecordRead(&store,source,output,other);
	SparkKvPageStoreDestroy(&store);
	if ( unlink(path) != 0 )
		return(-59);
	return(status);
}

static SparkStatus SparkTestKvReadUntilSettled(SparkKvPageStore *store,SparkTestKvFixture *fixture,uint32_t logical_page,uint64_t generation,uint8_t *output)
{
	SparkStatus status = SPARK_STATUS_BUSY;
	uint32_t attempts;
	for (attempts=0u; attempts<100000u && status==SPARK_STATUS_BUSY; attempts++)
	{
		if ( SparkKvPageStoreProgress(store,&fixture->arena,1u) != SPARK_STATUS_OK )
			return(SPARK_STATUS_INTERNAL_ERROR);
		status = SparkKvPageStoreReadback(store,logical_page,generation,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES);
		(void)sched_yield();
	}
	return(status);
}

static int32_t SparkTestKvPageStoreDigestMismatch(void)
{
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration configuration = {0};
	SparkTestKvFixture fixture;
	uint8_t staging[SPARK_TEST_BLOCK_BYTES],source[SPARK_TEST_BLOCK_BYTES],output[SPARK_TEST_BLOCK_BYTES],flip = 0x5au;
	char path[] = "/tmp/sparkpipe-kv-digest-XXXXXX";
	int32_t descriptor,result = 0;
	uint32_t index;
	descriptor = mkstemp(path);
	if ( descriptor < 0 || close(descriptor) != 0 || unlink(path) != 0 )
		return(-70);
	SparkTestKvInitialize(&fixture);
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = 2u;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = configuration.maximum_backing_bytes = sizeof(staging);
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	if ( SparkKvPageStoreInitialize(&store,&configuration) != SPARK_STATUS_OK )
		return(-71);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		source[index] = (uint8_t)(index * 3u + 1u);
	if ( SparkTestKvRecordWrite(&store,1u,7u,source) != SPARK_STATUS_OK || SparkKvPageStoreWaitForTransfers(&store) != SPARK_STATUS_OK )
		result = -72;
	descriptor = open(path,O_RDWR);
	if ( result == 0 && (descriptor < 0 || pwrite(descriptor,&flip,1u,17) != 1 || close(descriptor) != 0) )
		result = -73;
	if ( result == 0 && SparkTestKvReadUntilSettled(&store,&fixture,1u,7u,output) != SPARK_STATUS_NOT_FOUND )
		result = -74;
	if ( result == 0 && (store.read_digest_mismatch_count != 1u || store.read_count != 0u || store.backing_page_count != 0u) )
		result = -75;
	if ( result == 0 && SparkKvPageStoreReadback(&store,1u,7u,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_NOT_FOUND )
		result = -76;
	if ( result == 0 && (SparkTestKvRecordWrite(&store,1u,8u,source) != SPARK_STATUS_OK || SparkKvPageStoreWaitForTransfers(&store) != SPARK_STATUS_OK ||
		SparkTestKvReadUntilSettled(&store,&fixture,1u,8u,output) != SPARK_STATUS_OK || memcmp(output,source,SPARK_TEST_BLOCK_BYTES) != 0) )
		result = -77;
	SparkKvPageStoreDestroy(&store);
	if ( unlink(path) != 0 && result == 0 )
		result = -78;
	return(result);
}

static void SparkTestPrefixCacheReusesCommittedLogicalBlocks(void)
{
	SparkTestKvFixture fixture;
	SparkPrefixCache cache;
	SparkPrefixCacheConfiguration configuration;
	SparkPrefixCacheEntry entries[8u];
	SparkPrefixCacheSequenceBinding bindings[16u];
	SparkPrefixCacheLookup lookup;
	uint32_t tokens[16u],index;
	SparkTestKvInitialize(&fixture);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	configuration.block_token_count = SPARK_TEST_BLOCK_TOKENS;
	configuration.entry_count = 8u;
	configuration.logical_block_count = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.sequence_binding_count = 16u;
	configuration.entries = entries;
	configuration.sequence_bindings = bindings;
	configuration.kv_cache_arena = &fixture.arena;
	assert(SparkPrefixCacheInitialize(&cache,&configuration) == SPARK_STATUS_OK);
	for (index=0u; index<16u; index++)
		tokens[index] = 1000u + index;
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,16u,&lookup) == SPARK_STATUS_OK);
	assert(lookup.matched_token_count == 16u);
	assert(SparkPrefixCacheLookupPrompt(&cache,2u,tokens,16u,&lookup) == SPARK_STATUS_OK);
	assert(lookup.matched_token_count == 12u);
	assert(lookup.matched_block_count == 3u);
	assert(cache.hit_count == 1u);
}

static void SparkTestPrefixCacheResumeOpen(SparkTestKvFixture *fixture,SparkPrefixCache *cache,SparkPrefixCacheEntry *entries,SparkPrefixCacheSequenceBinding *bindings)
{
	SparkPrefixCacheConfiguration configuration;
	SparkTestKvInitialize(fixture);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	configuration.block_token_count = SPARK_TEST_BLOCK_TOKENS;
	configuration.entry_count = 8u;
	configuration.logical_block_count = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.sequence_binding_count = 16u;
	configuration.entries = entries;
	configuration.sequence_bindings = bindings;
	configuration.kv_cache_arena = &fixture->arena;
	assert(SparkPrefixCacheInitialize(cache,&configuration) == SPARK_STATUS_OK);
}

static void SparkTestPrefixCacheResumePoints(void)
{
	SparkTestKvFixture fixture,imported_fixture;
	SparkPrefixCache cache,imported;
	SparkPrefixCacheEntry entries[8u],imported_entries[8u];
	SparkPrefixCacheSequenceBinding bindings[16u],imported_bindings[16u];
	SparkPrefixCacheCommittedRecord records[8u];
	SparkPrefixCacheLookup lookup;
	uint32_t tokens[16u],other[16u],index,count,resume_records,added,skipped;
	SparkTestPrefixCacheResumeOpen(&fixture,&cache,entries,bindings);
	for (index=0u; index<16u; index++)
		tokens[index] = other[index] = 2000u + index;
	other[10] = 7u;
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,8u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,8u) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,16u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,4u) == 0u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,12u) == 8u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,other,12u) == 8u);
	assert(SparkPrefixCacheMarkResume(&cache,other,12u) == SPARK_STATUS_NOT_FOUND);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,16u) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,16u) == 16u);
	assert(SparkPrefixCacheExportCommitted(&cache,records,8u,&count) == SPARK_STATUS_OK && count == 4u);
	for (index=0u,resume_records=0u; index<count; index++)
		resume_records += records[index].flags == SPARK_PREFIX_CACHE_ENTRY_FLAG_RESUME ? 1u : 0u;
	assert(resume_records == 2u);
	SparkTestPrefixCacheResumeOpen(&imported_fixture,&imported,imported_entries,imported_bindings);
	records[0].flags |= 0x40u;
	assert(SparkPrefixCacheImportCommitted(&imported,records,count,&added,&skipped) == SPARK_STATUS_OK && added == 0u && skipped == count);
	records[0].flags &= ~0x40u;
	assert(SparkPrefixCacheImportCommitted(&imported,records,count,&added,&skipped) == SPARK_STATUS_OK && added == count && skipped == 0u);
	assert(SparkPrefixCacheResumeTokenCount(&imported,tokens,16u) == 16u);
	assert(SparkPrefixCacheResumeTokenCount(&imported,tokens,12u) == 8u);
	printf("prefix cache resume points: only marked publication ends resume, a lookup truncates to the last one, and the marks survive export and import: ok\n");
}

static double SparkTestNowSeconds(void)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC,&now);
	return((double)now.tv_sec + (double)now.tv_nsec / 1e9);
}

static void SparkTestPrefixCacheImportScale(void)
{
	enum { records_total = 120000 };
	const uint32_t buckets = 2u * records_total;
	SparkKvCacheConfiguration arena_configuration;
	SparkPrefixCacheConfiguration configuration;
	SparkKvCacheArena arena;
	SparkPrefixCache cache;
	uint32_t resident[2u],added,skipped,index;
	uint8_t device[2u * SPARK_TEST_BLOCK_BYTES];
	uint32_t now = (uint32_t)time(0);
	double started,elapsed;
	SparkKvCacheBlock *blocks = (SparkKvCacheBlock *)calloc(records_total,sizeof(blocks[0]));
	SparkPrefixCacheEntry *entries = (SparkPrefixCacheEntry *)calloc(records_total,sizeof(entries[0]));
	SparkPrefixCacheSequenceBinding *bindings = (SparkPrefixCacheSequenceBinding *)calloc(16u,sizeof(bindings[0]));
	SparkPrefixCacheCommittedRecord *records = (SparkPrefixCacheCommittedRecord *)calloc(records_total,sizeof(records[0]));
	uint32_t *entry_heads = (uint32_t *)malloc(buckets * sizeof(uint32_t));
	uint32_t *lookup_heads = (uint32_t *)malloc(buckets * sizeof(uint32_t));
	uint32_t *sequence_heads = (uint32_t *)malloc(buckets * sizeof(uint32_t));
	assert(blocks != 0 && entries != 0 && bindings != 0 && records != 0 && entry_heads != 0 && lookup_heads != 0 && sequence_heads != 0);
	memset(&arena_configuration,0,sizeof(arena_configuration));
	arena_configuration.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena_configuration.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	arena_configuration.logical_block_count = records_total;
	arena_configuration.block_token_count = SPARK_TEST_BLOCK_TOKENS;
	arena_configuration.resident_block_capacity = 2u;
	arena_configuration.layer_count = 1u;
	arena_configuration.kv_head_count = 1u;
	arena_configuration.head_dim = 8u;
	arena_configuration.bytes_per_scalar = 1u;
	arena_configuration.key_block_stride_bytes = SPARK_TEST_BLOCK_BYTES;
	arena_configuration.key_device_base = device;
	arena_configuration.blocks = blocks;
	arena_configuration.resident_slot_logical_block_indices = resident;
	arena_configuration.evict_function = SparkTestKvEvict;
	arena_configuration.evict_context = 0;
	assert(SparkKvCacheArenaInitialize(&arena,&arena_configuration) == SPARK_STATUS_OK);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	configuration.block_token_count = SPARK_TEST_BLOCK_TOKENS;
	configuration.entry_count = records_total;
	configuration.logical_block_count = records_total;
	configuration.sequence_binding_count = 16u;
	configuration.entries = entries;
	configuration.sequence_bindings = bindings;
	configuration.kv_cache_arena = &arena;
	configuration.entry_hash_bucket_count = buckets;
	configuration.binding_hash_bucket_count = buckets;
	configuration.entry_hash_bucket_heads = entry_heads;
	configuration.binding_lookup_hash_bucket_heads = lookup_heads;
	configuration.binding_sequence_hash_bucket_heads = sequence_heads;
	assert(SparkPrefixCacheInitialize(&cache,&configuration) == SPARK_STATUS_OK);
	for (index=0u; index<records_total; index++)
	{
		records[index].first_token_index = index * SPARK_TEST_BLOCK_TOKENS;
		records[index].token_count = SPARK_TEST_BLOCK_TOKENS;
		records[index].parent_hash = index == 0u ? 0u : UINT64_C(0x1000000000000000) + index;
		records[index].block_hash = UINT64_C(0x1000000000000001) + index;
		records[index].content_hash = index;
		records[index].used_seconds = now;
	}
	started = SparkTestNowSeconds();
	assert(SparkPrefixCacheImportCommitted(&cache,records,records_total,&added,&skipped) == SPARK_STATUS_OK && added == records_total && skipped == 0u);
	elapsed = SparkTestNowSeconds() - started;
	assert(elapsed < 2.0);
	records[0].block_hash = UINT64_C(0x2000000000000000);
	memset(entries,0,records_total * sizeof(entries[0]));
	memset(blocks,0,records_total * sizeof(blocks[0]));
	assert(SparkKvCacheArenaInitialize(&arena,&arena_configuration) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheInitialize(&cache,&configuration) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheImportCommitted(&cache,records,2u,&added,&skipped) == SPARK_STATUS_OK && added == 1u && skipped == 1u);
	printf("prefix cache import: %u chained records load in %.3f s, so the parent search does not scan the cache, and a record with no parent is still skipped\n",(uint32_t)records_total,elapsed);
	free(blocks);
	free(entries);
	free(bindings);
	free(records);
	free(entry_heads);
	free(lookup_heads);
	free(sequence_heads);
}

static void SparkTestPrefixCacheResumeInsideLastBlock(void)
{
	SparkTestKvFixture fixture;
	SparkPrefixCache cache;
	SparkPrefixCacheEntry entries[8u];
	SparkPrefixCacheSequenceBinding bindings[16u];
	SparkPrefixCacheLookup lookup;
	uint32_t tokens[12u],extended[12u],index,shape;
	for (shape=0u; shape<2u; shape++)
	{
		uint32_t prompt = shape == 0u ? SPARK_TEST_BLOCK_TOKENS + 2u : 2u * SPARK_TEST_BLOCK_TOKENS;
		SparkTestPrefixCacheResumeOpen(&fixture,&cache,entries,bindings);
		for (index=0u; index<12u; index++)
			tokens[index] = extended[index] = 3000u + index;
		for (index=prompt; index<12u; index++)
			extended[index] = 9000u + index;
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,prompt - 1u,&lookup) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheMarkResume(&cache,tokens,prompt - 1u) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,prompt,&lookup) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheResumeTokenCount(&cache,extended,prompt) == prompt - 1u);
		assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,prompt - 1u) == prompt - 1u);
		assert(SparkPrefixCacheResumeTokenCount(&cache,extended,SPARK_TEST_BLOCK_TOKENS) == 0u);
		assert(SparkPrefixCacheMarkResume(&cache,tokens,prompt) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheResumeTokenCount(&cache,extended,prompt) == prompt);
	}
	printf("prefix cache resume points: a resumable point inside the last matched block is found under a longer stateless publication, partial or full, and a resumable longest match still wins: ok\n");
}

static void SparkTestPrefixCacheResumeInsideEarlierBlock(void)
{
	SparkTestKvFixture fixture,imported_fixture;
	SparkPrefixCache cache,imported;
	SparkPrefixCacheEntry entries[8u],imported_entries[8u];
	SparkPrefixCacheSequenceBinding bindings[16u],imported_bindings[16u];
	SparkPrefixCacheCommittedRecord records[8u];
	SparkPrefixCacheLookup lookup;
	uint32_t tokens[16u],follow[16u],sibling[16u],index,count,added,skipped;
	const uint32_t checkpoint = SPARK_TEST_BLOCK_TOKENS + 2u,reply_end = 3u * SPARK_TEST_BLOCK_TOKENS + 2u;
	SparkTestPrefixCacheResumeOpen(&fixture,&cache,entries,bindings);
	for (index=0u; index<16u; index++)
		tokens[index] = follow[index] = sibling[index] = 4000u + index;
	for (index=reply_end; index<16u; index++)
		follow[index] = 9500u + index;
	sibling[checkpoint - 1u] = 11u;
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,checkpoint,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,checkpoint) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,checkpoint + 1u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,reply_end,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheResumeTokenCount(&cache,follow,reply_end) == checkpoint);
	assert(SparkPrefixCacheResumeTokenCount(&cache,follow,checkpoint) == checkpoint);
	assert(SparkPrefixCacheResumeTokenCount(&cache,follow,checkpoint - 1u) == 0u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,sibling,checkpoint - 1u) == 0u);
	assert(SparkPrefixCacheExportCommitted(&cache,records,8u,&count) == SPARK_STATUS_OK);
	SparkTestPrefixCacheResumeOpen(&imported_fixture,&imported,imported_entries,imported_bindings);
	assert(SparkPrefixCacheImportCommitted(&imported,records,count,&added,&skipped) == SPARK_STATUS_OK && added == count && skipped == 0u);
	assert(SparkPrefixCacheResumeTokenCount(&imported,follow,reply_end) == checkpoint);
	printf("prefix cache resume points: a resumable point inside an earlier matched block is found when a later turn matches past it, a sibling that diverges before it gets none, and import keeps it findable: ok\n");
}

static void SparkTestPrefixCacheRetention(void)
{
	SparkTestKvFixture fixture,imported_fixture;
	SparkPrefixCache cache,imported;
	SparkPrefixCacheEntry entries[8u],imported_entries[8u];
	SparkPrefixCacheSequenceBinding bindings[16u],imported_bindings[16u];
	SparkPrefixCacheCommittedRecord records[8u];
	SparkPrefixCacheLookup lookup;
	uint32_t tokens[12u],index,count,added,skipped;
	const uint64_t now = (uint64_t)time(0),month = UINT64_C(30) * UINT64_C(86400);
	SparkTestPrefixCacheResumeOpen(&fixture,&cache,entries,bindings);
	for (index=0u; index<12u; index++)
		tokens[index] = 6000u + index;
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,3u * SPARK_TEST_BLOCK_TOKENS,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheExportCommitted(&cache,records,8u,&count) == SPARK_STATUS_OK && count == 3u);
	for (index=0u; index<count; index++)
		assert(records[index].used_seconds != 0u && (uint64_t)records[index].used_seconds + 60u >= now);
	SparkTestPrefixCacheResumeOpen(&imported_fixture,&imported,imported_entries,imported_bindings);
	records[0].used_seconds = 0u;
	assert(SparkPrefixCacheImportCommitted(&imported,records,1u,&added,&skipped) == SPARK_STATUS_OK && added == 0u && skipped == 1u);
	for (index=0u; index<count; index++)
		records[index].used_seconds = (uint32_t)(now - month);
	assert(SparkPrefixCacheImportCommitted(&imported,records,count,&added,&skipped) == SPARK_STATUS_OK && added == count && skipped == 0u);
	assert(SparkPrefixCacheResumeTokenCount(&imported,tokens,3u * SPARK_TEST_BLOCK_TOKENS) == SparkPrefixCacheResumeTokenCount(&cache,tokens,3u * SPARK_TEST_BLOCK_TOKENS));
	assert(SparkPrefixCacheExportCommitted(&imported,records + 4u,4u,&added) == SPARK_STATUS_OK && added == count);
	for (index=0u; index<count; index++)
		assert(records[4u + index].used_seconds == (uint32_t)(now - month));
	printf("prefix cache retention: an index record last used a month ago is imported with its use time and stays, and a record without a use time is refused: ok\n");
}

static void SparkTestPrefixCacheResumeSuperseded(void)
{
	SparkTestKvFixture fixture;
	SparkPrefixCache cache;
	SparkPrefixCacheEntry entries[8u];
	SparkPrefixCacheSequenceBinding bindings[16u];
	SparkPrefixCacheLookup lookup;
	const uint32_t anchor = 3u * SPARK_TEST_BLOCK_TOKENS,checkpoint = 6u * SPARK_TEST_BLOCK_TOKENS + 2u;
	uint32_t tokens[28u],index,position,superseded,total = 0u;
	SparkTestPrefixCacheResumeOpen(&fixture,&cache,entries,bindings);
	for (index=0u; index<28u; index++)
		tokens[index] = 5000u + index;
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,checkpoint,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,28u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheSupersedeResume(&cache,tokens,8u,0u,anchor,&superseded) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkPrefixCacheSupersedeResume(&cache,tokens,8u,4u,anchor + 1u,&superseded) == SPARK_STATUS_INVALID_ARGUMENT);
	for (position=SPARK_TEST_BLOCK_TOKENS; position<=6u*SPARK_TEST_BLOCK_TOKENS; position+=SPARK_TEST_BLOCK_TOKENS)
	{
		assert(SparkPrefixCacheMarkResume(&cache,tokens,position) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheSupersedeResume(&cache,tokens,position,4u,anchor,&superseded) == SPARK_STATUS_OK);
		assert(superseded == (position == 5u * SPARK_TEST_BLOCK_TOKENS || position == 6u * SPARK_TEST_BLOCK_TOKENS ? 1u : 0u));
		total += superseded;
	}
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,11u) == 0u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,15u) == 12u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,23u) == 20u);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,checkpoint) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheSupersedeResume(&cache,tokens,checkpoint,4u,anchor,&superseded) == SPARK_STATUS_OK && superseded == 0u);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,28u) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheSupersedeResume(&cache,tokens,28u,4u,anchor,&superseded) == SPARK_STATUS_OK && superseded == 0u);
	assert(total == 2u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,15u) == 12u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,19u) == 16u);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,checkpoint) == checkpoint);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,27u) == checkpoint);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,28u) == 28u);
	printf("prefix cache resume points: marking a resume point clears the block-aligned ones on its path beyond the three nearest, as the ranks drop those states, keeps every checkpoint-aligned one, and never counts a resume point inside a block: ok\n");
}

static void SparkTestPrefixCachePartialPublication(void)
{
	for (uint32_t hashed=0u; hashed<2u; hashed++)
	{
		SparkPrefixCache cache;
		SparkPrefixCacheConfiguration config = {0};
		SparkPrefixCacheEntry entries[8];
		SparkPrefixCacheSequenceBinding bindings[16];
		SparkPrefixCacheLookup lookup;
		uint32_t entry_heads[8],lookup_heads[16],sequence_heads[16];
		uint32_t tokens[66],other[66],old_index;
		config.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
		config.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
		config.block_token_count = 64u;
		config.entry_count = config.logical_block_count = 8u;
		config.sequence_binding_count = 16u;
		config.entries = entries;
		config.sequence_bindings = bindings;
		if ( hashed != 0u )
		{
			config.entry_hash_bucket_count = 8u;
			config.binding_hash_bucket_count = 16u;
			config.entry_hash_bucket_heads = entry_heads;
			config.binding_lookup_hash_bucket_heads = lookup_heads;
			config.binding_sequence_hash_bucket_heads = sequence_heads;
		}
		assert(SparkPrefixCacheInitialize(&cache,&config) == SPARK_STATUS_OK);
		for (uint32_t i=0u; i<66u; i++)
			tokens[i] = other[i] = 100u + i;
		other[63] += 1000u;
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,63u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 63u && lookup.matched_block_count == 1u);
		assert(SparkPrefixCacheLookupPrompt(&cache,2u,tokens,64u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 63u && lookup.matched_block_count == 1u);
		old_index = lookup.logical_block_index;
		assert(SparkPrefixCacheCommitPrompt(&cache,2u,tokens,64u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 64u);
		assert(entries[old_index].token_count == 63u && entries[old_index].reference_count == 1u);
		assert(SparkPrefixCacheLookupPrompt(&cache,3u,other,65u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 63u && lookup.logical_block_index == old_index);
		assert(SparkPrefixCacheCommitPrompt(&cache,3u,other,65u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 65u && lookup.matched_block_count == 2u);
		assert(SparkPrefixCacheLookupPrompt(&cache,4u,other,66u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 65u);
		assert(SparkPrefixCacheProbePrompt(&cache,5u,tokens,65u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 64u);
		assert(SparkPrefixCacheProbePrompt(&cache,5u,tokens,64u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 63u);
		{
			uint32_t table[2],matched,count;
			SparkKvCachePrefetchSourceBlock sources[2];
			assert(SparkPrefixCacheProbeLogicalBlockTable(&cache,other,66u,table,2u,&matched,&count) == SPARK_STATUS_OK);
			assert(matched == 65u && count == 2u);
			assert(SparkPrefixCacheProbeReusablePrefixPrefetchSources(&cache,other,66u,sources,2u,&matched,&count) == SPARK_STATUS_OK);
			assert(matched == 65u && count == 2u && sources[0].token_count == 64u && sources[1].token_count == 1u);
			assert(SparkPrefixCacheProtectPromptLookahead(&cache,other,66u,1u,&matched,&count) == SPARK_STATUS_OK);
			assert(matched == 65u && count == 2u);
		}
		for (uint32_t sequence=1u; sequence<=4u; sequence++)
			assert(SparkPrefixCacheReleaseSequence(&cache,sequence) == SPARK_STATUS_OK);
		for (uint32_t i=0u; i<8u; i++)
			assert(entries[i].reference_count == 0u);
	}
	{
		SparkPrefixCache cache;
		SparkPrefixCacheConfiguration config = {0};
		SparkPrefixCacheEntry entries[2];
		SparkPrefixCacheSequenceBinding bindings[4];
		SparkPrefixCacheLookup lookup;
		uint32_t tokens[65],other[65];
		config.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
		config.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
		config.block_token_count = 64u;
		config.entry_count = config.logical_block_count = 2u;
		config.sequence_binding_count = 4u;
		config.entries = entries;
		config.sequence_bindings = bindings;
		assert(SparkPrefixCacheInitialize(&cache,&config) == SPARK_STATUS_OK);
		for (uint32_t i=0u; i<65u; i++)
		{
			tokens[i] = i + 1u;
			other[i] = i + 101u;
		}
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,63u,&lookup) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPrompt(&cache,2u,other,63u,&lookup) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,64u,&lookup) == SPARK_STATUS_CAPACITY_EXCEEDED);
		assert(entries[0].reference_count == 1u && entries[0].token_count == 63u);
		assert(entries[1].reference_count == 1u && entries[1].token_count == 63u);
		assert(SparkPrefixCacheLookupPrompt(&cache,3u,tokens,64u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 63u && entries[0].reference_count == 2u);
		assert(SparkPrefixCacheReleaseSequence(&cache,2u) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,65u,&lookup) == SPARK_STATUS_CAPACITY_EXCEEDED);
		assert(entries[0].reference_count == 2u && entries[0].token_count == 63u);
		assert(SparkPrefixCacheProbePrompt(&cache,4u,tokens,65u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 63u);
		assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,64u,&lookup) == SPARK_STATUS_OK);
		assert(entries[0].reference_count == 1u && entries[0].token_count == 63u);
		assert(SparkPrefixCacheProbePrompt(&cache,4u,tokens,65u,&lookup) == SPARK_STATUS_OK);
		assert(lookup.matched_token_count == 64u);
		assert(SparkPrefixCacheReleaseSequence(&cache,1u) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheReleaseSequence(&cache,3u) == SPARK_STATUS_OK);
		assert(entries[0].reference_count == 0u && entries[1].reference_count == 0u);
	}

}

typedef struct SparkTestPrefixCacheTwin
{
	SparkPrefixCache cache;
	SparkPrefixCacheEntry entries[64];
	SparkPrefixCacheSequenceBinding bindings[128];
	uint32_t entry_heads[64];
	uint32_t lookup_heads[128];
	uint32_t sequence_heads[128];
} SparkTestPrefixCacheTwin;

static void SparkTestPrefixCacheTwinOpen(SparkTestPrefixCacheTwin *twin)
{
	SparkPrefixCacheConfiguration config = {0};
	memset(twin,0,sizeof(*twin));
	config.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	config.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	config.block_token_count = 16u;
	config.entry_count = config.logical_block_count = 64u;
	config.sequence_binding_count = 128u;
	config.entries = twin->entries;
	config.sequence_bindings = twin->bindings;
	config.entry_hash_bucket_count = 64u;
	config.binding_hash_bucket_count = 128u;
	config.entry_hash_bucket_heads = twin->entry_heads;
	config.binding_lookup_hash_bucket_heads = twin->lookup_heads;
	config.binding_sequence_hash_bucket_heads = twin->sequence_heads;
	assert(SparkPrefixCacheInitialize(&twin->cache,&config) == SPARK_STATUS_OK);
}

static void SparkTestPrefixCacheTwinsMatch(SparkTestPrefixCacheTwin *full,SparkTestPrefixCacheTwin *after)
{
	for (uint32_t index=0u; index<64u; index++)
	{
		full->entries[index].used_seconds = 0u;
		after->entries[index].used_seconds = 0u;
	}
	assert(memcmp(full->entries,after->entries,sizeof(full->entries)) == 0);
	assert(memcmp(full->bindings,after->bindings,sizeof(full->bindings)) == 0);
	assert(memcmp(full->entry_heads,after->entry_heads,sizeof(full->entry_heads)) == 0);
	assert(memcmp(full->lookup_heads,after->lookup_heads,sizeof(full->lookup_heads)) == 0);
	assert(memcmp(full->sequence_heads,after->sequence_heads,sizeof(full->sequence_heads)) == 0);
	assert(full->cache.tick == after->cache.tick && full->cache.operation_epoch == after->cache.operation_epoch);
}

static void SparkTestPrefixCacheCommitAfterMatchesFullCommit(void)
{
	static SparkTestPrefixCacheTwin full,after;
	static const uint32_t steps[] = {21u,40u,48u,77u,160u,161u,200u};
	SparkPrefixCacheLookup full_lookup,after_lookup;
	uint32_t tokens[256],other[256],committed = 0u,matched;
	for (uint32_t index=0u; index<256u; index++)
		tokens[index] = other[index] = 500u + index * 7u;
	other[90] += 1u;
	SparkTestPrefixCacheTwinOpen(&full);
	SparkTestPrefixCacheTwinOpen(&after);
	for (uint32_t step=0u; step<sizeof(steps) / sizeof(steps[0]); step++)
	{
		assert(SparkPrefixCacheCommitPrompt(&full.cache,1u,tokens,steps[step],&full_lookup) == SPARK_STATUS_OK);
		assert(SparkPrefixCacheCommitPromptAfter(&after.cache,1u,tokens,committed,steps[step],&after_lookup) == SPARK_STATUS_OK);
		assert(memcmp(&full_lookup,&after_lookup,sizeof(full_lookup)) == 0);
		committed = after_lookup.matched_token_count;
		SparkTestPrefixCacheTwinsMatch(&full,&after);
	}
	assert(SparkPrefixCacheLookupPrompt(&full.cache,2u,other,120u,&full_lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheLookupPrompt(&after.cache,2u,other,120u,&after_lookup) == SPARK_STATUS_OK);
	assert(memcmp(&full_lookup,&after_lookup,sizeof(full_lookup)) == 0);
	matched = after_lookup.matched_token_count;
	assert(matched == 80u);
	assert(SparkPrefixCacheCommitPrompt(&full.cache,2u,other,150u,&full_lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPromptAfter(&after.cache,2u,other,matched,150u,&after_lookup) == SPARK_STATUS_OK);
	assert(memcmp(&full_lookup,&after_lookup,sizeof(full_lookup)) == 0);
	SparkTestPrefixCacheTwinsMatch(&full,&after);
	assert(SparkPrefixCacheCommitPromptAfter(&after.cache,1u,other,80u,210u,&after_lookup) == SPARK_STATUS_SCHEMA_ERROR);
	assert(SparkPrefixCacheCommitPrompt(&full.cache,1u,other,210u,&full_lookup) == SPARK_STATUS_SCHEMA_ERROR);
	SparkTestPrefixCacheTwinsMatch(&full,&after);
}

static uint32_t SparkTestPrefixCacheValidEntries(const SparkPrefixCacheEntry *entries,uint32_t count)
{
	uint32_t index,valid = 0u;
	for (index=0u; index<count; index++)
		valid += (entries[index].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u ? 1u : 0u;
	return(valid);
}

static void SparkTestPrefixCacheTombstone(uint32_t hashed)
{
	SparkPrefixCache cache;
	SparkPrefixCacheConfiguration config = {0};
	SparkPrefixCacheEntry entries[8];
	SparkPrefixCacheSequenceBinding bindings[16];
	SparkPrefixCacheLookup lookup;
	uint32_t entry_heads[8],lookup_heads[16],sequence_heads[16],tokens[130],terminal,valid;
	config.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	config.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	config.block_token_count = 64u;
	config.entry_count = config.logical_block_count = 8u;
	config.sequence_binding_count = 16u;
	config.entries = entries;
	config.sequence_bindings = bindings;
	config.entry_hash_bucket_count = hashed != 0u ? 8u : 0u;
	config.binding_hash_bucket_count = hashed != 0u ? 16u : 0u;
	config.entry_hash_bucket_heads = hashed != 0u ? entry_heads : 0;
	config.binding_lookup_hash_bucket_heads = hashed != 0u ? lookup_heads : 0;
	config.binding_sequence_hash_bucket_heads = hashed != 0u ? sequence_heads : 0;
	assert(SparkPrefixCacheInitialize(&cache,&config) == SPARK_STATUS_OK);
	for (uint32_t i=0u; i<130u; i++)
		tokens[i] = 500u + i;
	assert(SparkPrefixCacheTombstonePrompt(&cache,tokens,128u) == SPARK_STATUS_NOT_FOUND);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,128u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheLookupPrompt(&cache,2u,tokens,129u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 128u);
	terminal = lookup.logical_block_index;
	assert(entries[terminal].reference_count == 2u);
	assert(SparkPrefixCacheTombstonePrompt(&cache,tokens,128u) == SPARK_STATUS_OK);
	assert((entries[terminal].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) != 0u && entries[terminal].reference_count == 2u);
	assert(SparkPrefixCacheProbePrompt(&cache,3u,tokens,129u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 64u);
	assert(SparkPrefixCacheTombstonePrompt(&cache,tokens,128u) == SPARK_STATUS_NOT_FOUND);
	valid = SparkTestPrefixCacheValidEntries(entries,8u);
	assert(SparkPrefixCacheReleaseSequence(&cache,2u) == SPARK_STATUS_OK);
	assert(SparkTestPrefixCacheValidEntries(entries,8u) == valid && entries[terminal].reference_count == 1u);
	assert(SparkPrefixCacheReleaseSequence(&cache,1u) == SPARK_STATUS_OK);
	assert(SparkTestPrefixCacheValidEntries(entries,8u) == valid - 1u);
	assert(SparkPrefixCacheCommitPrompt(&cache,4u,tokens,128u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheProbePrompt(&cache,5u,tokens,129u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 128u);
	assert(SparkPrefixCacheReleaseSequence(&cache,4u) == SPARK_STATUS_OK);
	valid = SparkTestPrefixCacheValidEntries(entries,8u);
	assert(SparkPrefixCacheTombstonePrompt(&cache,tokens,128u) == SPARK_STATUS_OK);
	assert(SparkTestPrefixCacheValidEntries(entries,8u) == valid - 1u);
	assert(SparkPrefixCacheProbePrompt(&cache,5u,tokens,129u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 64u);
	assert(SparkPrefixCacheCommitPrompt(&cache,6u,tokens + 64u,63u,&lookup) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheLookupPrompt(&cache,7u,tokens + 64u,64u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 63u);
	assert(SparkPrefixCacheTombstonePrompt(&cache,tokens + 64u,63u) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheProbePrompt(&cache,8u,tokens + 64u,64u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 0u);
	assert(SparkPrefixCacheCommitPrompt(&cache,7u,tokens + 64u,64u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 64u);
	assert(SparkPrefixCacheProbePrompt(&cache,8u,tokens + 64u,65u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == 64u);
	assert(SparkPrefixCacheTombstonePrompt(&cache,tokens,0u) == SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t sequence=1u; sequence<=8u; sequence++)
		assert(SparkPrefixCacheReleaseSequence(&cache,sequence) == SPARK_STATUS_OK);
	for (uint32_t i=0u; i<8u; i++)
		assert(entries[i].reference_count == 0u && ((entries[i].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_STALE) == 0u || (entries[i].flags & SPARK_PREFIX_CACHE_ENTRY_FLAG_VALID) == 0u));
}

typedef struct SparkTestKvPageFixture
{
	SparkTestKvFixture kv;
	SparkKvPageCache cache;
	SparkKvPageCacheEntry entries[SPARK_TEST_LOGICAL_BLOCK_COUNT];
	SparkKvPageCacheSequence sequences[4u];
	uint32_t hash_heads[SPARK_TEST_LOGICAL_BLOCK_COUNT];
	uint32_t entry_indices_by_logical_page[SPARK_TEST_LOGICAL_BLOCK_COUNT];
}
SparkTestKvPageFixture;

static void SparkTestKvIdentity(
	SparkModelDriverCacheIdentity *identity,
	uint8_t seed)
{
	uint32_t index;
	memset(identity,0,sizeof(*identity));
	for (index=0u; index<sizeof(identity->sha256); index++)
		identity->sha256[index] = (uint8_t)(seed + index);
}

static void SparkTestKvPageInitialize(SparkTestKvPageFixture *fixture)
{
	SparkKvPageCacheConfiguration configuration;
	SparkTestKvInitialize(&fixture->kv);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_CACHE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES;
	configuration.sequence_capacity = 4u;
	configuration.entry_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.hash_bucket_count = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.kv_cache_arena = &fixture->kv.arena;
	configuration.entries = fixture->entries;
	configuration.sequences = fixture->sequences;
	configuration.hash_bucket_heads = fixture->hash_heads;
	configuration.entry_indices_by_logical_page =
		fixture->entry_indices_by_logical_page;
	assert(SparkKvPageCacheInitialize(&fixture->cache,&configuration) ==
		SPARK_STATUS_OK);
}

static void SparkTestKvPageLane(
	SparkModelDriverCacheLane *lane,
	uint64_t sequence_id,
	uint32_t resident_slot,
	uint32_t position,
	uint32_t context)
{
	memset(lane,0,sizeof(*lane));
	lane->sequence_id = sequence_id;
	lane->request_generation = 1u;
	lane->step_generation = 1u;
	lane->resident_sequence_slot = resident_slot;
	lane->sequence_position = position;
	lane->context_token_count = context;
}

static void SparkTestKvPagePublish(
	SparkModelDriverCacheLane *lane,
	uint32_t token_count,
	uint8_t seed)
{
	lane->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	lane->publish_token_count = token_count;
	SparkTestKvIdentity(&lane->publish_identity,seed);
}

static void SparkTestKvPagePrefix(
	SparkModelDriverCacheLane *lane,
	uint32_t token_count,
	uint8_t seed)
{
	lane->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	lane->prefix_token_count = token_count;
	SparkTestKvIdentity(&lane->prefix_identity,seed);
}

static uint32_t SparkTestKvPageBegin(
	SparkTestKvPageFixture *fixture,
	const SparkModelDriverCacheLane *lane)
{
	uint32_t logical_page;
	assert(SparkKvPageCacheBeginLane(&fixture->cache,lane,&logical_page) ==
		SPARK_STATUS_OK);
	return(logical_page);
}

static int32_t SparkTestKvPagePinnedTransaction(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t logical[4],physical[4],count,mutations,prefix,mutable_page;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,71u);
	if ( SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) != SPARK_STATUS_OK || count != 1u )
		return(-16);
	prefix = logical[0];
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) != SPARK_STATUS_OK || SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) != SPARK_STATUS_OK )
		return(-17);
	SparkTestKvPageLane(&lane,2u,1u,4u,5u);
	SparkTestKvPagePrefix(&lane,4u,71u);
	if ( SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,1u,&count,&mutations) != SPARK_STATUS_CAPACITY_EXCEEDED )
		return(-18);
	if ( count != 0u || mutations != 0u || fixture.cache.sequences[1].sequence_id != 0u || fixture.kv.blocks[prefix].residency_reference_count != 0u )
		return(-19);
	if ( SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) != SPARK_STATUS_OK || count != 2u || logical[0] != prefix || logical[1] == prefix )
		return(-20);
	mutable_page = logical[1];
	if ( fixture.kv.blocks[prefix].residency_reference_count != 1u || fixture.kv.blocks[mutable_page].residency_reference_count != 1u || physical[0] == physical[1] )
		return(-21);
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) != SPARK_STATUS_OK || SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,mutations) != SPARK_STATUS_OK )
		return(-22);
	if ( fixture.cache.sequences[1].sequence_id != 0u || fixture.kv.blocks[prefix].residency_reference_count != 0u || (fixture.kv.blocks[mutable_page].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) != 0u )
		return(-23);
	SparkTestKvPageLane(&lane,3u,2u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,71u);
	if ( SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) != SPARK_STATUS_OK )
		return(-24);
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) != SPARK_STATUS_OK || SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_OK || fixture.cache.deduplicated_page_count != 1u )
		return(-25);
	return(0);
}

typedef struct SparkTestKvTransactions
{
	SparkTestKvPageFixture pages;
	SparkKvLaneTransaction owners[4];
	uint32_t logical[16],physical[16];
	SparkKvLaneTransactions transactions;
	SparkModelDriverCacheLane lanes[3];
	SparkModelDriverAdmissionRequest request;
} SparkTestKvTransactions;

static void SparkTestKvTransactionsInitialize(SparkTestKvTransactions *fixture,uint32_t count)
{
	uint32_t index;
	memset(fixture,0,sizeof(*fixture));
	SparkTestKvPageInitialize(&fixture->pages);
	fixture->transactions.cache = &fixture->pages.cache;
	fixture->transactions.lanes = fixture->owners;
	fixture->transactions.logical_pages = fixture->logical;
	fixture->transactions.physical_pages = fixture->physical;
	fixture->transactions.page_capacity = 4u;
	for (index=0u; index<count; index++)
		SparkTestKvPageLane(&fixture->lanes[index],index + 1u,index,0u,1u);
	fixture->request.descriptor_bytes = sizeof(fixture->request);
	fixture->request.program_id = 1u;
	fixture->request.request_id = 1u;
	fixture->request.submission_id = 1u;
	fixture->request.control_generation = 2u;
	fixture->request.transaction_id = 3u;
	fixture->request.request_generation = 4u;
	fixture->request.step_generation = 5u;
	fixture->request.active_slot_count = count;
	fixture->request.new_token_count = count;
	fixture->request.cache_lane_count = count;
	fixture->request.cache_lanes = fixture->lanes;
	fixture->request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
}

static SparkModelDriverFrame SparkTestKvTransactionFrame(const SparkModelDriverAdmissionRequest *request)
{
	SparkModelDriverFrame frame = {0};
	frame.program_id = request->program_id;
	frame.request_id = request->request_id;
	frame.active_slot_count = request->active_slot_count;
	frame.new_token_count = request->new_token_count;
	frame.cache_lane_count = request->cache_lane_count;
	frame.cache_lanes = request->cache_lanes;
	frame.driver_dispatch_generation = request->control_generation;
	frame.driver_dispatch_cookie0 = request->transaction_id;
	frame.driver_dispatch_cookie1 = request->submission_id;
	frame.flags = SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	return(frame);
}

static int32_t SparkTestKvTransactionsRollbackBatch(void)
{
	SparkTestKvTransactions fixture;
	uint32_t index;
	SparkTestKvTransactionsInitialize(&fixture,3u);
	fixture.lanes[2].resident_sequence_slot = 1u;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_INVALID_ARGUMENT )
		return(-26);
	fixture.lanes[2].resident_sequence_slot = 2u;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_CAPACITY_EXCEEDED )
		return(-27);
	for (index=0u; index<3u; index++)
		if ( fixture.owners[index].phase != SPARK_KV_LANE_TRANSACTION_EMPTY || fixture.pages.cache.sequences[index].sequence_id != 0u )
			return(-28);
	for (index=0u; index<SPARK_TEST_LOGICAL_BLOCK_COUNT; index++)
		if ( fixture.pages.kv.blocks[index].residency_reference_count != 0u )
			return(-29);
	return(0);
}

static int32_t SparkTestKvTransactionsRejectStaleAndInFlight(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverFrame frame;
	SparkTestKvTransactionsInitialize(&fixture,2u);
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK || SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK )
		return(-30);
	fixture.request.transaction_id++;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_VALIDATION_FAILED || fixture.owners[0].request.transaction_id != 3u )
		return(-31);
	fixture.request.transaction_id--;
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK )
		return(-32);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT;
	fixture.request.step_generation++;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_VALIDATION_FAILED )
		return(-33);
	fixture.request.step_generation--;
	frame = SparkTestKvTransactionFrame(&fixture.request);
	frame.driver_dispatch_cookie0++;
	if ( SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) != SPARK_STATUS_VALIDATION_FAILED )
		return(-34);
	frame.driver_dispatch_cookie0--;
	if ( SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) != SPARK_STATUS_OK || SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_BUSY )
		return(-35);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_BUSY )
		return(-36);
	if ( SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u},1u,SPARK_STATUS_OK,0u) != SPARK_STATUS_INVALID_ARGUMENT )
		return(-37);
	if ( SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u,1u},2u,SPARK_STATUS_OK,0u) != SPARK_STATUS_OK || fixture.pages.cache.sequences[0].next_token_position != 1u || fixture.pages.cache.sequences[1].next_token_position != 1u )
		return(-38);
	fixture.request.cache_lane_count = 1u;
	fixture.request.active_slot_count = 1u;
	fixture.request.new_token_count = 1u;
	fixture.request.step_generation++;
	fixture.lanes[0].sequence_position = 1u;
	fixture.lanes[0].context_token_count = 2u;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK || fixture.owners[0].mutation_flags != 0u )
		return(-39);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK )
		return(-40);
	frame = SparkTestKvTransactionFrame(&fixture.request);
	if ( SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) != SPARK_STATUS_OK || SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u},1u,SPARK_STATUS_IO_ERROR,0u) != SPARK_STATUS_IO_ERROR || fixture.pages.cache.sequences[0].sequence_id != 0u )
		return(-41);
	return(0);
}

static int32_t SparkTestKvTransactionsPartialCompletionFailure(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverFrame frame;
	SparkTestKvTransactionsInitialize(&fixture,2u);
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK )
		return(-42);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	if ( SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) != SPARK_STATUS_OK )
		return(-43);
	frame = SparkTestKvTransactionFrame(&fixture.request);
	if ( SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) != SPARK_STATUS_OK )
		return(-44);
	fixture.pages.cache.sequences[1].next_token_position++;
	if ( SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u,1u},2u,SPARK_STATUS_OK,0u) != SPARK_STATUS_INVALID_ARGUMENT )
		return(-45);
	if ( fixture.pages.cache.sequences[0].sequence_id != 0u || fixture.pages.cache.sequences[1].sequence_id != 0u || fixture.owners[0].phase != SPARK_KV_LANE_TRANSACTION_EMPTY || fixture.owners[1].phase != SPARK_KV_LANE_TRANSACTION_EMPTY )
		return(-46);
	return(0);
}

static int32_t SparkTestKvTransactionsChunk(SparkTestKvTransactions *fixture,uint32_t position,uint32_t context,uint32_t prompt,uint32_t step)
{
	SparkModelDriverFrame frame;
	SparkStatus status;
	SparkTestKvPageLane(&fixture->lanes[0],1u,0u,position,context);
	if ( context % SPARK_TEST_BLOCK_TOKENS == 0u || context == prompt )
		SparkTestKvPagePublish(&fixture->lanes[0],context,(uint8_t)(90u + context));
	fixture->request.submission_id = step;
	fixture->request.transaction_id = step;
	fixture->request.step_generation = step;
	fixture->request.sequence_position = position;
	fixture->request.new_token_count = context - position;
	fixture->request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_PREFILL;
	fixture->request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	status = SparkKvLaneTransactionsAdmit(&fixture->transactions,&fixture->request);
	if ( status != SPARK_STATUS_OK )
		return(-(int32_t)(100u + status));
	fixture->request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	status = SparkKvLaneTransactionsAdmit(&fixture->transactions,&fixture->request);
	if ( status != SPARK_STATUS_OK )
		return(-(int32_t)(200u + status));
	frame = SparkTestKvTransactionFrame(&fixture->request);
	frame.sequence_position = position;
	frame.flags |= SPARK_MODEL_DRIVER_FRAME_FLAG_PREFILL;
	status = SparkKvLaneTransactionsClaim(&fixture->transactions,&frame);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvLaneTransactionsFinish(&fixture->transactions,(uint32_t[]){0u},1u,SPARK_STATUS_OK,0u);
	if ( status != SPARK_STATUS_OK || fixture->pages.cache.sequences[0].next_token_position != context )
		return(-(int32_t)(300u + status));
	return(0);
}

static int32_t SparkTestKvTransactionsChunkedPrefill(uint32_t chunk)
{
	SparkTestKvTransactions fixture;
	uint32_t position,context,step;
	int32_t status;
	SparkTestKvTransactionsInitialize(&fixture,1u);
	status = 0;
	for (position=0u,step=1u; position<7u && status==0; position=context,step++)
	{
		context = position + chunk - position % chunk;
		if ( context > 7u )
			context = 7u;
		status = SparkTestKvTransactionsChunk(&fixture,position,context,7u,step);
	}
	return(status);
}

static void SparkTestKvPageCacheVerifyLane(SparkTestKvPageFixture *fixture,SparkModelDriverCacheLane *lane,uint32_t position,uint32_t context,
	SparkModelDriverCacheIdentity *identities,uint32_t identity_count)
{
	SparkTestKvPageLane(lane,1u,0u,position,context);
	lane->flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
	lane->block_identities = identity_count != 0u ? identities : 0;
	lane->block_identity_count = identity_count;
	(void)SparkTestKvPageBegin(fixture,lane);
}

static void SparkTestKvPageCacheVerifyCommitsKept(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	SparkModelDriverCacheIdentity identities[2];
	uint32_t again;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,1u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvIdentity(&identities[0],51u);
	SparkTestKvIdentity(&identities[1],52u);
	SparkTestKvPageLane(&lane,1u,0u,1u,7u);
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&again) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.block_identities = identities;
	lane.block_identity_count = 2u;
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&again) == SPARK_STATUS_INVALID_ARGUMENT);
	SparkTestKvPageCacheVerifyLane(&fixture,&lane,1u,7u,identities,1u);
	assert(fixture.cache.sequences[0].mutable_page_count == 2u);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvPageCacheCompleteVerifyLane(&fixture.cache,&lane,8u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvPageCacheCompleteVerifyLane(&fixture.cache,&lane,1u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvPageCacheCompleteVerifyLane(&fixture.cache,&lane,5u) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0].next_token_position == 5u && fixture.cache.sequences[0].mutable_page_count == 1u &&
		fixture.cache.sequences[0].mutable_first_token_index == 4u);
	assert(SparkKvPageCachePrefixReady(&fixture.cache,&identities[0],4u) == 1u);
	SparkTestKvPageLane(&lane,1u,0u,4u,5u);
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&again) == SPARK_STATUS_INVALID_ARGUMENT);
	SparkTestKvPageLane(&lane,1u,0u,6u,7u);
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&again) == SPARK_STATUS_INVALID_ARGUMENT);
	SparkTestKvIdentity(&identities[0],52u);
	SparkTestKvPageCacheVerifyLane(&fixture,&lane,5u,8u,identities,1u);
	assert(SparkKvPageCacheCompleteVerifyLane(&fixture.cache,&lane,8u) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0].next_token_position == 8u && fixture.cache.sequences[0].mutable_page_count == 0u &&
		fixture.cache.sequences[0].mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK);
	assert(SparkKvPageCachePrefixReady(&fixture.cache,&identities[0],8u) == 1u);
	SparkTestKvIdentity(&identities[0],53u);
	SparkTestKvPageCacheVerifyLane(&fixture,&lane,8u,13u,identities,1u);
	assert(fixture.cache.sequences[0].mutable_page_count == 2u);
	assert(SparkKvPageCacheCompleteVerifyLane(&fixture.cache,&lane,11u) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0].next_token_position == 11u && fixture.cache.sequences[0].mutable_page_count == 1u &&
		fixture.cache.sequences[0].mutable_first_token_index == 8u);
	assert(SparkKvPageCachePrefixReady(&fixture.cache,&identities[0],12u) == 0u);
	SparkTestKvPageLane(&lane,1u,0u,11u,12u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0].next_token_position == 12u);
	printf("verify commits kept: kept blocks seal under the drafts' identities, rejected rows never reach an identity, the lane resumes exactly at the kept length: ok\n");
}

static void SparkTestKvPageCachePublishAfterAlignedVerify(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	SparkModelDriverCacheIdentity identities[2];
	uint64_t published,deduplicated;
	uint32_t terminal;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,1u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvIdentity(&identities[0],61u);
	SparkTestKvIdentity(&identities[1],62u);
	SparkTestKvPageCacheVerifyLane(&fixture,&lane,1u,8u,identities,2u);
	assert(SparkKvPageCacheCompleteVerifyLane(&fixture.cache,&lane,8u) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0].next_token_position == 8u && fixture.cache.sequences[0].mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK);
	terminal = fixture.cache.sequences[0].terminal_entry_index;
	published = fixture.cache.published_page_count;
	deduplicated = fixture.cache.deduplicated_page_count;
	assert(terminal != SPARK_KV_PAGE_CACHE_NO_INDEX && fixture.cache.entries[terminal].token_count == 8u);
	SparkTestKvPageLane(&lane,1u,0u,8u,8u);
	SparkTestKvPagePublish(&lane,8u,63u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkKvPageCachePrefixReady(&fixture.cache,&lane.publish_identity,8u) == 0u);
	SparkTestKvPagePublish(&lane,8u,62u);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0].terminal_entry_index == terminal && fixture.cache.sequences[0].next_token_position == 8u &&
		fixture.cache.sequences[0].mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK);
	assert(fixture.cache.published_page_count == published && fixture.cache.deduplicated_page_count == deduplicated &&
		fixture.cache.entries[terminal].reference_count == 1u && (fixture.cache.entries[terminal].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) == 0u);
	assert(SparkKvPageCachePrefixReady(&fixture.cache,&identities[1],8u) == 1u && SparkKvPageCachePrefixReady(&fixture.cache,&identities[0],4u) == 1u);
	SparkTestKvPageLane(&lane,1u,0u,8u,9u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK && fixture.cache.sequences[0].next_token_position == 9u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	assert(SparkKvPageCachePrefixReady(&fixture.cache,&identities[1],8u) == 1u);
	printf("publish after aligned verify: a reply whose verify sealed its last block publishes that prefix as already done, keeps it ready and resumes decoding; a publish under another identity still fails: ok\n");
}

static void SparkTestKvPageCachePublishesPartialPrefix(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t page,logical[4],count;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,3u);
	SparkTestKvPagePublish(&lane,3u,81u);
	page = SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,1u,logical,4u,&count) == SPARK_STATUS_OK);
	assert(count == 1u && logical[0] == page);
	SparkTestKvPageLane(&lane,2u,1u,3u,4u);
	SparkTestKvPagePrefix(&lane,3u,81u);
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&page) == SPARK_STATUS_UNSUPPORTED);
	assert(fixture.sequences[1].sequence_id == 0u);
}

typedef struct SparkTestKvCowCopy
{
	uint32_t calls,fail_call;
} SparkTestKvCowCopy;

static SparkStatus SparkTestKvCowTransfer(void *context,uint32_t direction,uintptr_t device,void *host,uint64_t bytes)
{
	SparkTestKvCowCopy *copy = context;
	copy->calls++;
	if ( copy->calls == copy->fail_call )
		return(SPARK_STATUS_IO_ERROR);
	if ( direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
		memcpy(host,(void *)device,(size_t)bytes);
	else
		memcpy((void *)device,host,(size_t)bytes);
	return(SPARK_STATUS_OK);
}

static void SparkTestKvPageCachePartialBranches(uint32_t prefix)
{
	SparkTestKvPageFixture fixture;
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration store_config = {0};
	SparkKvCacheConfiguration arena_config = {0};
	SparkTestKvCowCopy copy = {0};
	SparkTestKvDeviceCopy device_copy;
	SparkTestKvTransactions transaction_fixture;
	SparkModelDriverFrame frame;
	SparkModelDriverCacheLane lane;
	SparkKvCacheBlockView source_view,branch_view[2];
	uint8_t device[4u * SPARK_TEST_BLOCK_BYTES],staging[SPARK_TEST_BLOCK_BYTES],original[SPARK_TEST_BLOCK_BYTES];
	uint32_t residents[4],logical[4],physical[4],source[2],branches[2],count,mutations,index,branch,source_count;
	uint32_t allocated,pinned,root = SPARK_KV_CACHE_NO_BLOCK;
	char path[] = "/tmp/sparkpipe-kv-cow-XXXXXX";
	int descriptor = mkstemp(path);
	assert(descriptor >= 0 && close(descriptor) == 0 && unlink(path) == 0);
	memset(device,0,sizeof(device));
	store_config.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	store_config.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	store_config.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	store_config.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	store_config.transfer_capacity = 1u;
	store_config.page_bytes = store_config.staging_bytes = SPARK_TEST_BLOCK_BYTES;
	store_config.maximum_backing_bytes = SPARK_TEST_LOGICAL_BLOCK_COUNT * SPARK_TEST_BLOCK_BYTES;
	store_config.backing_path = path;
	store_config.staging_address = staging;
	store_config.copy_function = SparkTestKvCowTransfer;
	store_config.copy_context = &copy;
	assert(SparkKvPageStoreInitialize(&store,&store_config) == SPARK_STATUS_OK);
	SparkTestKvPageInitialize(&fixture);
	arena_config.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena_config.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	arena_config.logical_block_count = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	arena_config.block_token_count = SPARK_TEST_BLOCK_TOKENS;
	arena_config.resident_block_capacity = 4u;
	arena_config.layer_count = arena_config.kv_head_count = arena_config.bytes_per_scalar = 1u;
	arena_config.head_dim = 8u;
	arena_config.key_block_stride_bytes = SPARK_TEST_BLOCK_BYTES;
	arena_config.key_device_base = device;
	arena_config.blocks = fixture.kv.blocks;
	arena_config.resident_slot_logical_block_indices = residents;
	arena_config.evict_function = SparkKvPageStoreWriteback;
	arena_config.evict_context = &store;
	assert(SparkKvCacheArenaInitialize(&fixture.kv.arena,&arena_config) == SPARK_STATUS_OK);
	fixture.cache.page_store = &store;
	SparkTestKvAttachDeviceCopy(&fixture.cache,&device_copy,&fixture.kv.arena);
	if ( prefix > 4u )
	{
		SparkTestKvPageLane(&lane,1u,0u,0u,4u);
		SparkTestKvPagePublish(&lane,4u,80u);
		root = SparkTestKvPageBegin(&fixture,&lane);
		assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	}
	SparkTestKvPageLane(&lane,1u,0u,prefix > 4u ? 4u : 0u,prefix);
	SparkTestKvPagePublish(&lane,prefix,81u);
	source[0] = SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvCacheArenaResolveBlock(&fixture.kv.arena,source[0],&source_view) == SPARK_STATUS_OK);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		original[index] = (uint8_t)(31u + index + prefix);
	memcpy((void *)source_view.key_device_address,original,sizeof(original));
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,1u,source,2u,&source_count) == SPARK_STATUS_OK);
	assert(source_count == (prefix + 3u) / 4u);
	if ( source_count == 2u )
		assert(source[0] == root);
	assert(SparkKvCacheArenaPinResidentTable(&fixture.kv.arena,source,source_count,physical) == SPARK_STATUS_OK);
	for (branch=0u; branch<2u; branch++)
	{
		SparkTestKvPageLane(&lane,branch + 2u,branch + 1u,prefix,prefix + 1u);
		SparkTestKvPagePrefix(&lane,prefix,81u);
		SparkTestKvPagePublish(&lane,prefix + 1u,(uint8_t)(82u + branch));
		assert(SparkKvPageCacheGetLaneMutablePageDemand(&fixture.cache,&lane,&count) == SPARK_STATUS_OK && count == 1u);
		pinned = fixture.kv.blocks[source[source_count - 1u]].residency_reference_count;
		assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_OK);
		assert(count == source_count && logical[count - 1u] != source[source_count - 1u]);
		branches[branch] = logical[count - 1u];
		assert(branch == 0u || branches[0] != branches[1]);
		assert(SparkKvCacheArenaResolveBlock(&fixture.kv.arena,branches[branch],&branch_view[branch]) == SPARK_STATUS_OK);
		assert(branch_view[branch].key_device_address != source_view.key_device_address);
		assert(memcmp((void *)branch_view[branch].key_device_address,original,sizeof(original)) != 0);
		assert(fixture.kv.blocks[source[source_count - 1u]].residency_reference_count == pinned + 1u);
		SparkTestKvDeviceCopyComplete(&device_copy);
		assert(memcmp((void *)branch_view[branch].key_device_address,original,sizeof(original)) == 0);
		assert(SparkTestKvDeviceCopyRetire(&device_copy,0u) == SPARK_STATUS_OK);
		assert(fixture.kv.blocks[source[source_count - 1u]].residency_reference_count == pinned);
		memset((uint8_t *)branch_view[branch].key_device_address + (prefix % 4u) * 8u,(int)(201u + branch),8u);
		assert(memcmp((void *)source_view.key_device_address,original,sizeof(original)) == 0);
		assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) == SPARK_STATUS_OK);
		assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
		assert(SparkKvCacheArenaPinResidentTable(&fixture.kv.arena,branches + branch,1u,physical) == SPARK_STATUS_OK);
		assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,branch + 1u,branch + 2u,logical,4u,&count) == SPARK_STATUS_OK);
		assert(count == source_count && logical[count - 1u] == branches[branch]);
		if ( count == 2u )
			assert(logical[0] == root);
	}
	assert(memcmp((void *)branch_view[0].key_device_address,(void *)branch_view[1].key_device_address,sizeof(original)) != 0);
	assert(memcmp((void *)source_view.key_device_address,original,sizeof(original)) == 0);
	SparkTestKvPageLane(&lane,4u,3u,prefix,prefix + 1u);
	SparkTestKvPagePrefix(&lane,prefix,81u);
	if ( source_count == 2u )
	{
		assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_CAPACITY_EXCEEDED);
		assert(count == 0u && mutations == 0u && fixture.sequences[3].sequence_id == 0u);
	}
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,branches,2u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,2u,3u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheEvictUnused(&fixture.cache) == SPARK_STATUS_OK);
	SparkTestKvPagePublish(&lane,prefix + 1u,82u);
	assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_OK);
	SparkTestKvDeviceCopySettle(&device_copy);
	assert(SparkKvCacheArenaResolveBlock(&fixture.kv.arena,logical[count - 1u],&branch_view[1]) == SPARK_STATUS_OK);
	memcpy((void *)branch_view[1].key_device_address,(void *)branch_view[0].key_device_address,sizeof(original));
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(fixture.cache.deduplicated_page_count == 1u);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,3u,4u,logical,4u,&count) == SPARK_STATUS_OK);
	assert(logical[count - 1u] == branches[0] && count == source_count);
	assert(fixture.entries[fixture.entry_indices_by_logical_page[branches[0]]].reference_count == 2u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,3u,4u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,1u,2u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheEvictUnused(&fixture.cache) == SPARK_STATUS_OK);
	allocated = fixture.kv.arena.resident_block_count;
	pinned = fixture.kv.blocks[source[source_count - 1u]].residency_reference_count;
	device_copy.fail_next = 1u;
	assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_IO_ERROR);
	assert(device_copy.fail_next == 0u);
	assert(count == 0u && mutations == 0u && fixture.sequences[3].sequence_id == 0u);
	assert(fixture.kv.arena.resident_block_count == allocated);
	assert(fixture.kv.blocks[source[source_count - 1u]].residency_reference_count == pinned);
	assert(memcmp((void *)source_view.key_device_address,original,sizeof(original)) == 0);
	assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,mutations) == SPARK_STATUS_OK);
	SparkTestKvDeviceCopySettle(&device_copy);
	assert(fixture.sequences[3].sequence_id == 0u && fixture.kv.arena.resident_block_count == allocated);
	assert(memcmp((void *)source_view.key_device_address,original,sizeof(original)) == 0);
	SparkTestKvPageLane(&lane,1u,0u,prefix,prefix + 1u);
	assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_OK);
	assert(mutations == SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,mutations) == SPARK_STATUS_OK);
	SparkTestKvDeviceCopySettle(&device_copy);
	assert(fixture.kv.arena.resident_block_count == allocated);
	assert(fixture.sequences[0].sequence_id == 1u && fixture.sequences[0].next_token_position == prefix);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,1u,logical,4u,&count) == SPARK_STATUS_OK);
	assert(count == source_count && memcmp(logical,source,count * sizeof(source[0])) == 0);
	SparkTestKvTransactionsInitialize(&transaction_fixture,1u);
	transaction_fixture.transactions.cache = &fixture.cache;
	transaction_fixture.lanes[0] = lane;
	assert(SparkKvLaneTransactionsAdmit(&transaction_fixture.transactions,&transaction_fixture.request) == SPARK_STATUS_OK);
	transaction_fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkKvLaneTransactionsAdmit(&transaction_fixture.transactions,&transaction_fixture.request) == SPARK_STATUS_OK);
	frame = SparkTestKvTransactionFrame(&transaction_fixture.request);
	assert(SparkKvLaneTransactionsClaim(&transaction_fixture.transactions,&frame) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsFinish(&transaction_fixture.transactions,(uint32_t[]){0u},1u,SPARK_STATUS_IO_ERROR,0u) == SPARK_STATUS_IO_ERROR);
	SparkTestKvDeviceCopySettle(&device_copy);
	assert(fixture.sequences[0].sequence_id == 0u && fixture.kv.arena.resident_block_count == allocated);
	assert(fixture.kv.blocks[source[source_count - 1u]].residency_reference_count == pinned);
	assert(memcmp((void *)source_view.key_device_address,original,sizeof(original)) == 0);
	SparkTestKvPageLane(&lane,5u,0u,prefix,prefix);
	SparkTestKvPagePrefix(&lane,prefix,81u);
	assert(SparkKvPageCachePrepareLane(&fixture.cache,&lane,logical,4u,&count) == SPARK_STATUS_OK);
	assert(count == source_count && memcmp(logical,source,count * sizeof(source[0])) == 0);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,source,source_count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
}

static void SparkTestKvPageCacheSharesImmutableChains(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t pages[4u],count,page0,page1;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,11u);
	assert(SparkKvPageCachePrepareLane(&fixture.cache,&lane,pages,4u,&count) ==
		SPARK_STATUS_OK && count == 0u);
	page0 = SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,1u,0u,4u,5u);
	assert(SparkKvPageCachePrepareLane(&fixture.cache,&lane,pages,4u,&count) ==
		SPARK_STATUS_OK && count == 1u && pages[0u] == page0);
	page1 = SparkTestKvPageBegin(&fixture,&lane);
	assert(page1 != page0);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,1u,0u,5u,8u);
	SparkTestKvPagePublish(&lane,8u,22u);
	assert(SparkTestKvPageBegin(&fixture,&lane) == page1);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,2u,1u,8u,9u);
	SparkTestKvPagePrefix(&lane,8u,22u);
	assert(SparkKvPageCachePrepareLane(&fixture.cache,&lane,pages,4u,&count) ==
		SPARK_STATUS_OK && count == 2u && pages[0u] == page0 && pages[1u] == page1);
	assert(SparkTestKvPageBegin(&fixture,&lane) != SPARK_KV_CACHE_NO_BLOCK);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,1u,2u,pages,4u,&count) ==
		SPARK_STATUS_OK && count == 3u);
}

static void SparkTestKvPageCacheDeduplicatesAndRequiresRelease(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane,other;
	uint32_t pages[4u],count,page0;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,33u);
	page0 = SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,2u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,33u);
	assert(SparkTestKvPageBegin(&fixture,&lane) != page0);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(fixture.cache.deduplicated_page_count == 1u);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,2u,pages,4u,&count) ==
		SPARK_STATUS_OK && count == 1u && pages[0u] == page0);
	SparkTestKvPageLane(&other,3u,0u,0u,1u);
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&other,&count) ==
		SPARK_STATUS_BUSY);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,2u) == SPARK_STATUS_OK);
	assert(SparkTestKvPageBegin(&fixture,&other) != SPARK_KV_CACHE_NO_BLOCK);
}

static void SparkTestKvPageCacheRejectsMissingPrefix(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t pages[2u],count;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,7u,0u,4u,5u);
	SparkTestKvPagePrefix(&lane,4u,99u);
	assert(SparkKvPageCachePrepareLane(&fixture.cache,&lane,pages,2u,&count) ==
		SPARK_STATUS_NOT_FOUND);
}

static void SparkTestKvPageCacheNonMutatingResolutionAndDemand(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t count,demand,mutable_page,pages[4u];
	uint64_t epoch,hit_count,miss_count;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,1u);
	epoch = fixture.cache.epoch;
	hit_count = fixture.cache.prefix_hit_count;
	miss_count = fixture.cache.prefix_miss_count;
	assert(SparkKvPageCacheResolveLanePages(&fixture.cache,&lane,pages,4u,
		&count) == SPARK_STATUS_OK);
	assert(count == 0u);
	assert(SparkKvPageCacheGetLaneMutablePageDemand(&fixture.cache,&lane,
		&demand) == SPARK_STATUS_OK);
	assert(demand == 1u);
	assert(fixture.cache.epoch == epoch);
	assert(fixture.cache.prefix_hit_count == hit_count);
	assert(fixture.cache.prefix_miss_count == miss_count);
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&mutable_page) ==
		SPARK_STATUS_OK);
	assert(SparkKvPageCacheGetLaneMutablePageDemand(&fixture.cache,&lane,
		&demand) == SPARK_STATUS_OK);
	assert(demand == 0u);
	assert(SparkKvPageCacheResolveLanePages(&fixture.cache,&lane,pages,4u,
		&count) == SPARK_STATUS_OK);
	assert(count == 1u && pages[0u] == mutable_page);
	SparkTestKvPageLane(&lane,2u,1u,4u,5u);
	SparkTestKvPagePrefix(&lane,4u,99u);
	epoch = fixture.cache.epoch;
	miss_count = fixture.cache.prefix_miss_count;
	assert(SparkKvPageCacheResolveLanePages(&fixture.cache,&lane,pages,4u,
		&count) == SPARK_STATUS_NOT_FOUND);
	assert(fixture.cache.epoch == epoch);
	assert(fixture.cache.prefix_miss_count == miss_count);
}

static void SparkTestKvPageCachePrefetchAndBeginAreTransactional(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t pages[4u],count,mutable_page,mutation_flags,published_page;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,71u);
	published_page = SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) ==
		SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,1u,0u,4u,5u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,
		&mutable_page,&mutation_flags) == SPARK_STATUS_OK);
	assert(mutable_page != published_page);
	assert(mutation_flags ==
		SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE);
	assert(SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,
		mutation_flags) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,1u,pages,4u,
		&count) == SPARK_STATUS_OK);
	assert(count == 1u && pages[0u] == published_page);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) ==
		SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,2u,1u,4u,5u);
	SparkTestKvPagePrefix(&lane,4u,71u);
	assert(SparkKvPageCachePrepareLane(&fixture.cache,&lane,pages,4u,&count) ==
		SPARK_STATUS_OK);
	assert(count == 1u && pages[0u] == published_page);
	assert(fixture.cache.sequences[1u].sequence_id == 0u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,
		&mutable_page,&mutation_flags) == SPARK_STATUS_OK);
	assert(mutation_flags ==
		(SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE |
		 SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE));
	assert(SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,
		mutation_flags) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[1u].sequence_id == 0u);
	assert(fixture.cache.sequences[1u].mutable_logical_page_index ==
		SPARK_KV_CACHE_NO_BLOCK);
}

static void SparkTestKvPageCacheMultiBlockSpan(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	const SparkKvPageCacheEntry *entries;
	SparkKvPageCacheSequence *sequence;
	uint32_t pages[8u],count,first_page,mutation_flags,demand,terminal,parent;
	SparkTestKvPageInitialize(&fixture);
	entries = fixture.cache.entries;
	sequence = &fixture.cache.sequences[0u];
	SparkTestKvPageLane(&lane,1u,0u,0u,6u);
	assert(SparkKvPageCacheGetLaneMutablePageDemand(&fixture.cache,&lane,&demand) == SPARK_STATUS_OK && demand == 2u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&first_page,&mutation_flags) == SPARK_STATUS_OK);
	assert(mutation_flags == (SPARK_KV_PAGE_CACHE_MUTATION_BOUND_SEQUENCE | SPARK_KV_PAGE_CACHE_MUTATION_ALLOCATED_MUTABLE));
	assert(sequence->mutable_page_count == 2u && sequence->mutable_logical_page_index == first_page);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,1u,pages,8u,&count) == SPARK_STATUS_OK && count == 2u && pages[0u] == first_page);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	terminal = sequence->terminal_entry_index;
	assert(terminal != SPARK_KV_PAGE_CACHE_NO_INDEX && entries[terminal].token_count == 4u && entries[terminal].logical_page_index == first_page);
	assert((entries[terminal].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) != 0u && entries[terminal].parent_entry_index == SPARK_KV_PAGE_CACHE_NO_INDEX);
	assert(sequence->mutable_page_count == 1u && sequence->mutable_first_token_index == 4u);
	SparkTestKvPageLane(&lane,1u,0u,6u,12u);
	SparkTestKvPagePublish(&lane,12u,91u);
	assert(SparkKvPageCacheGetLaneMutablePageDemand(&fixture.cache,&lane,&demand) == SPARK_STATUS_OK && demand == 1u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&first_page,&mutation_flags) == SPARK_STATUS_OK);
	assert(mutation_flags == SPARK_KV_PAGE_CACHE_MUTATION_EXTENDED_MUTABLE && sequence->mutable_page_count == 2u);
	assert(SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,mutation_flags) == SPARK_STATUS_OK);
	assert(sequence->mutable_page_count == 1u && sequence->mutable_first_token_index == 4u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&first_page,&mutation_flags) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	terminal = sequence->terminal_entry_index;
	assert(entries[terminal].token_count == 12u && (entries[terminal].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) == 0u);
	parent = entries[terminal].parent_entry_index;
	assert(entries[parent].token_count == 8u && (entries[parent].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) != 0u);
	assert(sequence->mutable_page_count == 0u && sequence->mutable_logical_page_index == SPARK_KV_CACHE_NO_BLOCK);
	assert(SparkKvPageCacheBuildLaneTable(&fixture.cache,0u,1u,pages,8u,&count) == SPARK_STATUS_OK && count == 3u);
	SparkTestKvPageLane(&lane,2u,1u,0u,12u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&first_page,&mutation_flags) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(fixture.cache.sequences[1u].sequence_id == 0u && fixture.cache.sequences[1u].mutable_page_count == 0u);
	SparkTestKvPageLane(&lane,2u,1u,0u,4u * SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES + 1u);
	assert(SparkKvPageCacheGetLaneMutablePageDemand(&fixture.cache,&lane,&demand) == SPARK_STATUS_UNSUPPORTED);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
}

static void SparkTestKvPageCacheSpanBlockIdentities(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	SparkModelDriverCacheIdentity blocks[1u];
	const SparkKvPageCacheEntry *entries;
	uint32_t page,mutation_flags,block_entry,terminal;
	uint64_t deduplicated;
	SparkTestKvPageInitialize(&fixture);
	entries = fixture.cache.entries;
	SparkTestKvIdentity(&blocks[0u],41u);
	SparkTestKvPageLane(&lane,1u,0u,0u,8u);
	SparkTestKvPagePublish(&lane,8u,42u);
	lane.block_identity_count = 1u;
	lane.block_identities = blocks;
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&page,&mutation_flags) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	terminal = fixture.cache.sequences[0u].terminal_entry_index;
	block_entry = entries[terminal].parent_entry_index;
	assert(entries[terminal].token_count == 8u && block_entry != SPARK_KV_PAGE_CACHE_NO_INDEX);
	assert(entries[block_entry].token_count == 4u && (entries[block_entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) == 0u);
	assert(memcmp(&entries[block_entry].identity,&blocks[0u],sizeof(blocks[0u])) == 0);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,5u,2u,8u,8u);
	SparkTestKvPagePrefix(&lane,8u,42u);
	assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&page) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,2u,5u) == SPARK_STATUS_OK);
	assert((entries[terminal].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) != 0u && (entries[block_entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) != 0u);
	deduplicated = fixture.cache.deduplicated_page_count;
	SparkTestKvPageLane(&lane,2u,1u,0u,8u);
	SparkTestKvPagePublish(&lane,8u,42u);
	lane.block_identity_count = 1u;
	lane.block_identities = blocks;
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&page,&mutation_flags) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[1u].terminal_entry_index == terminal);
	assert(fixture.cache.deduplicated_page_count == deduplicated + 2u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,1u,2u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,3u,0u,4u,8u);
	SparkTestKvPagePrefix(&lane,4u,41u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&page,&mutation_flags) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[0u].terminal_entry_index == block_entry);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,3u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,4u,0u,0u,8u);
	SparkTestKvPagePublish(&lane,8u,43u);
	lane.block_identity_count = 2u;
	lane.block_identities = blocks;
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&lane,&page,&mutation_flags) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void SparkTestKvPageCacheSpanKeepsLivePagesResident(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane live,span;
	uint32_t page,live_page,mutation_flags;
	uint64_t resident;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&live,1u,0u,0u,1u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&live,&live_page,&mutation_flags) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&live) == SPARK_STATUS_OK);
	resident = fixture.cache.kv_cache_arena->resident_block_count;
	SparkTestKvPageLane(&span,2u,1u,0u,8u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&span,&page,&mutation_flags) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(fixture.cache.kv_cache_arena->resident_block_count == resident);
	assert((fixture.cache.kv_cache_arena->blocks[live_page].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert(fixture.cache.sequences[0u].mutable_logical_page_index == live_page);
	assert(fixture.cache.sequences[1u].sequence_id == 0u && fixture.cache.sequences[1u].mutable_page_count == 0u);
	SparkTestKvPageLane(&span,2u,1u,0u,4u);
	assert(SparkKvPageCacheBeginLaneTransaction(&fixture.cache,&span,&page,&mutation_flags) == SPARK_STATUS_OK);
	assert((fixture.cache.kv_cache_arena->blocks[live_page].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,1u,2u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
}

static void SparkTestKvPageCacheReclaimsColdPrefixUnderPressure(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t page;
	SparkTestKvPageInitialize(&fixture);
	fixture.kv.arena.evict_function = 0;
	fixture.kv.arena.evict_context = 0;
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,41u);
	page = SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,2u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,42u);
	assert(SparkTestKvPageBegin(&fixture,&lane) != page);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,2u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,3u,0u,0u,1u);
	assert(SparkTestKvPageBegin(&fixture,&lane) != SPARK_KV_CACHE_NO_BLOCK);
	assert(fixture.cache.evicted_entry_count == 1u);
}

static void SparkTestKvPageCacheReclaimsLogicalPageWhenPoolIsFull(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t sequence;
	SparkTestKvPageInitialize(&fixture);
	for (sequence=1u; sequence<=SPARK_TEST_LOGICAL_BLOCK_COUNT; sequence++)
	{
		SparkTestKvPageLane(&lane,sequence,0u,0u,SPARK_TEST_BLOCK_TOKENS);
		SparkTestKvPagePublish(&lane,SPARK_TEST_BLOCK_TOKENS,(uint8_t)(40u + sequence));
		(void)SparkTestKvPageBegin(&fixture,&lane);
		assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
		assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,sequence) == SPARK_STATUS_OK);
		SparkTestKvPageLane(&lane,100u + sequence,1u,SPARK_TEST_BLOCK_TOKENS,SPARK_TEST_BLOCK_TOKENS);
		SparkTestKvPagePrefix(&lane,SPARK_TEST_BLOCK_TOKENS,(uint8_t)(40u + sequence));
		(void)SparkTestKvPageBegin(&fixture,&lane);
		assert(SparkKvPageCacheReleaseLane(&fixture.cache,1u,100u + sequence) == SPARK_STATUS_OK);
	}
	assert(fixture.kv.arena.free_logical_block_head == SPARK_KV_CACHE_NO_BLOCK && fixture.cache.evicted_entry_count == 0u);
	SparkTestKvPageLane(&lane,99u,0u,0u,1u);
	assert(SparkTestKvPageBegin(&fixture,&lane) != SPARK_KV_CACHE_NO_BLOCK);
	assert(fixture.cache.evicted_entry_count == 1u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,99u) == SPARK_STATUS_OK);
}

static uint32_t SparkTestKvPageCached(const SparkTestKvPageFixture *fixture,uint8_t seed)
{
	SparkModelDriverCacheIdentity identity;
	SparkTestKvIdentity(&identity,seed);
	return(SparkKvPageCachePrefixReady(&fixture->cache,&identity,SPARK_TEST_BLOCK_TOKENS));
}

static void SparkTestKvPageCacheUnreadPrefixIsDropped(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t sequence,parks;
	SparkTestKvPageInitialize(&fixture);
	for (sequence=1u; sequence<=2u; sequence++)
	{
		SparkTestKvPageLane(&lane,sequence,0u,0u,SPARK_TEST_BLOCK_TOKENS);
		SparkTestKvPagePublish(&lane,SPARK_TEST_BLOCK_TOKENS,(uint8_t)(60u + sequence));
		(void)SparkTestKvPageBegin(&fixture,&lane);
		assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
		assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,sequence) == SPARK_STATUS_OK);
	}
	SparkTestKvPageLane(&lane,9u,1u,SPARK_TEST_BLOCK_TOKENS,SPARK_TEST_BLOCK_TOKENS);
	SparkTestKvPagePrefix(&lane,SPARK_TEST_BLOCK_TOKENS,62u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,1u,9u) == SPARK_STATUS_OK);
	assert(fixture.kv.arena.resident_block_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
	parks = fixture.kv.evict_count;
	SparkTestKvPageLane(&lane,3u,0u,0u,SPARK_TEST_BLOCK_TOKENS);
	SparkTestKvPagePublish(&lane,SPARK_TEST_BLOCK_TOKENS,63u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(fixture.kv.evict_count == parks && fixture.cache.unread_discard_count == 1u && fixture.cache.evicted_entry_count == 1u);
	assert(SparkTestKvPageCached(&fixture,61u) == 0u && SparkTestKvPageCached(&fixture,62u) != 0u);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,3u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,4u,0u,0u,SPARK_TEST_BLOCK_TOKENS);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(fixture.kv.evict_count == parks && fixture.cache.unread_discard_count == 2u);
	assert(SparkTestKvPageCached(&fixture,63u) == 0u && SparkTestKvPageCached(&fixture,62u) != 0u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,4u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,5u,0u,0u,2u * SPARK_TEST_BLOCK_TOKENS);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(fixture.kv.evict_count == parks + 1u && fixture.cache.unread_discard_count == 2u && SparkTestKvPageCached(&fixture,62u) != 0u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,5u) == SPARK_STATUS_OK);
	printf("PASS kv page cache: a prefix page no later request has read is dropped, not spilled, when the device needs its slot; a page another request has read is spilled and stays cached\n");
}

static void SparkTestKvPageCacheDeduplicatedPublishIsARead(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane first,second;
	uint32_t entry;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&first,1u,0u,0u,SPARK_TEST_BLOCK_TOKENS);
	SparkTestKvPagePublish(&first,SPARK_TEST_BLOCK_TOKENS,70u);
	(void)SparkTestKvPageBegin(&fixture,&first);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&first) == SPARK_STATUS_OK);
	entry = fixture.cache.sequences[0u].terminal_entry_index;
	assert(entry != SPARK_KV_PAGE_CACHE_NO_INDEX && (fixture.cache.entries[entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) == 0u);
	SparkTestKvPageLane(&second,2u,1u,0u,SPARK_TEST_BLOCK_TOKENS);
	SparkTestKvPagePublish(&second,SPARK_TEST_BLOCK_TOKENS,70u);
	(void)SparkTestKvPageBegin(&fixture,&second);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&second) == SPARK_STATUS_OK);
	assert(fixture.cache.sequences[1u].terminal_entry_index == entry && fixture.cache.deduplicated_page_count == 1u);
	assert((fixture.cache.entries[entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED) != 0u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK && SparkKvPageCacheReleaseLane(&fixture.cache,1u,2u) == SPARK_STATUS_OK);
	printf("PASS kv page cache: a second request that computes a published block and deduplicates onto it marks it read\n");
}

static int32_t SparkTestKvPairedEviction(SparkKvPageStore *stores,uint8_t *source,uint8_t *output)
{
	SparkTestKvPageFixture fixture;
	SparkKvLaneTransaction owners[4] = {0};
	uint32_t logical_pages[16],physical_pages[16];
	SparkKvLaneTransactions transactions = {0};
	SparkModelDriverCacheLane lane;
	uint32_t page,physical,index,attempts;
	uint64_t generation;
	SparkStatus status = SPARK_STATUS_BUSY;
	SparkTestKvPageInitialize(&fixture);
	transactions.cache = &fixture.cache;
	transactions.lanes = owners;
	transactions.logical_pages = logical_pages;
	transactions.physical_pages = physical_pages;
	transactions.page_capacity = 4u;
	fixture.cache.page_store = &stores[0];
	if ( SparkKvPageCacheAttachStateStore(&fixture.cache,&stores[1],4u * SPARK_TEST_BLOCK_TOKENS) != SPARK_STATUS_OK )
		return(-67);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,41u);
	page = SparkTestKvPageBegin(&fixture,&lane);
	generation = fixture.kv.blocks[page].generation;
	if ( SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_NOT_FOUND || fixture.cache.published_page_count != 0u || fixture.cache.sequences[0].next_token_position != 0u )
		return(-68);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		source[index] = (uint8_t)(91u + index);
	if ( SparkTestKvRecordWrite(&stores[1],page,generation + 1u,source) != SPARK_STATUS_OK || SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_NOT_FOUND || fixture.cache.published_page_count != 0u || SparkKvPageStoreInvalidate(&stores[1],page,generation + 1u) != SPARK_STATUS_OK )
		return(-77);
	if ( SparkTestKvRecordWrite(&stores[0],page,generation,source) != SPARK_STATUS_OK || SparkTestKvRecordWrite(&stores[1],page,generation,source) != SPARK_STATUS_OK || SparkKvPageStoreInvalidatePair(&stores[0],&stores[1],page,generation + 1u) != SPARK_STATUS_NOT_FOUND )
		return(-69);
	if ( SparkKvPageStoreValidateRecord(&stores[1],page,generation + 1u) != SPARK_STATUS_NOT_FOUND || SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) != SPARK_STATUS_OK || SparkKvCacheArenaPinResidentTable(&fixture.kv.arena,&page,1u,&physical) != SPARK_STATUS_OK )
		return(-76);
	if ( SparkKvPageStoreReadback(&stores[1],page,generation,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_BUSY || SparkKvPageStoreInvalidatePair(&stores[0],&stores[1],page,generation) != SPARK_STATUS_BUSY || SparkKvPageStoreInvalidatePair(&stores[1],&stores[0],page,generation) != SPARK_STATUS_BUSY || stores[0].valid_pages[page] != 0u || stores[1].valid_pages[page] == 0u )
		return(-70);
	if ( SparkKvPageCacheEvictUnused(&fixture.cache) != SPARK_STATUS_CAPACITY_EXCEEDED )
		return(-71);
	for (attempts=0u; attempts<100000u && status==SPARK_STATUS_BUSY; attempts++)
	{
		status = SparkKvPageStoreReadback(&stores[1],page,generation,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES);
		(void)sched_yield();
	}
	if ( status != SPARK_STATUS_OK || memcmp(source,output,SPARK_TEST_BLOCK_BYTES) != 0 || SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,&page,1u) != SPARK_STATUS_OK || SparkKvLaneTransactionsReset(&transactions) != SPARK_STATUS_OK )
		return(-72);
	if ( fixture.cache.evicted_entry_count != 0u || fixture.cache.live_sequence_count != 0u || SparkKvPageCachePrefixReady(&fixture.cache,&lane.publish_identity,4u) != 1u )
		return(-78);
	if ( SparkKvPageCacheReleaseAll(&fixture.cache) != SPARK_STATUS_OK || fixture.cache.evicted_entry_count != 1u || stores[0].backing_page_count != 0u || stores[1].backing_page_count != 0u || SparkKvPageStoreReadback(&stores[0],page,generation,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_NOT_FOUND || SparkKvPageStoreReadback(&stores[1],page,generation,(uintptr_t)output,SPARK_TEST_BLOCK_BYTES) != SPARK_STATUS_NOT_FOUND )
		return(-73);
	return(0);
}

static int32_t SparkTestKvCheckpointEviction(void)
{
	SparkKvPageStore stores[2] = {0};
	SparkKvPageStoreConfiguration configuration = {0};
	uint8_t staging[2][SPARK_TEST_BLOCK_BYTES],source[SPARK_TEST_BLOCK_BYTES],output[SPARK_TEST_BLOCK_BYTES];
	char paths[2][64] = {"/tmp/sparkpipe-kv-pair-a-XXXXXX","/tmp/sparkpipe-kv-pair-b-XXXXXX"};
	uint32_t index,initialized = 0u;
	int32_t descriptor,result = 0;
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = configuration.maximum_backing_bytes = configuration.staging_bytes = SPARK_TEST_BLOCK_BYTES;
	for (index=0u; index<2u; index++)
	{
		descriptor = mkstemp(paths[index]);
		if ( descriptor < 0 || close(descriptor) != 0 || unlink(paths[index]) != 0 )
		{
			result = -74;
			break;
		}
		configuration.backing_path = paths[index];
		configuration.staging_address = staging[index];
		if ( SparkKvPageStoreInitialize(&stores[index],&configuration) != SPARK_STATUS_OK )
		{
			result = -75;
			break;
		}
		initialized++;
	}
	if ( result == 0 )
		result = SparkTestKvPairedEviction(stores,source,output);
	for (index=0u; index<initialized; index++)
	{
		SparkKvPageStoreDestroy(&stores[index]);
		if ( unlink(paths[index]) != 0 )
			result = -76;
	}
	return(result);
}

static int32_t SparkTestKvPinnedReclamation(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t page,physical,second,third;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,1u);
	page = SparkTestKvPageBegin(&fixture,&lane);
	if ( SparkKvCacheArenaPinResidentTable(&fixture.kv.arena,&page,1u,&physical) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) != SPARK_STATUS_BUSY )
		return(-60);
	if ( fixture.kv.blocks[page].reference_count != 1u || fixture.cache.sequences[0].sequence_id != 1u )
		return(-61);
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,&page,1u) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) != SPARK_STATUS_OK )
		return(-62);
	SparkTestKvPageInitialize(&fixture);
	fixture.kv.arena.evict_function = 0;
	fixture.kv.arena.evict_context = 0;
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,41u);
	page = SparkTestKvPageBegin(&fixture,&lane);
	if ( SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) != SPARK_STATUS_OK || SparkKvCacheArenaPinResidentTable(&fixture.kv.arena,&page,1u,&physical) != SPARK_STATUS_OK )
		return(-63);
	SparkTestKvPageLane(&lane,2u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,42u);
	second = SparkTestKvPageBegin(&fixture,&lane);
	if ( SparkKvPageCacheCompleteLane(&fixture.cache,&lane) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,2u) != SPARK_STATUS_OK )
		return(-64);
	SparkTestKvPageLane(&lane,3u,0u,0u,1u);
	if ( SparkKvPageCacheBeginLane(&fixture.cache,&lane,&third) != SPARK_STATUS_OK || third == page || fixture.cache.evicted_entry_count != 1u || fixture.kv.blocks[page].reference_count != 1u || fixture.kv.blocks[page].residency_reference_count != 1u || fixture.cache.entry_indices_by_logical_page[second] != SPARK_KV_PAGE_CACHE_NO_INDEX )
		return(-65);
	if ( SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,&page,1u) != SPARK_STATUS_OK || SparkKvPageCacheReleaseLane(&fixture.cache,0u,3u) != SPARK_STATUS_OK )
		return(-66);
	return(0);
}

static void SparkTestKvResetTransactions(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverFrame frame;
	uint32_t index;
	SparkTestKvTransactionsInitialize(&fixture,2u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsReset(&fixture.transactions) == SPARK_STATUS_OK);
	assert(fixture.pages.cache.live_sequence_count == 0u && fixture.pages.kv.arena.resident_block_count == 0u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	frame = SparkTestKvTransactionFrame(&fixture.request);
	assert(SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsReset(&fixture.transactions) == SPARK_STATUS_BUSY);
	assert(SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u,1u},2u,SPARK_STATUS_IO_ERROR,0u) == SPARK_STATUS_IO_ERROR);
	assert(SparkKvLaneTransactionsReset(&fixture.transactions) == SPARK_STATUS_OK);
	for (index=0u; index<2u; index++)
	{
		assert(fixture.owners[index].phase == SPARK_KV_LANE_TRANSACTION_EMPTY);
		assert(fixture.pages.kv.blocks[fixture.logical[index * 4u]].residency_reference_count == 0u);
	}
	assert(fixture.pages.cache.live_sequence_count == 0u && fixture.pages.kv.arena.resident_block_count == 0u);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsReset(&fixture.transactions) == SPARK_STATUS_OK);
	for (index=0u; index<SPARK_TEST_LOGICAL_BLOCK_COUNT; index++)
		assert((fixture.pages.kv.blocks[index].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u);
}

static void SparkTestKvResetPrefixChains(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverCacheLane lane;
	SparkModelDriverCacheIdentity identity;
	uint32_t root,physical,index,valid = 0u;
	SparkTestKvTransactionsInitialize(&fixture,1u);
	SparkTestKvPageLane(&lane,10u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,31u);
	root = SparkTestKvPageBegin(&fixture.pages,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.pages.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaPinResidentTable(&fixture.pages.kv.arena,&root,1u,&physical) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,10u,0u,4u,8u);
	SparkTestKvPagePublish(&lane,8u,32u);
	(void)SparkTestKvPageBegin(&fixture.pages,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.pages.cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,20u,1u,4u,8u);
	SparkTestKvPagePrefix(&lane,4u,31u);
	SparkTestKvPagePublish(&lane,8u,33u);
	(void)SparkTestKvPageBegin(&fixture.pages,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.pages.cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsReset(&fixture.transactions) == SPARK_STATUS_OK);
	assert(fixture.pages.kv.blocks[root].reference_count == 1u);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.pages.kv.arena,&root,1u) == SPARK_STATUS_OK);
	assert(fixture.pages.cache.live_sequence_count == 0u);
	for (index=0u; index<SPARK_TEST_LOGICAL_BLOCK_COUNT; index++)
		if ( (fixture.pages.entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u )
		{
			assert(fixture.pages.entries[index].reference_count == (fixture.pages.entries[index].page_count == 1u ? 2u : 0u));
			assert((fixture.pages.kv.blocks[fixture.pages.entries[index].logical_page_index].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) != 0u);
			valid++;
		}
	assert(valid == 3u);
	for (index=0u; index<3u; index++)
	{
		SparkTestKvIdentity(&identity,(uint8_t)(31u + index));
		assert(SparkKvPageCachePrefixReady(&fixture.pages.cache,&identity,index == 0u ? 4u : 8u) == 1u);
	}
	assert(SparkKvLaneTransactionsReset(&fixture.transactions) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,30u,2u,8u,9u);
	SparkTestKvPagePrefix(&lane,8u,32u);
	(void)SparkTestKvPageBegin(&fixture.pages,&lane);
	assert(fixture.pages.cache.live_sequence_count == 1u);
	printf("a session reset releases every lane and keeps the published prefix chains allocated and findable\n");
}


typedef struct SparkTestKvGateCopy
{
	pthread_mutex_t mutex;
	pthread_cond_t condition;
	uint32_t block_first_write;
	uint32_t fail_first_write;
	uint32_t active;
	uint32_t release;
	uint32_t writes;
	uint32_t reads;
}
SparkTestKvGateCopy;

static SparkStatus SparkTestKvGatePageCopy(void *context,uint32_t direction,uintptr_t device_address,void *host_address,uint64_t bytes)
{
	SparkTestKvGateCopy *copy = context;
	uint32_t first;
	if ( direction != SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
	{
		memcpy((void *)device_address,host_address,(size_t)bytes);
		copy->reads++;
		return(SPARK_STATUS_OK);
	}
	memcpy(host_address,(const void *)device_address,(size_t)bytes);
	assert(pthread_mutex_lock(&copy->mutex) == 0);
	first = copy->writes++ == 0u;
	if ( first != 0u && copy->block_first_write != 0u )
	{
		copy->active = 1u;
		assert(pthread_cond_broadcast(&copy->condition) == 0);
		while ( copy->release == 0u )
			assert(pthread_cond_wait(&copy->condition,&copy->mutex) == 0);
	}
	assert(pthread_mutex_unlock(&copy->mutex) == 0);
	return(first != 0u && copy->fail_first_write != 0u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK);
}

static void SparkTestKvGateWaitActive(SparkTestKvGateCopy *copy)
{
	assert(pthread_mutex_lock(&copy->mutex) == 0);
	while ( copy->active == 0u )
		assert(pthread_cond_wait(&copy->condition,&copy->mutex) == 0);
	assert(pthread_mutex_unlock(&copy->mutex) == 0);
}

static void SparkTestKvGateRelease(SparkTestKvGateCopy *copy)
{
	assert(pthread_mutex_lock(&copy->mutex) == 0);
	copy->release = 1u;
	assert(pthread_cond_broadcast(&copy->condition) == 0);
	assert(pthread_mutex_unlock(&copy->mutex) == 0);
}

static void SparkTestKvGateOpen(SparkTestKvFixture *fixture,SparkKvPageStore *store,SparkTestKvGateCopy *copy,uint8_t *staging,char *path)
{
	SparkKvPageStoreConfiguration configuration;
	int32_t descriptor;
	memset(copy,0,sizeof(*copy));
	assert(pthread_mutex_init(&copy->mutex,0) == 0);
	assert(pthread_cond_init(&copy->condition,0) == 0);
	descriptor = mkstemp(path);
	assert(descriptor >= 0 && close(descriptor) == 0 && unlink(path) == 0);
	SparkTestKvInitialize(fixture);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = SPARK_TEST_LOGICAL_BLOCK_COUNT * SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.copy_function = SparkTestKvGatePageCopy;
	configuration.copy_context = copy;
	assert(SparkKvPageStoreInitialize(store,&configuration) == SPARK_STATUS_OK);
	fixture->arena.evict_function = SparkKvPageStoreWriteback;
	fixture->arena.evict_context = store;
}

static void SparkTestKvGateClose(SparkKvPageStore *store,SparkTestKvGateCopy *copy,const char *path)
{
	SparkKvPageStoreDestroy(store);
	assert(unlink(path) == 0);
	assert(pthread_cond_destroy(&copy->condition) == 0);
	assert(pthread_mutex_destroy(&copy->mutex) == 0);
}

static uint8_t *SparkTestKvBlockBytes(SparkTestKvFixture *fixture,uint32_t block)
{
	assert((fixture->blocks[block].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	return(fixture->device + (uint64_t)fixture->blocks[block].resident_slot_index * SPARK_TEST_BLOCK_BYTES);
}

static void SparkTestKvRestore(SparkTestKvFixture *fixture,SparkKvPageStore *store,uint32_t block)
{
	SparkStatus status = SPARK_STATUS_BUSY;
	SparkTestBusyStart();
	while ( (fixture->blocks[block].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u )
	{
		SparkTestYieldBusy();
		status = SparkKvPageStorePrefetch(store,&fixture->arena,block);
		assert(status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY);
		(void)SparkKvPageStoreProgress(store,&fixture->arena,1u);
	}
}

static void SparkTestKvParkSupersededByWrite(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStore store;
	SparkTestKvGateCopy copy;
	char path[] = "/tmp/sparkpipe-kv-supersede-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	uint32_t page,other,next;
	SparkTestKvGateOpen(&fixture,&store,&copy,staging,path);
	copy.block_first_write = 1u;
	page = SparkTestKvAcquire(&fixture);
	other = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,other) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaPinResidentBlock(&fixture.arena,other) == SPARK_STATUS_OK);
	memset(SparkTestKvBlockBytes(&fixture,page),0xa1,SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,page) == SPARK_STATUS_OK);
	next = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,next) == SPARK_STATUS_BUSY);
	SparkTestKvGateWaitActive(&copy);
	assert(SparkKvCacheArenaPinResidentBlock(&fixture.arena,page) == SPARK_STATUS_OK);
	memset(SparkTestKvBlockBytes(&fixture,page),0xb2,SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvPageStoreSupersede(&store,page,fixture.blocks[page].generation) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnpinResidentBlock(&fixture.arena,page) == SPARK_STATUS_OK);
	SparkTestKvGateRelease(&copy);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,next) == SPARK_STATUS_OK);
	assert(copy.writes == 2u);
	assert((fixture.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	assert((fixture.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,next) == SPARK_STATUS_OK);
	SparkTestKvRestore(&fixture,&store,page);
	assert(SparkTestKvBlockBytes(&fixture,page)[0] == 0xb2u && SparkTestKvBlockBytes(&fixture,page)[SPARK_TEST_BLOCK_BYTES - 1u] == 0xb2u);
	assert(SparkKvCacheArenaUnpinResidentBlock(&fixture.arena,other) == SPARK_STATUS_OK);
	SparkTestKvGateClose(&store,&copy,path);
}

static void SparkTestKvRestoredPageRewritten(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStore store;
	SparkTestKvGateCopy copy;
	char path[] = "/tmp/sparkpipe-kv-rewrite-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	uint32_t page,other,next;
	SparkTestKvGateOpen(&fixture,&store,&copy,staging,path);
	page = SparkTestKvAcquire(&fixture);
	other = SparkTestKvAcquire(&fixture);
	next = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,other) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaPinResidentBlock(&fixture.arena,other) == SPARK_STATUS_OK);
	memset(SparkTestKvBlockBytes(&fixture,page),0xa1,SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,next) == SPARK_STATUS_OK && copy.writes == 1u);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,next) == SPARK_STATUS_OK);
	SparkTestKvRestore(&fixture,&store,page);
	assert(SparkTestKvBlockBytes(&fixture,page)[0] == 0xa1u);
	assert((fixture.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	memset(SparkTestKvBlockBytes(&fixture,page),0xb2,SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvPageStoreSupersede(&store,page,fixture.blocks[page].generation) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,page) == SPARK_STATUS_OK);
	next = SparkTestKvAcquire(&fixture);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,next) == SPARK_STATUS_OK && copy.writes == 2u);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,next) == SPARK_STATUS_OK);
	SparkTestKvRestore(&fixture,&store,page);
	assert(SparkTestKvBlockBytes(&fixture,page)[0] == 0xb2u && SparkTestKvBlockBytes(&fixture,page)[SPARK_TEST_BLOCK_BYTES - 1u] == 0xb2u);
	assert(SparkKvCacheArenaUnpinResidentBlock(&fixture.arena,other) == SPARK_STATUS_OK);
	SparkTestKvGateClose(&store,&copy,path);
}

static void SparkTestKvFailedParkKeepsPage(void)
{
	SparkTestKvFixture fixture;
	SparkKvPageStore store;
	SparkTestKvGateCopy copy;
	char path[] = "/tmp/sparkpipe-kv-failed-park-XXXXXX";
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	uint32_t page,other,next,index;
	SparkTestKvGateOpen(&fixture,&store,&copy,staging,path);
	copy.fail_first_write = 1u;
	page = SparkTestKvAcquire(&fixture);
	other = SparkTestKvAcquire(&fixture);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&fixture.arena,other) == SPARK_STATUS_OK);
	memset(SparkTestKvBlockBytes(&fixture,page),0xa1,SPARK_TEST_BLOCK_BYTES);
	memset(SparkTestKvBlockBytes(&fixture,other),0xc3,SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockDirty(&fixture.arena,other) == SPARK_STATUS_OK);
	next = SparkTestKvAcquire(&fixture);
	assert(SparkTestKvMarkResidentUntilSettled(&fixture,next) == SPARK_STATUS_OK);
	assert(fixture.arena.park_failure_count == 1u && fixture.arena.park_stall_count == 0u && copy.writes == 2u);
	assert((fixture.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert((fixture.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) != 0u);
	assert((fixture.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_PARK_FAILED) != 0u);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		assert(SparkTestKvBlockBytes(&fixture,page)[index] == 0xa1u);
	assert((fixture.blocks[other].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	assert((fixture.blocks[other].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert(SparkKvCacheArenaPinResidentBlock(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnpinResidentBlock(&fixture.arena,page) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaFreeBlock(&fixture.arena,next) == SPARK_STATUS_OK);
	SparkTestKvRestore(&fixture,&store,other);
	assert(SparkTestKvBlockBytes(&fixture,other)[0] == 0xc3u);
	SparkTestKvGateClose(&store,&copy,path);
}

static void SparkTestKvCopyOnWriteRequiresDeviceCopy(void)
{
	SparkTestKvPageFixture fixture;
	SparkModelDriverCacheLane lane;
	uint32_t page,attempt;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvPageLane(&lane,1u,0u,0u,1u);
	SparkTestKvPagePublish(&lane,1u,91u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	for (attempt=0u; attempt<2u; attempt++)
	{
		SparkTestKvPageLane(&lane,2u + attempt,1u,1u,2u);
		SparkTestKvPagePrefix(&lane,1u,91u);
		assert(SparkKvPageCacheBeginLane(&fixture.cache,&lane,&page) == SPARK_STATUS_UNSUPPORTED);
		assert(fixture.sequences[1].sequence_id == 0u);
	}
	assert(fixture.cache.copy_unavailable_logged == 1u);
}

static void SparkTestKvDeferredDestinationFree(void)
{
	SparkTestKvPageFixture fixture;
	SparkTestKvDeviceCopy device_copy;
	SparkModelDriverCacheLane lane;
	uint32_t logical[4],physical[4],count,mutations,destination,baseline,other;
	SparkTestKvPageInitialize(&fixture);
	SparkTestKvAttachDeviceCopy(&fixture.cache,&device_copy,&fixture.kv.arena);
	SparkTestKvPageLane(&lane,1u,0u,0u,1u);
	SparkTestKvPagePublish(&lane,1u,92u);
	(void)SparkTestKvPageBegin(&fixture,&lane);
	assert(SparkKvPageCacheCompleteLane(&fixture.cache,&lane) == SPARK_STATUS_OK);
	baseline = fixture.kv.arena.resident_block_count;
	SparkTestKvPageLane(&lane,2u,1u,1u,2u);
	SparkTestKvPagePrefix(&lane,1u,92u);
	assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture.cache,&lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_OK);
	destination = logical[count - 1u];
	assert(device_copy.copies == 1u && device_copy.entries[0].destination == destination);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture.kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheRollbackLaneTransaction(&fixture.cache,&lane,mutations) == SPARK_STATUS_OK);
	assert(device_copy.deferred_frees == 1u);
	assert((fixture.kv.blocks[destination].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) != 0u);
	assert((fixture.kv.blocks[destination].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	assert(fixture.kv.blocks[destination].reference_count == 0u && fixture.kv.blocks[destination].residency_reference_count == 1u);
	assert(SparkKvCacheArenaAcquireBlock(&fixture.kv.arena,&other) == SPARK_STATUS_OK && other != destination);
	assert(SparkKvCacheArenaFreeBlock(&fixture.kv.arena,other) == SPARK_STATUS_OK);
	SparkTestKvDeviceCopySettle(&device_copy);
	assert((fixture.kv.blocks[destination].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u);
	assert(fixture.kv.arena.resident_block_count == baseline);
}


static SparkStatus SparkTestKvBeginReady(SparkTestKvPageFixture *fixture,SparkKvPageStore *store,const SparkModelDriverCacheLane *lane,uint32_t *logical,uint32_t *count,uint32_t *mutations)
{
	uint32_t physical[4];
	SparkStatus status;
	SparkTestBusyStart();
	for (;;)
	{
		status = SparkKvPageCacheBeginPinnedLaneTransaction(&fixture->cache,lane,logical,physical,4u,count,mutations);
		if ( status != SPARK_STATUS_BUSY )
			return(status);
		SparkTestYieldBusy();
		(void)SparkKvPageStoreWaitForTransfers(store);
		(void)SparkKvPageStoreProgress(store,&fixture->kv.arena,1u);
	}
}

static void SparkTestKvWriteLanePage(SparkTestKvPageFixture *fixture,SparkKvPageStore *store,SparkModelDriverCacheLane *lane,uint8_t seed)
{
	uint32_t logical[4],count,mutations;
	SparkKvCacheBlockView view;
	SparkTestKvPagePublish(lane,lane->context_token_count,seed);
	assert(SparkTestKvBeginReady(fixture,store,lane,logical,&count,&mutations) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaResolveBlock(&fixture->kv.arena,logical[count - 1u],&view) == SPARK_STATUS_OK);
	memset((void *)view.key_device_address,seed,SPARK_TEST_BLOCK_BYTES);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture->kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture->cache,lane) == SPARK_STATUS_OK);
}

static void SparkTestKvExpectSequencePage(SparkTestKvPageFixture *fixture,SparkKvPageStore *store,uint64_t sequence,uint32_t slot,uint8_t seed)
{
	SparkModelDriverCacheLane lane;
	SparkKvCacheBlockView view;
	uint32_t logical[4],count,index;
	SparkStatus status;
	SparkTestKvPageLane(&lane,sequence,slot,4u,4u);
	SparkTestBusyStart();
	while ( (status = SparkKvPageCachePrepareLane(&fixture->cache,&lane,logical,4u,&count)) == SPARK_STATUS_BUSY )
	{
		SparkTestYieldBusy();
		(void)SparkKvPageStoreWaitForTransfers(store);
		(void)SparkKvPageStoreProgress(store,&fixture->kv.arena,1u);
	}
	assert(status == SPARK_STATUS_OK && count == 1u);
	assert(SparkKvCacheArenaResolveBlock(&fixture->kv.arena,logical[0],&view) == SPARK_STATUS_OK);
	for (index=0u; index<SPARK_TEST_BLOCK_BYTES; index++)
		assert(((const uint8_t *)view.key_device_address)[index] == seed);
}

static void SparkTestKvBackingFullIsRelieved(void)
{
	SparkTestKvPageFixture fixture;
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration configuration;
	SparkModelDriverCacheLane lane;
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	char path[] = "/tmp/sparkpipe-kv-relief-XXXXXX";
	int32_t descriptor = mkstemp(path);
	assert(descriptor >= 0 && close(descriptor) == 0 && unlink(path) == 0);
	SparkTestKvPageInitialize(&fixture);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = 2u * SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	fixture.kv.arena.evict_function = SparkKvPageStoreWriteback;
	fixture.kv.arena.evict_context = &store;
	fixture.cache.page_store = &store;
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvWriteLanePage(&fixture,&store,&lane,0xa0u);
	SparkTestKvPageLane(&lane,2u,1u,0u,4u);
	SparkTestKvWriteLanePage(&fixture,&store,&lane,0xb0u);
	SparkTestKvPageLane(&lane,3u,2u,0u,4u);
	SparkTestKvWriteLanePage(&fixture,&store,&lane,0xc0u);
	assert(store.backing_page_count == 1u);
	SparkTestKvPageLane(&lane,1u,0u,4u,5u);
	SparkTestKvWriteLanePage(&fixture,&store,&lane,0xa1u);
	assert(fixture.cache.backing_reclaim_count == 1u);
	assert(fixture.kv.arena.park_backing_full_count >= 1u);
	assert(store.backing_page_count == 2u);
	assert(SparkKvPageCacheReleaseLane(&fixture.cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvExpectSequencePage(&fixture,&store,2u,1u,0xb0u);
	SparkTestKvExpectSequencePage(&fixture,&store,3u,2u,0xc0u);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
}

static void SparkTestKvWriteUnpublishedPage(SparkTestKvPageFixture *fixture,SparkKvPageStore *store,uint64_t sequence,uint32_t slot)
{
	SparkModelDriverCacheLane lane;
	uint32_t logical[4],count,mutations;
	SparkTestKvPageLane(&lane,sequence,slot,0u,1u);
	assert(SparkTestKvBeginReady(fixture,store,&lane,logical,&count,&mutations) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture->kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture->cache,&lane) == SPARK_STATUS_OK);
}

static SparkStatus SparkTestKvAdmitPastTransfers(SparkTestKvTransactions *fixture,SparkKvPageStore *store,uint64_t queued_before)
{
	SparkStatus status;
	SparkTestBusyStart();
	for (;;)
	{
		status = SparkKvLaneTransactionsAdmit(&fixture->transactions,&fixture->request);
		if ( status != SPARK_STATUS_BUSY || fixture->pages.cache.backing_full_queued_count != queued_before )
			return(status);
		SparkTestYieldBusy();
		(void)SparkKvPageStoreWaitForTransfers(store);
		(void)SparkKvPageStoreProgress(store,&fixture->pages.kv.arena,1u);
	}
}

static void SparkTestKvBackingFullQueuesNewWork(void)
{
	SparkTestKvTransactions fixture;
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration configuration;
	uint8_t staging[SPARK_TEST_BLOCK_BYTES];
	char path[] = "/tmp/sparkpipe-kv-queue-XXXXXX";
	int32_t descriptor = mkstemp(path);
	assert(descriptor >= 0 && close(descriptor) == 0 && unlink(path) == 0);
	SparkTestKvTransactionsInitialize(&fixture,1u);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_CREATE_EXCLUSIVE;
	configuration.logical_page_capacity = SPARK_TEST_LOGICAL_BLOCK_COUNT;
	configuration.transfer_capacity = SPARK_TEST_RESIDENT_SLOT_COUNT;
	configuration.page_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.maximum_backing_bytes = SPARK_TEST_BLOCK_BYTES;
	configuration.backing_path = path;
	configuration.staging_address = staging;
	configuration.staging_bytes = sizeof(staging);
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	fixture.pages.kv.arena.evict_function = SparkKvPageStoreWriteback;
	fixture.pages.kv.arena.evict_context = &store;
	fixture.pages.cache.page_store = &store;
	SparkTestKvWriteUnpublishedPage(&fixture.pages,&store,1u,0u);
	SparkTestKvWriteUnpublishedPage(&fixture.pages,&store,2u,1u);
	SparkTestKvWriteUnpublishedPage(&fixture.pages,&store,3u,2u);
	assert(store.backing_page_count == 1u);
	SparkTestKvPageLane(&fixture.lanes[0],4u,3u,0u,1u);
	assert(SparkTestKvAdmitPastTransfers(&fixture,&store,0u) == SPARK_STATUS_BUSY);
	assert(fixture.pages.cache.backing_full_queued_count == 1u && fixture.pages.cache.backing_full_count >= 1u);
	assert(fixture.owners[3].phase == SPARK_KV_LANE_TRANSACTION_EMPTY && fixture.pages.cache.sequences[3].sequence_id == 0u);
	SparkTestKvPageLane(&fixture.lanes[0],1u,0u,1u,2u);
	assert(SparkTestKvAdmitPastTransfers(&fixture,&store,1u) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(fixture.pages.cache.backing_full_queued_count == 1u && fixture.owners[0].phase == SPARK_KV_LANE_TRANSACTION_EMPTY && fixture.pages.cache.sequences[0].sequence_id == 1u);
	SparkTestKvPageLane(&fixture.lanes[0],4u,3u,0u,1u);
	assert(SparkKvPageCacheReleaseLane(&fixture.pages.cache,0u,1u) == SPARK_STATUS_OK);
	assert(SparkTestKvAdmitPastTransfers(&fixture,&store,1u) == SPARK_STATUS_OK);
	assert(fixture.pages.cache.backing_full_queued_count == 1u && fixture.owners[3].phase == SPARK_KV_LANE_TRANSACTION_PREPARED);
	SparkKvPageStoreDestroy(&store);
	assert(unlink(path) == 0);
	printf("PASS kv backing full queues new work while a sequence outside the wave can free backing; a running lane still fails loudly\n");
}

static void SparkTestKvWritePageWithoutStore(SparkTestKvPageFixture *fixture,SparkModelDriverCacheLane *lane)
{
	uint32_t logical[4],physical[4],count,mutations;
	assert(SparkKvPageCacheBeginPinnedLaneTransaction(&fixture->cache,lane,logical,physical,4u,&count,&mutations) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaUnpinResidentTable(&fixture->kv.arena,logical,count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheCompleteLane(&fixture->cache,lane) == SPARK_STATUS_OK);
}

static SparkStatus SparkTestKvAbortAdmission(SparkTestKvTransactions *fixture)
{
	SparkStatus status;
	fixture->request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT;
	status = SparkKvLaneTransactionsAdmit(&fixture->transactions,&fixture->request);
	fixture->request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	return(status);
}

static void SparkTestKvParkStallDegradesToRecompute(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverCacheLane lane;
	uint32_t page;
	SparkTestKvTransactionsInitialize(&fixture,1u);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,0x11u);
	SparkTestKvWritePageWithoutStore(&fixture.pages,&lane);
	assert(SparkKvPageCacheReleaseLane(&fixture.pages.cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,9u,2u,4u,4u);
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	lane.prefix_token_count = 4u;
	SparkTestKvIdentity(&lane.prefix_identity,0x11u);
	assert(SparkKvPageCacheBeginLane(&fixture.pages.cache,&lane,&page) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&fixture.pages.cache,2u,9u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,2u,1u,0u,1u);
	SparkTestKvWritePageWithoutStore(&fixture.pages,&lane);
	assert(fixture.pages.kv.arena.resident_block_count == SPARK_TEST_RESIDENT_SLOT_COUNT);
	fixture.pages.kv.evict_status = SPARK_STATUS_IO_ERROR;
	SparkTestKvPageLane(&fixture.lanes[0],3u,2u,0u,1u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	assert(fixture.pages.kv.arena.park_degraded == 1u && fixture.pages.kv.arena.park_stall_count >= 1u);
	assert(fixture.pages.cache.degraded_discard_count == 1u && fixture.pages.cache.evicted_entry_count == 1u);
	assert(SparkTestKvAbortAdmission(&fixture) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,3u,2u,0u,1u);
	SparkTestKvWritePageWithoutStore(&fixture.pages,&lane);
	SparkTestKvPageLane(&fixture.lanes[0],4u,3u,0u,1u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_BUSY);
	assert(fixture.pages.cache.park_stall_queued_count == 1u && fixture.owners[3].phase == SPARK_KV_LANE_TRANSACTION_EMPTY && fixture.pages.cache.sequences[3].sequence_id == 0u);
	SparkTestKvPageLane(&fixture.lanes[0],2u,1u,1u,2u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	assert(SparkTestKvAbortAdmission(&fixture) == SPARK_STATUS_OK);
	fixture.pages.kv.evict_status = SPARK_STATUS_OK;
	SparkTestKvPageLane(&fixture.lanes[0],4u,3u,0u,1u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	assert(fixture.pages.kv.arena.park_degraded == 0u && fixture.pages.kv.arena.park_degraded_count == 1u && fixture.pages.cache.park_stall_queued_count == 1u);
	printf("PASS kv park stall degrades to recompute-only: unused prefix pages are discarded, new work waits, a successful park recovers\n");
}

static void SparkTestKvClaimWithRederivedDeadline(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverFrame frame;
	SparkTestKvTransactionsInitialize(&fixture,1u);
	fixture.request.deadline_time_ns = UINT64_C(5000000000);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	frame = SparkTestKvTransactionFrame(&fixture.request);
	frame.deadline_time_ns = fixture.request.deadline_time_ns + 1500u;
	assert(SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u},1u,SPARK_STATUS_OK,0u) == SPARK_STATUS_OK);
	printf("PASS a frame whose deadline was re-derived from remaining time after admission still claims its transaction\n");
}

static void SparkTestKvAdmissionStampsKeepRank(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverCacheLane lane;
	uint32_t page;
	SparkTestKvTransactionsInitialize(&fixture,1u);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,0x21u);
	SparkTestKvWritePageWithoutStore(&fixture.pages,&lane);
	SparkTestKvPageLane(&fixture.lanes[0],1u,0u,4u,5u);
	fixture.lanes[0].flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	fixture.lanes[0].prefix_token_count = 4u;
	SparkTestKvIdentity(&fixture.lanes[0].prefix_identity,0x21u);
	fixture.request.priority = 7u;
	fixture.request.deadline_time_ns = 123456789u;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	assert(fixture.owners[0].page_count == 2u);
	for (page=0u; page<2u; page++)
		assert(fixture.pages.kv.arena.blocks[fixture.logical[page]].keep_priority == 7u && fixture.pages.kv.arena.blocks[fixture.logical[page]].keep_deadline_ns == 123456789u);
	assert(SparkTestKvAbortAdmission(&fixture) == SPARK_STATUS_OK);
	page = fixture.logical[0];
	assert(SparkKvPageCacheReleaseLane(&fixture.pages.cache,0u,1u) == SPARK_STATUS_OK);
	assert(fixture.pages.kv.arena.blocks[page].keep_priority == 0u && fixture.pages.kv.arena.blocks[page].keep_deadline_ns == 0u);
	printf("PASS kv admission stamps a lane's pages with its priority and deadline, and release clears them\n");
}

typedef struct SparkTestKvSharedSide
{
	SparkTestKvTransactions fixture;
	SparkKvSharedIndex index;
	uint64_t generations[SPARK_TEST_LOGICAL_BLOCK_COUNT];
	uint32_t chain_slots[SPARK_TEST_LOGICAL_BLOCK_COUNT];
	uint64_t chain_generations[SPARK_TEST_LOGICAL_BLOCK_COUNT];
} SparkTestKvSharedSide;

static void SparkTestKvSharedSideInitialize(SparkTestKvSharedSide *side,void *memory,uint64_t bytes,uint32_t holder)
{
	static const uint8_t layout[SPARK_KV_SHARED_INDEX_LAYOUT_BYTES] = {0x5au};
	SparkTestKvTransactionsInitialize(&side->fixture,1u);
	assert(SparkKvSharedIndexAttach(&side->index,memory,bytes,holder,SPARK_TEST_BLOCK_BYTES,layout) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheAttachShared(&side->fixture.pages.cache,&side->index,side->generations,side->chain_slots,side->chain_generations,SPARK_TEST_LOGICAL_BLOCK_COUNT) == SPARK_STATUS_VALIDATION_FAILED);
	assert(SparkKvCacheArenaSetSharedWindow(&side->fixture.pages.kv.arena,SPARK_TEST_RESIDENT_SLOT_COUNT,side->index.slot_count) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheAttachShared(&side->fixture.pages.cache,&side->index,side->generations,side->chain_slots,side->chain_generations,SPARK_TEST_LOGICAL_BLOCK_COUNT) == SPARK_STATUS_OK);
}

static uint32_t SparkTestKvSharedWindowSlot(const SparkTestKvSharedSide *side,uint32_t entry_index)
{
	const SparkKvCacheBlock *block = &side->fixture.pages.kv.arena.blocks[side->fixture.pages.cache.entries[entry_index].logical_page_index];
	assert((block->flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u && block->resident_slot_index >= SPARK_TEST_RESIDENT_SLOT_COUNT);
	return(block->resident_slot_index - SPARK_TEST_RESIDENT_SLOT_COUNT);
}

static uint32_t SparkTestKvFindEntry(const SparkKvPageCache *cache,const SparkModelDriverCacheIdentity *identity,uint32_t token_count)
{
	uint32_t index;
	for (index=0u; index<cache->entry_capacity; index++)
		if ( (cache->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u && cache->entries[index].token_count == token_count &&
			memcmp(cache->entries[index].identity.sha256,identity->sha256,sizeof(identity->sha256)) == 0 )
			return(index);
	assert(0);
	return(SPARK_KV_PAGE_CACHE_NO_INDEX);
}

static void SparkTestKvSharedPrefixAcrossCaches(void)
{
	static const uint8_t layout[SPARK_KV_SHARED_INDEX_LAYOUT_BYTES] = {0x5au};
	SparkTestKvSharedSide *a = (SparkTestKvSharedSide *)calloc(1u,sizeof(*a)),*b = (SparkTestKvSharedSide *)calloc(1u,sizeof(*b));
	SparkModelDriverCacheLane lane;
	SparkModelDriverCacheIdentity first,second;
	uint64_t bytes = SparkKvSharedIndexBytes(4u);
	void *memory = malloc((size_t)bytes);
	SparkKvPageCacheResidentRecord sealed[SPARK_TEST_RESIDENT_SLOT_COUNT];
	uint32_t a_first,a_second,b_first,b_second,slot_first,slot_second,unpublished,sealed_count = 1u;
	uint64_t generation;
	assert(a != 0 && b != 0 && memory != 0);
	assert(SparkKvSharedIndexFormat(memory,bytes,4u,SPARK_TEST_BLOCK_BYTES,layout) == SPARK_STATUS_OK);
	SparkTestKvSharedSideInitialize(a,memory,bytes,0u);
	SparkTestKvSharedSideInitialize(b,memory,bytes,1u);
	SparkTestKvIdentity(&first,0x31u);
	SparkTestKvIdentity(&second,0x32u);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,0x31u);
	SparkTestKvWritePageWithoutStore(&a->fixture.pages,&lane);
	SparkTestKvPageLane(&lane,1u,0u,4u,8u);
	SparkTestKvPagePublish(&lane,8u,0x32u);
	SparkTestKvWritePageWithoutStore(&a->fixture.pages,&lane);
	assert(a->fixture.pages.cache.shared_allocated_count == 2u && a->fixture.pages.cache.shared_published_count == 2u);
	assert(a->fixture.pages.kv.arena.resident_block_count == 0u && a->fixture.pages.kv.arena.shared_block_count == 2u);
	a_second = a->fixture.pages.cache.sequences[0].terminal_entry_index;
	a_first = a->fixture.pages.cache.entries[a_second].parent_entry_index;
	slot_first = SparkTestKvSharedWindowSlot(a,a_first);
	slot_second = SparkTestKvSharedWindowSlot(a,a_second);
	assert(atomic_load(&a->index.slots[slot_second].parent_slot) == slot_first);
	assert(SparkKvPageCacheExportResident(&a->fixture.pages.cache,sealed,SPARK_TEST_RESIDENT_SLOT_COUNT,&sealed_count) == SPARK_STATUS_OK && sealed_count == 0u);
	assert(SparkKvPageCacheImportShared(&b->fixture.pages.cache,&second,7u) == SPARK_STATUS_NOT_FOUND);
	assert(SparkKvPageCacheImportShared(&b->fixture.pages.cache,&second,8u) == SPARK_STATUS_OK);
	assert(b->fixture.pages.cache.shared_import_count == 1u && b->fixture.pages.cache.shared_imported_page_count == 2u);
	b_second = SparkTestKvFindEntry(&b->fixture.pages.cache,&second,8u);
	b_first = b->fixture.pages.cache.entries[b_second].parent_entry_index;
	assert(SparkTestKvSharedWindowSlot(b,b_second) == slot_second && SparkTestKvSharedWindowSlot(b,b_first) == slot_first);
	assert(atomic_load(&a->index.slots[slot_first].holders) == (SparkKvSharedIndexBit(0u) | SparkKvSharedIndexBit(1u)));
	assert(atomic_load(&a->index.slots[slot_second].holders) == (SparkKvSharedIndexBit(0u) | SparkKvSharedIndexBit(1u)));
	SparkTestKvPageLane(&b->fixture.lanes[0],9u,0u,8u,9u);
	b->fixture.lanes[0].flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	b->fixture.lanes[0].prefix_token_count = 8u;
	b->fixture.lanes[0].prefix_identity = second;
	assert(SparkKvLaneTransactionsAdmit(&b->fixture.transactions,&b->fixture.request) == SPARK_STATUS_OK);
	assert(b->fixture.owners[0].page_count == 3u);
	assert(b->fixture.physical[0] == SPARK_TEST_RESIDENT_SLOT_COUNT + slot_first && b->fixture.physical[1] == SPARK_TEST_RESIDENT_SLOT_COUNT + slot_second);
	unpublished = b->fixture.physical[2];
	assert(unpublished >= SPARK_TEST_RESIDENT_SLOT_COUNT && unpublished != SPARK_TEST_RESIDENT_SLOT_COUNT + slot_first && unpublished != SPARK_TEST_RESIDENT_SLOT_COUNT + slot_second);
	assert(atomic_load(&b->index.slots[unpublished - SPARK_TEST_RESIDENT_SLOT_COUNT].state) == SPARK_KV_SHARED_SLOT_WRITING);
	assert(SparkTestKvAbortAdmission(&b->fixture) == SPARK_STATUS_OK);
	assert(atomic_load(&b->index.slots[unpublished - SPARK_TEST_RESIDENT_SLOT_COUNT].state) == SPARK_KV_SHARED_SLOT_FREE);
	assert(SparkKvPageCacheReleaseLane(&a->fixture.pages.cache,0u,1u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseAll(&a->fixture.pages.cache) == SPARK_STATUS_OK);
	assert(a->fixture.pages.kv.arena.shared_block_count == 0u);
	assert(atomic_load(&a->index.slots[slot_first].holders) == SparkKvSharedIndexBit(1u) && atomic_load(&a->index.slots[slot_first].state) == SPARK_KV_SHARED_SLOT_READY);
	assert(SparkKvPageCacheReleaseAll(&b->fixture.pages.cache) == SPARK_STATUS_OK);
	assert(atomic_load(&a->index.slots[slot_first].holders) == 0u && atomic_load(&a->index.slots[slot_second].holders) == 0u);
	assert(SparkKvSharedIndexReserve(&a->index,&unpublished,&generation) == SPARK_STATUS_OK);
	free(memory);
	free(a);
	free(b);
	printf("PASS kv shared prefix: one cache publishes window pages, another imports the chain onto the same window slots, holders track both, and the private pool seal leaves window pages to the window\n");
}

static void SparkTestKvEmptyLaneRejectsWithoutBusy(void)
{
	SparkTestKvTransactions fixture;
	SparkModelDriverFrame frame;
	SparkTestKvTransactionsInitialize(&fixture,2u);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	frame = SparkTestKvTransactionFrame(&fixture.request);
	assert(SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) == SPARK_STATUS_OK);
	assert(SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){0u,1u},2u,SPARK_STATUS_IO_ERROR,0u) == SPARK_STATUS_IO_ERROR);
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_VALIDATION_FAILED);
	fixture.request.admission_flags = 0u;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_VALIDATION_FAILED);
	assert(SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) == SPARK_STATUS_VALIDATION_FAILED);
	fixture.request.cache_lane_count = 1u;
	fixture.request.active_slot_count = 1u;
	fixture.request.new_token_count = 1u;
	fixture.request.cache_lanes = &fixture.lanes[1];
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_OK);
	frame = SparkTestKvTransactionFrame(&fixture.request);
	assert(SparkKvLaneTransactionsClaim(&fixture.transactions,&frame) == SPARK_STATUS_OK);
	fixture.request.cache_lane_count = 2u;
	fixture.request.active_slot_count = 2u;
	fixture.request.new_token_count = 2u;
	fixture.request.cache_lanes = fixture.lanes;
	fixture.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkKvLaneTransactionsAdmit(&fixture.transactions,&fixture.request) == SPARK_STATUS_BUSY);
	assert(SparkKvLaneTransactionsFinish(&fixture.transactions,(uint32_t[]){1u},1u,SPARK_STATUS_OK,0u) == SPARK_STATUS_OK);
}

static void SparkTestKvMemoryStoreSparseAndPunchHole(void)
{
	SparkKvPageStoreConfiguration configuration;
	SparkKvPageStore store;
	const uint64_t page_bytes = 65536u;
	uint8_t *staging,*source,*dest;
	struct stat info;
	SparkStatus status;
	uint32_t index;
	staging = (uint8_t *)malloc((size_t)page_bytes);
	source = (uint8_t *)malloc((size_t)page_bytes);
	dest = (uint8_t *)malloc((size_t)page_bytes);
	assert(staging != 0 && source != 0 && dest != 0);
	for (index=0u; index<page_bytes; index++)
		source[index] = (uint8_t)((index * 13u + 7u) & 0xffu);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_MEMORY;
	configuration.logical_page_capacity = 8u;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = page_bytes;
	configuration.maximum_backing_bytes = 4u * page_bytes;
	configuration.backing_path = "sparkpipe-test-sparse-memory";
	configuration.staging_address = staging;
	configuration.staging_bytes = page_bytes;
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
	assert(fstat(store.file_descriptor,&info) == 0);
	assert((uint64_t)info.st_size == 4u * page_bytes);
#if defined(__linux__)
	assert(info.st_blocks == 0);
#endif
	status = SparkKvPageStoreWriteback(&store,0u,0u,1u,(uintptr_t)source,page_bytes,0u,0u);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreWriteback(&store,0u,0u,1u,(uintptr_t)source,page_bytes,0u,0u);
	}
	assert(status == SPARK_STATUS_OK && store.backing_page_count == 1u);
#if defined(__linux__)
	assert(fstat(store.file_descriptor,&info) == 0 && info.st_blocks > 0);
#endif
	memset(dest,0,(size_t)page_bytes);
	status = SparkKvPageStoreReadback(&store,0u,1u,(uintptr_t)dest,page_bytes);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreReadback(&store,0u,1u,(uintptr_t)dest,page_bytes);
	}
	assert(status == SPARK_STATUS_OK && memcmp(dest,source,(size_t)page_bytes) == 0);
	assert(SparkKvPageStoreInvalidate(&store,0u,1u) == SPARK_STATUS_OK && store.backing_page_count == 0u);
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
	SparkTestBusyStart();
	for (;;)
	{
		assert(fstat(store.file_descriptor,&info) == 0);
		if ( info.st_blocks == 0 )
			break;
		SparkTestYieldBusy();
	}
#endif
	status = SparkKvPageStoreWriteback(&store,1u,0u,2u,(uintptr_t)source,page_bytes,0u,0u);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreWriteback(&store,1u,0u,2u,(uintptr_t)source,page_bytes,0u,0u);
	}
	assert(status == SPARK_STATUS_OK);
	memset(dest,0,(size_t)page_bytes);
	status = SparkKvPageStoreReadback(&store,1u,2u,(uintptr_t)dest,page_bytes);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreReadback(&store,1u,2u,(uintptr_t)dest,page_bytes);
	}
	assert(status == SPARK_STATUS_OK && memcmp(dest,source,(size_t)page_bytes) == 0);
	SparkKvPageStoreDestroy(&store);
	free(dest);
	free(source);
	free(staging);
	printf("PASS kv memory page store: sparse on open, allocates on write, punches holes on release, rewrites cleanly\n");
}

static void SparkTestKvMemoryStoreParallelMapped(void)
{
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration configuration;
	const uint64_t page_bytes = (2u << 20) + 4096u;
	uint8_t *staging,*source,*dest,digest[SPARK_KV_PAGE_STORE_DIGEST_BYTES],flipped;
	SparkStatus status;
	uint64_t index;
#if defined(__linux__)
	struct stat info;
#endif
	staging = (uint8_t *)malloc((size_t)page_bytes);
	source = (uint8_t *)malloc((size_t)page_bytes);
	dest = (uint8_t *)malloc((size_t)page_bytes);
	assert(staging != 0 && source != 0 && dest != 0);
	for (index=0u; index<page_bytes; index++)
		source[index] = (uint8_t)((index * 37u + 13u) & 0xffu);
	memset(&configuration,0,sizeof(configuration));
	configuration.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	configuration.flags = SPARK_KV_PAGE_STORE_FLAG_MEMORY;
	configuration.logical_page_capacity = 4u;
	configuration.transfer_capacity = 1u;
	configuration.page_bytes = page_bytes;
	configuration.backing_path = "sparkpipe-test-parallel-memory";
	configuration.maximum_backing_bytes = 2u * page_bytes;
	configuration.staging_address = staging;
	configuration.staging_bytes = page_bytes;
	assert(SparkKvPageStoreInitialize(&store,&configuration) == SPARK_STATUS_OK);
#if defined(__linux__)
	assert(fstat(store.file_descriptor,&info) == 0 && info.st_blocks == 0);
#endif
	status = SparkKvPageStoreWriteback(&store,0u,0u,1u,(uintptr_t)source,page_bytes,0u,0u);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreWriteback(&store,0u,0u,1u,(uintptr_t)source,page_bytes,0u,0u);
	}
	assert(status == SPARK_STATUS_OK && store.backing_page_count == 1u);
	assert(SparkKvPageStoreRecordDigest(&store,0u,1u,digest) == SPARK_STATUS_OK);
	memset(dest,0,(size_t)page_bytes);
	status = SparkKvPageStoreReadback(&store,0u,1u,(uintptr_t)dest,page_bytes);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreReadback(&store,0u,1u,(uintptr_t)dest,page_bytes);
	}
	assert(status == SPARK_STATUS_OK && memcmp(dest,source,(size_t)page_bytes) == 0);
	flipped = (uint8_t)(source[(page_bytes * 5u) / 8u + 77u] ^ 0x55u);
	assert(pwrite(store.file_descriptor,&flipped,1u,(off_t)((page_bytes * 5u) / 8u + 77u)) == 1);
	status = SparkKvPageStoreReadback(&store,0u,1u,(uintptr_t)dest,page_bytes);
	while ( status == SPARK_STATUS_BUSY )
	{
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreReadback(&store,0u,1u,(uintptr_t)dest,page_bytes);
	}
	assert(status == SPARK_STATUS_NOT_FOUND && store.read_digest_mismatch_count == 1u && store.backing_page_count == 0u);
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
	SparkTestBusyStart();
	for (;;)
	{
		assert(fstat(store.file_descriptor,&info) == 0);
		if ( info.st_blocks == 0 )
			break;
		SparkTestYieldBusy();
	}
#endif
	SparkKvPageStoreDestroy(&store);
	free(dest);
	free(source);
	free(staging);
	printf("PASS kv memory page store parallel mapped: fused copy+digest round-trips, detects stripe corruption, and punches holes cleanly\n");
}


static void SparkTestKvMemoryCr05Case(uint64_t page_bytes, uint8_t sentinel_byte)
{
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration cfg;
	uint8_t *staging = (uint8_t *)malloc((size_t)page_bytes);
	uint8_t *source = (uint8_t *)malloc((size_t)page_bytes);
	uint8_t *dest = (uint8_t *)malloc((size_t)page_bytes);
	uint8_t *sentinel = (uint8_t *)malloc((size_t)page_bytes);
	SparkStatus status;
	uint64_t i;
	uint8_t bad_byte;
	uint64_t bad_off = (page_bytes * 5u) / 8u + 37u;
	assert(staging != 0 && source != 0 && dest != 0 && sentinel != 0);
	for (i = 0u; i < page_bytes; i++)
		source[i] = (uint8_t)((i * 29u + 11u) & 0xffu);
	memset(dest, sentinel_byte, (size_t)page_bytes);
	memset(sentinel, sentinel_byte, (size_t)page_bytes);
	memset(&cfg, 0, sizeof(cfg));
	cfg.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	cfg.flags = SPARK_KV_PAGE_STORE_FLAG_MEMORY;
	cfg.logical_page_capacity = 8u;
	cfg.transfer_capacity = 1u;
	cfg.page_bytes = page_bytes;
	cfg.maximum_backing_bytes = 6u * page_bytes;
	cfg.backing_path = "sparkpipe-test-cr05-memory";
	cfg.staging_address = staging;
	cfg.staging_bytes = page_bytes;
	assert(SparkKvPageStoreInitialize(&store, &cfg) == SPARK_STATUS_OK);
	status = SparkKvPageStoreWriteback(&store, 0u, 0u, 1u, (uintptr_t)source, page_bytes, 0u, 0u);
	while (status == SPARK_STATUS_BUSY) {
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreWriteback(&store, 0u, 0u, 1u, (uintptr_t)source, page_bytes, 0u, 0u);
	}
	assert(status == SPARK_STATUS_OK && store.backing_page_count == 1u);
	bad_byte = (uint8_t)(source[bad_off] ^ 0xffu);
	assert(pwrite(store.file_descriptor, &bad_byte, 1u, (off_t)bad_off) == 1);
	status = SparkKvPageStoreReadback(&store, 0u, 1u, (uintptr_t)dest, page_bytes);
	while (status == SPARK_STATUS_BUSY) {
		assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
		status = SparkKvPageStoreReadback(&store, 0u, 1u, (uintptr_t)dest, page_bytes);
	}
	assert(status == SPARK_STATUS_NOT_FOUND);
	assert(store.read_digest_mismatch_count == 1u && store.backing_page_count == 0u);
	assert(memcmp(dest, sentinel, (size_t)page_bytes) == 0);
	SparkKvPageStoreDestroy(&store);
	free(sentinel);
	free(dest);
	free(source);
	free(staging);
}

static void SparkTestKvMemoryStoreCr05CallerPreserved(void)
{
	SparkKvPageStore store;
	SparkKvPageStoreConfiguration cfg;
	uint8_t staging[4096];
	uint8_t source[4096];
	const uint32_t valid_list[5] = {0u, 2u, 4u, 5u, 7u};
	uint32_t stack_buf[3] = {0};
	uint32_t *out_p = 0;
	uint32_t out_cnt = 0u;
	uint32_t i;
	SparkTestKvMemoryCr05Case(16384u, 0xa5u);
	SparkTestKvMemoryCr05Case((1u << 20) + 4096u, 0x5au);
	memset(staging, 0, sizeof(staging));
	for (i = 0u; i < sizeof(source); i++)
		source[i] = (uint8_t)((i * 7u + 3u) & 0xffu);
	memset(&cfg, 0, sizeof(cfg));
	cfg.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
	cfg.flags = SPARK_KV_PAGE_STORE_FLAG_MEMORY;
	cfg.logical_page_capacity = 8u;
	cfg.transfer_capacity = 1u;
	cfg.page_bytes = sizeof(source);
	cfg.maximum_backing_bytes = 6u * sizeof(source);
	cfg.backing_path = "sparkpipe-test-cr05-valid-window";
	cfg.staging_address = staging;
	cfg.staging_bytes = sizeof(staging);
	assert(SparkKvPageStoreInitialize(&store, &cfg) == SPARK_STATUS_OK);
	for (i = 0u; i < 5u; i++) {
		SparkStatus st = SparkKvPageStoreWriteback(
			&store, valid_list[i], 0u, 1u, (uintptr_t)source, sizeof(source), 0u, 0u);
		while (st == SPARK_STATUS_BUSY) {
			assert(SparkKvPageStoreWaitForTransfers(&store) == SPARK_STATUS_OK);
			st = SparkKvPageStoreWriteback(
				&store, valid_list[i], 0u, 1u, (uintptr_t)source, sizeof(source), 0u, 0u);
		}
		assert(st == SPARK_STATUS_OK);
	}
	assert(SparkKvPageStoreListValidPages(&store, 8u, stack_buf, 3u, &out_p, &out_cnt) == SPARK_STATUS_OK);
	assert(out_p == stack_buf && out_cnt == 3u);
	assert(out_p[0] == 0u && out_p[1] == 2u && out_p[2] == 4u);
	assert(SparkKvPageStoreListValidPages(&store, 8u, stack_buf, 3u, &out_p, &out_cnt) == SPARK_STATUS_OK);
	assert(out_p == stack_buf && out_cnt == 3u);
	assert(out_p[0] == 0u && out_p[1] == 5u && out_p[2] == 7u);
	SparkKvPageStoreDestroy(&store);
	printf("PASS kv memory page store CR-05: staging verifies digest before caller write (<1MiB & >=1MiB) and zero-heap valid scan wraps cleanly\n");
}

static void SparkTestPrefixCacheFastPathAndHighWater(void)
{
	const uint32_t entry_count = 65536u,block_tokens = 256u,blocks_committed = 32u,prompt_tokens = blocks_committed * block_tokens;
	SparkPrefixCache cache,imported;
	SparkPrefixCacheConfiguration config = {0};
	SparkPrefixCacheEntry *entries = (SparkPrefixCacheEntry *)calloc(entry_count,sizeof(*entries));
	SparkPrefixCacheEntry *imported_entries = (SparkPrefixCacheEntry *)calloc(entry_count,sizeof(*imported_entries));
	SparkPrefixCacheSequenceBinding bindings[48],imported_bindings[48];
	SparkPrefixCacheCommittedRecord records[64];
	SparkPrefixCacheLookup lookup,probe;
	uint32_t *entry_heads = (uint32_t *)malloc(entry_count * sizeof(*entry_heads));
	uint32_t *imported_entry_heads = (uint32_t *)malloc(entry_count * sizeof(*imported_entry_heads));
	uint32_t lookup_heads[64],sequence_heads[64],imported_lookup_heads[64],imported_sequence_heads[64];
	uint32_t *tokens = (uint32_t *)malloc((prompt_tokens + 64u) * sizeof(*tokens));
	uint32_t count = 0u,added = 0u,skipped = 0u,index,mid_resume = 31u * block_tokens + 127u;
	struct timespec before,after;
	double export_ms;
	assert(entries != 0 && imported_entries != 0 && entry_heads != 0 && imported_entry_heads != 0 && tokens != 0);
	for (index=0u; index<prompt_tokens + 64u; index++)
		tokens[index] = 10000u + index * 3u;
	config.abi_version = SPARK_PREFIX_CACHE_ABI_VERSION;
	config.descriptor_bytes = SPARK_PREFIX_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	config.block_token_count = block_tokens;
	config.entry_count = config.logical_block_count = entry_count;
	config.sequence_binding_count = 48u;
	config.entries = entries;
	config.sequence_bindings = bindings;
	config.entry_hash_bucket_count = entry_count;
	config.binding_hash_bucket_count = 64u;
	config.entry_hash_bucket_heads = entry_heads;
	config.binding_lookup_hash_bucket_heads = lookup_heads;
	config.binding_sequence_hash_bucket_heads = sequence_heads;
	assert(SparkPrefixCacheInitialize(&cache,&config) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,mid_resume,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == mid_resume);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,mid_resume) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheCommitPrompt(&cache,1u,tokens,prompt_tokens,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == prompt_tokens);
	assert(SparkPrefixCacheMarkResume(&cache,tokens,16u * block_tokens) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheProbePrompt(&cache,2u,tokens,prompt_tokens + 64u,&probe) == SPARK_STATUS_OK && probe.matched_token_count == prompt_tokens && probe.matched_block_count == blocks_committed);
	assert(SparkPrefixCacheLookupPrompt(&cache,2u,tokens,prompt_tokens + 64u,&lookup) == SPARK_STATUS_CAPACITY_EXCEEDED);
	for (index=0u; index<blocks_committed + 1u; index++)
		assert(entries[index].reference_count == (entries[index].token_count == 127u ? 0u : 1u));
	assert(SparkPrefixCacheReleaseSequence(&cache,1u) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheLookupPrompt(&cache,2u,tokens,prompt_tokens + 64u,&lookup) == SPARK_STATUS_OK);
	assert(lookup.matched_token_count == prompt_tokens && lookup.matched_block_count == blocks_committed && lookup.logical_block_index == probe.logical_block_index);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,prompt_tokens + 64u) == mid_resume);
	assert(SparkPrefixCacheResumeTokenCount(&cache,tokens,20u * block_tokens) == 16u * block_tokens);
	assert(SparkPrefixCacheReleaseSequence(&cache,2u) == SPARK_STATUS_OK);
	assert(clock_gettime(CLOCK_MONOTONIC,&before) == 0);
	assert(SparkPrefixCacheExportCommitted(&cache,records,64u,&count) == SPARK_STATUS_OK && count == blocks_committed + 1u);
	assert(clock_gettime(CLOCK_MONOTONIC,&after) == 0);
	export_ms = ((double)(after.tv_sec - before.tv_sec) * 1000.0) + ((double)(after.tv_nsec - before.tv_nsec) / 1e6);
	config.entries = imported_entries;
	config.sequence_bindings = imported_bindings;
	config.entry_hash_bucket_heads = imported_entry_heads;
	config.binding_lookup_hash_bucket_heads = imported_lookup_heads;
	config.binding_sequence_hash_bucket_heads = imported_sequence_heads;
	assert(SparkPrefixCacheInitialize(&imported,&config) == SPARK_STATUS_OK);
	assert(SparkPrefixCacheImportCommitted(&imported,records,0u,&added,&skipped) == SPARK_STATUS_OK && added == 0u && skipped == 0u);
	assert(SparkPrefixCacheImportCommitted(&imported,records,count,&added,&skipped) == SPARK_STATUS_OK && added == count && skipped == 0u);
	assert(SparkPrefixCacheLookupPrompt(&imported,3u,tokens,prompt_tokens + 64u,&lookup) == SPARK_STATUS_OK && lookup.matched_token_count == prompt_tokens);
	assert(SparkPrefixCacheResumeTokenCount(&imported,tokens,prompt_tokens + 64u) == mid_resume);
	assert(SparkPrefixCacheReleaseSequence(&imported,3u) == SPARK_STATUS_OK);
	printf("PASS prefix cache fast path: 256-token 8K lookup+rollback, intra-block O(B) resume, 65536-entry high-water export in %.3f ms\n",export_ms);
	free(tokens);
	free(imported_entry_heads);
	free(entry_heads);
	free(imported_entries);
	free(entries);
}

static void SparkTestKvPageCacheExportResidentOrder(void)
{
	const uint32_t capacity = 65536u,resident_capacity = 8u,block_tokens = 4u;
	SparkKvCacheArena arena,adopted_arena;
	SparkKvCacheConfiguration arena_config = {0};
	SparkKvPageCache cache,adopted;
	SparkKvPageCacheConfiguration cache_config = {0};
	SparkKvCacheBlock *blocks = (SparkKvCacheBlock *)calloc(capacity,sizeof(*blocks));
	SparkKvCacheBlock *adopted_blocks = (SparkKvCacheBlock *)calloc(capacity,sizeof(*adopted_blocks));
	SparkKvPageCacheEntry *entries = (SparkKvPageCacheEntry *)calloc(capacity,sizeof(*entries));
	SparkKvPageCacheEntry *adopted_entries = (SparkKvPageCacheEntry *)calloc(capacity,sizeof(*adopted_entries));
	SparkKvPageCacheSequence sequences[4],adopted_sequences[4];
	uint32_t *heads = (uint32_t *)malloc(capacity * sizeof(*heads));
	uint32_t *adopted_heads = (uint32_t *)malloc(capacity * sizeof(*adopted_heads));
	uint32_t *by_page = (uint32_t *)malloc(capacity * sizeof(*by_page));
	uint32_t *adopted_by_page = (uint32_t *)malloc(capacity * sizeof(*adopted_by_page));
	uint32_t resident_slots[8],adopted_resident_slots[8],count = 0u,adopted_count = 0u,page,child_a_rec = UINT32_MAX;
	uint8_t device[8u * SPARK_TEST_BLOCK_BYTES];
	SparkKvPageCacheResidentRecord records[8];
	SparkModelDriverCacheLane lane;
	SparkModelDriverCacheIdentity id_root,id_a,id_a2,id_b,id_priv_child;
	struct timespec before,after;
	double export_ms;
	assert(blocks != 0 && adopted_blocks != 0 && entries != 0 && adopted_entries != 0 && heads != 0 && adopted_heads != 0 && by_page != 0 && adopted_by_page != 0);
	arena_config.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	arena_config.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	arena_config.logical_block_count = capacity;
	arena_config.resident_block_capacity = resident_capacity;
	arena_config.block_token_count = block_tokens;
	arena_config.layer_count = arena_config.kv_head_count = arena_config.bytes_per_scalar = 1u;
	arena_config.head_dim = SPARK_TEST_BLOCK_BYTES;
	arena_config.key_block_stride_bytes = SPARK_TEST_BLOCK_BYTES;
	arena_config.key_device_base = device;
	arena_config.blocks = blocks;
	arena_config.resident_slot_logical_block_indices = resident_slots;
	assert(SparkKvCacheArenaInitialize(&arena,&arena_config) == SPARK_STATUS_OK);
	cache_config.abi_version = SPARK_KV_PAGE_CACHE_ABI_VERSION;
	cache_config.descriptor_bytes = SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES;
	cache_config.sequence_capacity = 4u;
	cache_config.entry_capacity = cache_config.hash_bucket_count = capacity;
	cache_config.kv_cache_arena = &arena;
	cache_config.entries = entries;
	cache_config.sequences = sequences;
	cache_config.hash_bucket_heads = heads;
	cache_config.entry_indices_by_logical_page = by_page;
	assert(SparkKvPageCacheInitialize(&cache,&cache_config) == SPARK_STATUS_OK);
	SparkTestKvIdentity(&id_root,11u);
	SparkTestKvIdentity(&id_a,22u);
	SparkTestKvIdentity(&id_a2,33u);
	SparkTestKvIdentity(&id_b,44u);
	SparkTestKvIdentity(&id_priv_child,55u);
	SparkTestKvPageLane(&lane,1u,0u,0u,4u);
	SparkTestKvPagePublish(&lane,4u,11u);
	assert(SparkKvPageCacheBeginLane(&cache,&lane,&page) == SPARK_STATUS_OK && SparkKvPageCacheCompleteLane(&cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,1u,0u,4u,8u);
	SparkTestKvPagePublish(&lane,8u,22u);
	assert(SparkKvPageCacheBeginLane(&cache,&lane,&page) == SPARK_STATUS_OK && SparkKvPageCacheCompleteLane(&cache,&lane) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,1u,0u,8u,12u);
	SparkTestKvPagePublish(&lane,12u,33u);
	assert(SparkKvPageCacheBeginLane(&cache,&lane,&page) == SPARK_STATUS_OK && SparkKvPageCacheCompleteLane(&cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&cache,0u,1u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,2u,1u,4u,8u);
	SparkTestKvPagePrefix(&lane,4u,11u);
	SparkTestKvPagePublish(&lane,8u,44u);
	assert(SparkKvPageCacheBeginLane(&cache,&lane,&page) == SPARK_STATUS_OK && SparkKvPageCacheCompleteLane(&cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&cache,1u,2u) == SPARK_STATUS_OK);
	SparkTestKvPageLane(&lane,3u,2u,0u,8u);
	SparkTestKvPagePublish(&lane,8u,55u);
	assert(SparkKvPageCacheBeginLane(&cache,&lane,&page) == SPARK_STATUS_OK && SparkKvPageCacheCompleteLane(&cache,&lane) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheReleaseLane(&cache,2u,3u) == SPARK_STATUS_OK);
	assert(clock_gettime(CLOCK_MONOTONIC,&before) == 0);
	assert(SparkKvPageCacheExportResident(&cache,records,8u,&count) == SPARK_STATUS_OK && count == 4u);
	assert(clock_gettime(CLOCK_MONOTONIC,&after) == 0);
	export_ms = ((double)(after.tv_sec - before.tv_sec) * 1000.0) + ((double)(after.tv_nsec - before.tv_nsec) / 1e6);
	assert(records[0].page_count == 1u && records[0].parent_record == SPARK_KV_PAGE_CACHE_NO_INDEX && memcmp(&records[0].identity,&id_root,sizeof(id_root)) == 0);
	assert(records[1].page_count == 2u && records[1].parent_record == 0u && records[2].page_count == 2u && records[2].parent_record == 0u);
	if ( memcmp(&records[1].identity,&id_a,sizeof(id_a)) == 0 )
		child_a_rec = 1u;
	else if ( memcmp(&records[2].identity,&id_a,sizeof(id_a)) == 0 )
		child_a_rec = 2u;
	assert(child_a_rec == 1u || child_a_rec == 2u);
	assert(records[3].page_count == 3u && records[3].parent_record == child_a_rec && memcmp(&records[3].identity,&id_a2,sizeof(id_a2)) == 0);
	arena_config.blocks = adopted_blocks;
	arena_config.resident_slot_logical_block_indices = adopted_resident_slots;
	assert(SparkKvCacheArenaInitialize(&adopted_arena,&arena_config) == SPARK_STATUS_OK);
	cache_config.kv_cache_arena = &adopted_arena;
	cache_config.entries = adopted_entries;
	cache_config.sequences = adopted_sequences;
	cache_config.hash_bucket_heads = adopted_heads;
	cache_config.entry_indices_by_logical_page = adopted_by_page;
	assert(SparkKvPageCacheInitialize(&adopted,&cache_config) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheAdoptResident(&adopted,records,count,&adopted_count) == SPARK_STATUS_OK && adopted_count == 4u);
	assert(SparkKvPageCachePrefixReady(&adopted,&id_root,4u) == 1u && SparkKvPageCachePrefixReady(&adopted,&id_a,8u) == 1u &&
		SparkKvPageCachePrefixReady(&adopted,&id_a2,12u) == 1u && SparkKvPageCachePrefixReady(&adopted,&id_b,8u) == 1u &&
		SparkKvPageCachePrefixReady(&adopted,&id_priv_child,8u) == 0u);
	printf("PASS kv page cache O(resident) export: 65536-entry sparse export+adopt preserved parent chains and skipped private ancestry in %.3f ms\n",export_ms);
	free(adopted_by_page);
	free(by_page);
	free(adopted_heads);
	free(heads);
	free(adopted_entries);
	free(entries);
	free(adopted_blocks);
	free(blocks);
}

static void SparkTestKvBatchEvictTopKExact(void)
{
	SparkKvCacheArena arena;
	SparkKvCacheConfiguration cfg;
	SparkKvCacheBlock blocks[80];
	uint32_t slots[80];
	uint32_t ids[80];
	uint32_t evicted = 0u;
	memset(&arena, 0, sizeof(arena));
	memset(&cfg, 0, sizeof(cfg));
	memset(blocks, 0, sizeof(blocks));
	cfg.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	cfg.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	cfg.block_token_count = 16u;
	cfg.layer_count = 1u;
	cfg.kv_head_count = 1u;
	cfg.head_dim = 16u;
	cfg.bytes_per_scalar = 2u;
	cfg.logical_block_count = 80u;
	cfg.resident_block_capacity = 80u;
	cfg.key_block_stride_bytes = 64u;
	cfg.key_device_base = (void *)(uintptr_t)0x10000u;
	cfg.blocks = blocks;
	cfg.resident_slot_logical_block_indices = slots;
	assert(SparkKvCacheArenaInitialize(&arena, &cfg) == SPARK_STATUS_OK);
	arena.eviction_policy = SPARK_KV_CACHE_EVICTION_POLICY_REUSE_VALUE;
	for (uint32_t i = 0u; i < 80u; ++i) {
		uint32_t order = (i * 37u) % 80u;
		assert(SparkKvArenaAcquireBlock(&arena, &ids[i]) == SPARK_STATUS_OK);
		assert(SparkKvArenaMarkResident(&arena, ids[i]) == SPARK_STATUS_OK);
		blocks[ids[i]].keep_priority = (uint16_t)(1u + (order % 10u));
		blocks[ids[i]].last_used_epoch = 100u + order;
		blocks[ids[i]].flags &= ~SPARK_KV_CACHE_BLOCK_FLAG_DIRTY;
		blocks[ids[i]].flags |= SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID;
	}
	assert(SparkKvArenaTrimBlocks(&arena, 0, 0u, 72u, &evicted) == SPARK_STATUS_OK);
	assert(evicted == 8u && arena.resident_block_count == 72u);
	for (uint32_t i = 0u; i < 80u; ++i) {
		uint32_t res_i = (blocks[ids[i]].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u;
		for (uint32_t j = 0u; j < 80u; ++j) {
			uint32_t res_j = (blocks[ids[j]].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u;
			if (!res_i && res_j)
				assert(blocks[ids[i]].keep_priority <= blocks[ids[j]].keep_priority);
		}
	}
	printf("PASS kv arena batch top-K REUSE_VALUE eviction selects exact lowest-keepness victims\n");
}

int main(void)
{
	int32_t status;
	status = SparkTestKvPinnedReclamation();
	if ( status == 0 )
		status = SparkTestKvCheckpointEviction();
	if ( status == 0 )
		status = SparkTestKvPageStoreReadback();
	if ( status == 0 )
		status = SparkTestKvPageStoreDigestMismatch();
	if ( status == 0 )
		status = SparkTestKvPinnedTableUsesPhysicalMapping();
	if ( status == 0 )
		status = SparkTestKvPinnedTableFailurePreservesOtherOwners();
	if ( status == 0 )
		status = SparkTestKvPagePinnedTransaction();
	if ( status == 0 )
		status = SparkTestKvTransactionsRollbackBatch();
	if ( status == 0 )
		status = SparkTestKvTransactionsRejectStaleAndInFlight();
	if ( status == 0 )
		status = SparkTestKvTransactionsPartialCompletionFailure();
	if ( status == 0 )
		status = SparkTestKvTransactionsChunkedPrefill(SPARK_TEST_BLOCK_TOKENS);
	if ( status == 0 )
		status = SparkTestKvTransactionsChunkedPrefill(2u);
	if ( status != 0 )
		fprintf(stderr,"kv transaction test status=%d\n",(int)status);
	if ( status != 0 )
		return(-status);
	SparkTestKvPageCacheVerifyCommitsKept();
	SparkTestKvPageCachePublishAfterAlignedVerify();
	SparkTestKvPageCachePublishesPartialPrefix();
	SparkTestKvPageCachePartialBranches(1u);
	SparkTestKvPageCachePartialBranches(2u);
	SparkTestKvPageCachePartialBranches(3u);
	SparkTestKvPageCachePartialBranches(5u);
	SparkTestKvPageCachePartialBranches(6u);
	SparkTestKvPageCachePartialBranches(7u);
	SparkTestKvResetTransactions();
	SparkTestKvResetPrefixChains();
	SparkTestKvLogicalBlocksReuseBoundedResidentSlots();
	SparkTestKvEvictionBackpressurePreservesResidentOwner();
	SparkTestKvParkFailureKeepsPage();
	SparkTestKvParkRanksPriorityThenDeadline();
	SparkTestKvSharedBlocksLiveOutsideTheSlots();
	SparkTestKvEvictionInternalErrorStaysLoud();
	SparkTestKvPageStoreFullDiskKeepsPagesAndRecovers();
	SparkTestKvParkSupersededByWrite();
	SparkTestKvRestoredPageRewritten();
	SparkTestKvFailedParkKeepsPage();
	SparkTestKvCopyOnWriteRequiresDeviceCopy();
	SparkTestKvDeferredDestinationFree();
	SparkTestKvBackingFullIsRelieved();
	SparkTestKvBackingFullQueuesNewWork();
	SparkTestKvParkStallDegradesToRecompute();
	SparkTestKvAdmissionStampsKeepRank();
	SparkTestKvClaimWithRederivedDeadline();
	SparkTestKvSharedPrefixAcrossCaches();
	SparkTestKvPageStoreRetiredWriteFailureReachesEvictor();
	SparkTestKvLogicalBlockFreeListReusesReleasedHead();
	SparkTestKvFramePinProtectsResidentBlock();
	SparkTestKvUnassignedResidentCapacityOwnership();
	SparkTestKvUnassignedOwnershipEvictsReusableResident();
	SparkTestKvConcurrentOwnershipSaturatesExactly();
	SparkTestKvPrefetchUsesReservedDeviceSlot();
	SparkTestKvOverlappingPrefetchReservationsAreReferenceCounted();
	SparkTestKvCancelledPrefetchReleasesDeviceSlot();
	SparkTestKvPrefetchCursorOwnsPlanChunking();
	SparkTestKvPageStoreWritesDirtyOnceAndRestores();
	SparkTestKvPageStoreInvalidationWaitsForTransfer();
	SparkTestKvPageStoreDirectIoContract();
	SparkTestKvPageStoreFailedPrefetchCancelsReservation();
	SparkTestPrefixCacheReusesCommittedLogicalBlocks();
	SparkTestPrefixCacheResumePoints();
	SparkTestPrefixCacheImportScale();
	SparkTestPrefixCacheResumeInsideLastBlock();
	SparkTestPrefixCacheResumeInsideEarlierBlock();
	SparkTestPrefixCacheRetention();
	SparkTestPrefixCacheResumeSuperseded();
	SparkTestPrefixCachePartialPublication();
	SparkTestPrefixCacheCommitAfterMatchesFullCommit();
	SparkTestPrefixCacheTombstone(0u);
	SparkTestPrefixCacheTombstone(1u);
	SparkTestKvPageCacheSharesImmutableChains();
	SparkTestKvPageCacheDeduplicatesAndRequiresRelease();
	SparkTestKvPageCacheRejectsMissingPrefix();
	SparkTestKvPageCacheNonMutatingResolutionAndDemand();
	SparkTestKvPageCachePrefetchAndBeginAreTransactional();
	SparkTestKvPageCacheReclaimsColdPrefixUnderPressure();
	SparkTestKvPageCacheMultiBlockSpan();
	SparkTestKvPageCacheSpanKeepsLivePagesResident();
	SparkTestKvPageCacheSpanBlockIdentities();
	SparkTestKvPageCacheReclaimsLogicalPageWhenPoolIsFull();
	SparkTestKvPageCacheUnreadPrefixIsDropped();
	SparkTestKvPageCacheDeduplicatedPublishIsARead();
	SparkTestKvEmptyLaneRejectsWithoutBusy();
	SparkTestKvMemoryStoreSparseAndPunchHole();
	SparkTestKvMemoryStoreParallelMapped();
	SparkTestKvMemoryStoreCr05CallerPreserved();
	SparkTestPrefixCacheFastPathAndHighWater();
	SparkTestKvPageCacheExportResidentOrder();
	SparkTestKvBatchEvictTopKExact();
	return(0);
}
