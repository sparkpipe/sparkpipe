#include <assert.h>
#include <math.h>
#include <stdint.h>

#include "sparkpipe/spark_bitpack.h"
#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_kv_page_cache.h"
#include "sparkpipe/spark_speculation_tree_frame.h"

static float SparkTestBf16ToF32(uint16_t raw)
{
	SparkBitpackF32 f;
	f.raw = (uint32_t)raw * 65536u;
	return f.value;
}

static void SparkTestBf16OrderAndTieBreak(void)
{
	uint16_t samples[] = {0xFF80u, 0xC120u, 0xBF80u, 0x8001u, 0x8000u, 0x0000u, 0x0001u, 0x3F80u, 0x4120u, 0x7F80u};
	uint32_t count = (uint32_t)(sizeof(samples) / sizeof(samples[0]));
	uint32_t i;
	uint32_t nan_key = SparkBitpackPackBf16(0x7FC0u, 0u);
	uint32_t ninf_key = SparkBitpackPackBf16(0xFF80u, 100u);
	assert(nan_key > 0u);
	assert(ninf_key > nan_key);
	assert(SparkBitpackPackBf16(0x8000u, 5u) > SparkBitpackPackBf16(0x0000u, 6u));
	assert(SparkBitpackPackBf16(0x0000u, 5u) > SparkBitpackPackBf16(0x8000u, 6u));
	for ( i = 0u; i + 1u < count; ++i ) {
		float a = SparkTestBf16ToF32(samples[i]);
		float b = SparkTestBf16ToF32(samples[i + 1u]);
		uint32_t ka = SparkBitpackPackBf16(samples[i], 10u);
		uint32_t kb = SparkBitpackPackBf16(samples[i + 1u], 10u);
		if ( a < b )
			assert(ka < kb);
		else
			assert(ka == kb);
	}
	for ( i = 0u; i < count; ++i ) {
		uint32_t lo = SparkBitpackPackBf16(samples[i], 7u);
		uint32_t hi = SparkBitpackPackBf16(samples[i], 8u);
		assert(lo > hi);
		assert(SparkBitpackUnpackIndex32(lo) == 7u);
		assert(SparkBitpackUnpackIndex32(hi) == 8u);
	}
}

static void SparkTestF32OrderAndTieBreak(void)
{
	float vals[] = {-INFINITY, -100.5f, -1.0f, -1e-38f, -0.0f, 0.0f, 1e-38f, 1.0f, 100.5f, INFINITY};
	uint32_t count = (uint32_t)(sizeof(vals) / sizeof(vals[0]));
	uint32_t i;
	uint64_t nan_k = SparkBitpackPackF32(NAN, 0u);
	uint64_t ninf_k = SparkBitpackPackF32(-INFINITY, 999u);
	assert(nan_k > 0u);
	assert(ninf_k > nan_k);
	for ( i = 0u; i + 1u < count; ++i ) {
		uint64_t ka = SparkBitpackPackF32(vals[i], 42u);
		uint64_t kb = SparkBitpackPackF32(vals[i + 1u], 42u);
		if ( vals[i] < vals[i + 1u] )
			assert(ka < kb);
		else
			assert(ka == kb);
	}
	assert(SparkBitpackPackF32(1.5f, 3u) > SparkBitpackPackF32(1.5f, 4u));
	assert(SparkBitpackUnpackIndex64(SparkBitpackPackF32(1.5f, 123456u)) == 123456u);
}

static void SparkTestPackedHostStructSizes(void)
{
	SparkKvCacheBlock block;
	SparkKvPageCacheEntry entry;
	assert(sizeof(SparkSpeculationTreeRow) == 16u);
	assert(sizeof(SparkKvCacheBlock) <= 80u);
	assert(sizeof(SparkKvPageCacheEntry) <= 88u);
	block.flags = SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT;
	block.keep_priority = 7u;
	assert(block.flags == (SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED | SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT));
	assert(block.keep_priority == 7u);
	entry.flags = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID | SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED;
	entry.priority = 10u;
	entry.state_mark = 65535u;
	assert(entry.flags == (SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID | SPARK_KV_PAGE_CACHE_ENTRY_FLAG_REUSED));
	assert(entry.priority == 10u);
	assert(entry.state_mark == 65535u);
}

int main(void)
{
	SparkTestBf16OrderAndTieBreak();
	SparkTestF32OrderAndTieBreak();
	SparkTestPackedHostStructSizes();
	return 0;
}
