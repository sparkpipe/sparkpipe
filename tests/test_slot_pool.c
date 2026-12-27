#include "sparkpipe/spark_slot_pool.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t next_u32(uint32_t *state)
{
	*state = (*state * 1664525u) + 1013904223u;
	return(*state);
}

static void check_slot_set_wrap(void)
{
	uint64_t words[SPARK_SLOT_POOL_WORDS(130u)];
	SparkSlotSet set;
	SparkSlotSetInit(&set,130u,words);
	assert(SparkSlotSetCount(&set) == 0u);
	assert(SparkSlotSetNext(&set,0u) == SPARK_SLOT_POOL_NONE);
	assert(SparkSlotSetNextWrap(&set,0u) == SPARK_SLOT_POOL_NONE);
	assert(SparkSlotSetAdd(&set,130u) == 0u);
	assert(SparkSlotSetAdd(&set,0u) == 1u);
	assert(SparkSlotSetAdd(&set,0u) == 0u);
	assert(SparkSlotSetAdd(&set,63u) == 1u);
	assert(SparkSlotSetAdd(&set,64u) == 1u);
	assert(SparkSlotSetAdd(&set,129u) == 1u);
	assert(SparkSlotSetCount(&set) == 4u);
	assert(SparkSlotSetNext(&set,0u) == 0u);
	assert(SparkSlotSetNext(&set,1u) == 63u);
	assert(SparkSlotSetNext(&set,64u) == 64u);
	assert(SparkSlotSetNext(&set,65u) == 129u);
	assert(SparkSlotSetNext(&set,130u) == SPARK_SLOT_POOL_NONE);
	assert(SparkSlotSetNextWrap(&set,65u) == 129u);
	assert(SparkSlotSetNextWrap(&set,130u) == 0u);
	assert(SparkSlotSetRemove(&set,0u) == 1u);
	assert(SparkSlotSetRemove(&set,0u) == 0u);
	assert(SparkSlotSetNextWrap(&set,130u) == 63u);
	assert(SparkSlotSetNextWrap(&set,129u) == 129u);
	assert(SparkSlotSetRemove(&set,129u) == 1u);
	assert(SparkSlotSetNextWrap(&set,65u) == 63u);
	assert(SparkSlotSetCount(&set) == 2u);
}

static void check_pool_differential(uint32_t capacity, uint32_t iterations)
{
	uint32_t *next_free = (uint32_t *)malloc((size_t)(capacity != 0u ? capacity : 1u) * sizeof(*next_free));
	uint64_t *active_words = (uint64_t *)calloc(capacity != 0u ? SPARK_SLOT_POOL_WORDS(capacity) : 1u,sizeof(*active_words));
	uint8_t *expected = (uint8_t *)calloc(capacity != 0u ? capacity : 1u,sizeof(*expected));
	SparkSlotPool pool;
	uint32_t expected_count = 0u,step,slot,found,state = 0x51a7u ^ capacity;
	assert(next_free != 0 && active_words != 0 && expected != 0);
	SparkSlotPoolInit(&pool,capacity,next_free,active_words);
	assert(SparkSlotPoolActiveCount(&pool) == 0u);
	assert(SparkSlotPoolNextActive(&pool,0u) == SPARK_SLOT_POOL_NONE);
	if ( capacity == 0u ) {
		assert(SparkSlotPoolAcquire(&pool,&slot) == 0u);
		assert(SparkSlotPoolRelease(&pool,0u) == 0u);
		free(next_free); free(active_words); free(expected);
		return;
	}
	for (step = 0u; step < iterations; step++) {
		uint32_t action = next_u32(&state) % 3u;
		if ( action != 0u ) {
			uint32_t ok = SparkSlotPoolAcquire(&pool,&slot);
			if ( expected_count == capacity ) {
				assert(ok == 0u);
			} else {
				assert(ok == 1u && slot < capacity && expected[slot] == 0u);
				expected[slot] = 1u;
				expected_count++;
				assert(SparkSlotPoolIsActive(&pool,slot) == 1u);
			}
		} else {
			uint32_t target = next_u32(&state) % capacity;
			uint32_t ok = SparkSlotPoolRelease(&pool,target);
			if ( expected[target] != 0u ) {
				assert(ok == 1u);
				expected[target] = 0u;
				expected_count--;
				assert(SparkSlotPoolIsActive(&pool,target) == 0u);
			} else {
				assert(ok == 0u);
			}
		}
		assert(SparkSlotPoolActiveCount(&pool) == expected_count);
		if ( (step % 17u) == 0u ) {
			uint32_t iter = SparkSlotPoolNextActive(&pool,0u);
			uint32_t seen = 0u;
			for (found = 0u; found < capacity; found++) {
				if ( expected[found] != 0u ) {
					assert(iter == found);
					seen++;
					iter = SparkSlotPoolNextActive(&pool,iter + 1u);
				}
			}
			assert(iter == SPARK_SLOT_POOL_NONE && seen == expected_count);
		}
	}
	for (slot = SparkSlotPoolNextActive(&pool,0u); slot != SPARK_SLOT_POOL_NONE; slot = SparkSlotPoolNextActive(&pool,slot + 1u)) {
		assert(expected[slot] == 1u);
		assert(SparkSlotPoolRelease(&pool,slot) == 1u);
		expected[slot] = 0u;
		expected_count--;
	}
	assert(expected_count == 0u && SparkSlotPoolActiveCount(&pool) == 0u);
	free(next_free);
	free(active_words);
	free(expected);
}

int main(void)
{
	check_slot_set_wrap();
	check_pool_differential(0u,16u);
	check_pool_differential(1u,64u);
	check_pool_differential(63u,512u);
	check_pool_differential(64u,512u);
	check_pool_differential(65u,512u);
	check_pool_differential(256u,2048u);
	check_pool_differential(1027u,4096u);
	puts("PASS slot pool: O(1) acquire/release, active bitset iteration, wrap-around and bounds");
	return(0);
}
