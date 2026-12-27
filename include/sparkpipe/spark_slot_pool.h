#pragma once
#include <stdint.h>
#include <string.h>

#define SPARK_SLOT_POOL_NONE UINT32_MAX
#define SPARK_SLOT_POOL_WORDS(capacity) (((capacity) + 63u) / 64u)

typedef struct SparkSlotSet {
	uint32_t capacity;
	uint32_t count;
	uint64_t *words;
} SparkSlotSet;

typedef struct SparkSlotPool {
	uint32_t capacity;
	uint32_t free_head;
	uint32_t *next_free;
	SparkSlotSet active;
} SparkSlotPool;

static inline void SparkSlotSetInit(SparkSlotSet *set, uint32_t capacity, uint64_t *words)
{
	if ( set == 0 ) return;
	set->capacity = capacity;
	set->count = 0u;
	set->words = words;
	if ( capacity != 0u && words != 0 )
		memset(words,0,(size_t)SPARK_SLOT_POOL_WORDS(capacity) * sizeof(*words));
}

static inline uint32_t SparkSlotSetContains(const SparkSlotSet *set, uint32_t slot)
{
	uint32_t word_index;
	uint64_t bit;
	if ( set == 0 || set->words == 0 || slot >= set->capacity ) return(0u);
	word_index = slot / 64u;
	bit = UINT64_C(1) << (slot % 64u);
	return((set->words[word_index] & bit) != 0u ? 1u : 0u);
}

static inline uint32_t SparkSlotSetAdd(SparkSlotSet *set, uint32_t slot)
{
	uint32_t word_index;
	uint64_t bit;
	if ( set == 0 || set->words == 0 || slot >= set->capacity ) return(0u);
	word_index = slot / 64u;
	bit = UINT64_C(1) << (slot % 64u);
	if ( (set->words[word_index] & bit) != 0u ) return(0u);
	set->words[word_index] |= bit;
	set->count++;
	return(1u);
}

static inline uint32_t SparkSlotSetRemove(SparkSlotSet *set, uint32_t slot)
{
	uint32_t word_index;
	uint64_t bit;
	if ( set == 0 || set->words == 0 || slot >= set->capacity ) return(0u);
	word_index = slot / 64u;
	bit = UINT64_C(1) << (slot % 64u);
	if ( (set->words[word_index] & bit) == 0u ) return(0u);
	set->words[word_index] &= ~bit;
	set->count--;
	return(1u);
}

static inline uint32_t SparkSlotSetCount(const SparkSlotSet *set)
{
	return(set != 0 ? set->count : 0u);
}

static inline uint32_t SparkSlotSetNext(const SparkSlotSet *set, uint32_t start)
{
	uint32_t word_count,word_index,slot;
	uint64_t word;
	if ( set == 0 || set->words == 0 || set->count == 0u || start >= set->capacity )
		return(SPARK_SLOT_POOL_NONE);
	word_count = SPARK_SLOT_POOL_WORDS(set->capacity);
	word_index = start / 64u;
	word = set->words[word_index] & (~UINT64_C(0) << (start % 64u));
	for (;;) {
		if ( word != 0u ) {
			slot = (word_index * 64u) + (uint32_t)__builtin_ctzll(word);
			return(slot < set->capacity ? slot : SPARK_SLOT_POOL_NONE);
		}
		word_index++;
		if ( word_index >= word_count ) return(SPARK_SLOT_POOL_NONE);
		word = set->words[word_index];
	}
}

static inline uint32_t SparkSlotSetNextWrap(const SparkSlotSet *set, uint32_t start)
{
	uint32_t found;
	if ( set == 0 || set->words == 0 || set->count == 0u || set->capacity == 0u )
		return(SPARK_SLOT_POOL_NONE);
	if ( start >= set->capacity ) start = 0u;
	found = SparkSlotSetNext(set,start);
	if ( found != SPARK_SLOT_POOL_NONE || start == 0u ) return(found);
	return(SparkSlotSetNext(set,0u));
}

static inline void SparkSlotPoolInit(SparkSlotPool *pool, uint32_t capacity, uint32_t *next_free, uint64_t *active_words)
{
	uint32_t index;
	if ( pool == 0 ) return;
	pool->capacity = capacity;
	pool->next_free = next_free;
	SparkSlotSetInit(&pool->active,capacity,active_words);
	if ( capacity == 0u || next_free == 0 ) {
		pool->free_head = SPARK_SLOT_POOL_NONE;
		return;
	}
	for (index = 0u; (index + 1u) < capacity; index++)
		next_free[index] = index + 1u;
	next_free[capacity - 1u] = SPARK_SLOT_POOL_NONE;
	pool->free_head = 0u;
}

static inline uint32_t SparkSlotPoolAcquire(SparkSlotPool *pool, uint32_t *slot_out)
{
	uint32_t slot;
	if ( pool == 0 || slot_out == 0 || pool->next_free == 0 || pool->free_head == SPARK_SLOT_POOL_NONE )
		return(0u);
	slot = pool->free_head;
	pool->free_head = pool->next_free[slot];
	pool->next_free[slot] = SPARK_SLOT_POOL_NONE;
	(void)SparkSlotSetAdd(&pool->active,slot);
	*slot_out = slot;
	return(1u);
}

static inline uint32_t SparkSlotPoolRelease(SparkSlotPool *pool, uint32_t slot)
{
	if ( pool == 0 || pool->next_free == 0 || SparkSlotSetRemove(&pool->active,slot) == 0u )
		return(0u);
	pool->next_free[slot] = pool->free_head;
	pool->free_head = slot;
	return(1u);
}

static inline uint32_t SparkSlotPoolIsActive(const SparkSlotPool *pool, uint32_t slot)
{
	return(pool != 0 ? SparkSlotSetContains(&pool->active,slot) : 0u);
}

static inline uint32_t SparkSlotPoolActiveCount(const SparkSlotPool *pool)
{
	return(pool != 0 ? SparkSlotSetCount(&pool->active) : 0u);
}

static inline uint32_t SparkSlotPoolNextActive(const SparkSlotPool *pool, uint32_t start)
{
	return(pool != 0 ? SparkSlotSetNext(&pool->active,start) : SPARK_SLOT_POOL_NONE);
}
