#ifndef SPARKPIPE_SPARK_KV_SHARED_INDEX_H
#define SPARKPIPE_SPARK_KV_SHARED_INDEX_H

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_status.h"

#define SPARK_KV_SHARED_INDEX_MAGIC UINT64_C(0x3158444e4950534b)
#define SPARK_KV_SHARED_INDEX_VERSION 1u
#define SPARK_KV_SHARED_INDEX_HOLDERS_MAX 63u
#define SPARK_KV_SHARED_INDEX_SLOTS_MAX 65536u
#define SPARK_KV_SHARED_INDEX_RECLAIM_LOCK (UINT64_C(1) << 63)
#define SPARK_KV_SHARED_INDEX_IDENTITY_WORDS 4u
#define SPARK_KV_SHARED_INDEX_LAYOUT_BYTES 32u
#define SPARK_KV_SHARED_NO_SLOT UINT32_MAX
#define SPARK_KV_SHARED_NO_HOLDER UINT32_MAX
#define SPARK_KV_SHARED_SLOT_FREE 0u
#define SPARK_KV_SHARED_SLOT_WRITING 1u
#define SPARK_KV_SHARED_SLOT_READY 2u

typedef struct SparkKvSharedIndexHeader {
	uint64_t magic;
	uint32_t version;
	uint32_t slot_count;
	uint64_t page_bytes;
	uint8_t layout_sha256[SPARK_KV_SHARED_INDEX_LAYOUT_BYTES];
	_Atomic uint64_t clock;
	uint64_t reserved[3];
} SparkKvSharedIndexHeader;

typedef struct SparkKvSharedIndexSlot {
	_Atomic uint32_t state;
	_Atomic uint32_t writer;
	_Atomic uint64_t holders;
	_Atomic uint64_t generation;
	_Atomic uint64_t last_use;
	_Atomic uint32_t token_count;
	_Atomic uint32_t parent_slot;
	_Atomic uint64_t parent_generation;
	_Atomic uint64_t identity[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS];
} SparkKvSharedIndexSlot;

typedef struct SparkKvSharedIndex {
	SparkKvSharedIndexHeader *header;
	SparkKvSharedIndexSlot *slots;
	uint32_t slot_count;
	uint32_t holder;
} SparkKvSharedIndex;

typedef struct SparkKvSharedIndexView {
	uint64_t generation;
	uint64_t parent_generation;
	uint32_t token_count;
	uint32_t parent_slot;
	uint64_t identity[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS];
} SparkKvSharedIndexView;

typedef struct SparkKvSharedAttachReq {
	SparkKvSharedIndex *index;
	void *memory;
	uint64_t bytes;
	uint32_t holder;
	uint64_t page_bytes;
	const uint8_t *layout_sha256;
} SparkKvSharedAttachReq;

typedef struct SparkKvSharedPubReq {
	SparkKvSharedIndex *index;
	uint32_t slot;
	const uint8_t *identity;
	uint32_t token_count;
	uint32_t parent_slot;
	uint64_t parent_generation;
} SparkKvSharedPubReq;

static inline uint64_t SparkKvSharedIndexBytes(uint32_t slot_count)
{
	return (uint64_t)sizeof(SparkKvSharedIndexHeader) +
		(uint64_t)slot_count * sizeof(SparkKvSharedIndexSlot);
}

static inline SparkStatus SparkKvSharedIndexFormat(
	void *memory,
	uint64_t bytes,
	uint32_t slot_count,
	uint64_t page_bytes,
	const uint8_t layout_sha256[SPARK_KV_SHARED_INDEX_LAYOUT_BYTES])
{
	SparkKvSharedIndexHeader *header = (SparkKvSharedIndexHeader *)memory;
	SparkKvSharedIndexSlot *slots;
	uint32_t slot;
	if (memory == 0 || layout_sha256 == 0 || slot_count == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (page_bytes == 0u || bytes < SparkKvSharedIndexBytes(slot_count)) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	memset(memory, 0, (size_t)SparkKvSharedIndexBytes(slot_count));
	header->version = SPARK_KV_SHARED_INDEX_VERSION;
	header->slot_count = slot_count;
	header->page_bytes = page_bytes;
	memcpy(header->layout_sha256, layout_sha256, SPARK_KV_SHARED_INDEX_LAYOUT_BYTES);
	atomic_init(&header->clock, 1u);
	slots = (SparkKvSharedIndexSlot *)(header + 1);
	for (slot = 0u; slot < slot_count; slot++) {
		atomic_init(&slots[slot].state, SPARK_KV_SHARED_SLOT_FREE);
		atomic_init(&slots[slot].writer, SPARK_KV_SHARED_NO_HOLDER);
		atomic_init(&slots[slot].parent_slot, SPARK_KV_SHARED_NO_SLOT);
	}
	atomic_thread_fence(memory_order_seq_cst);
	header->magic = SPARK_KV_SHARED_INDEX_MAGIC;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkKvSharedAttach(const SparkKvSharedAttachReq *req)
{
	SparkKvSharedIndexHeader *header;
	if (req == 0 || req->index == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	header = (SparkKvSharedIndexHeader *)req->memory;
	memset(req->index, 0, sizeof(*req->index));
	if (req->memory == 0 || req->layout_sha256 == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (req->bytes < sizeof(*header) || req->holder >= SPARK_KV_SHARED_INDEX_HOLDERS_MAX) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (header->magic != SPARK_KV_SHARED_INDEX_MAGIC ||
		header->version != SPARK_KV_SHARED_INDEX_VERSION) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (header->slot_count == 0u || req->bytes < SparkKvSharedIndexBytes(header->slot_count)) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (header->page_bytes != req->page_bytes ||
		memcmp(header->layout_sha256, req->layout_sha256, SPARK_KV_SHARED_INDEX_LAYOUT_BYTES) != 0) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	req->index->header = header;
	req->index->slots = (SparkKvSharedIndexSlot *)(header + 1);
	req->index->slot_count = header->slot_count;
	req->index->holder = req->holder;
	return SPARK_STATUS_OK;
}
#define SparkKvSharedIndexAttach(idx, mem, bytes, holder, pbytes, sha) \
	SparkKvSharedAttach(&(const SparkKvSharedAttachReq){ \
		(idx), (mem), (bytes), (holder), (pbytes), (sha)})

static inline uint64_t SparkKvSharedIndexBit(uint32_t holder)
{
	return UINT64_C(1) << holder;
}

static inline uint32_t SparkKvSharedIndexClaim(
	SparkKvSharedIndex *index,
	uint32_t slot,
	uint64_t *generation_out)
{
	SparkKvSharedIndexSlot *entry = &index->slots[slot];
	uint64_t bit = SparkKvSharedIndexBit(index->holder);
	*generation_out = atomic_fetch_add(&entry->generation, 1u) + 1u;
	atomic_store(&entry->writer, index->holder);
	atomic_store(&entry->parent_slot, SPARK_KV_SHARED_NO_SLOT);
	atomic_fetch_or(&entry->holders, bit);
	atomic_fetch_and(&entry->holders, ~SPARK_KV_SHARED_INDEX_RECLAIM_LOCK);
	return slot;
}

static inline uint32_t sksi_try_free(
	SparkKvSharedIndex *index,
	uint32_t *slot_out,
	uint64_t *generation_out)
{
	uint32_t slot;
	for (slot = 0u; slot < index->slot_count; slot++) {
		uint64_t unheld = 0u;
		uint32_t expected = SPARK_KV_SHARED_SLOT_FREE;
		if (atomic_load(&index->slots[slot].state) != SPARK_KV_SHARED_SLOT_FREE) {
			continue;
		}
		if (!atomic_compare_exchange_strong(
				&index->slots[slot].holders, &unheld, SPARK_KV_SHARED_INDEX_RECLAIM_LOCK)) {
			continue;
		}
		if (atomic_compare_exchange_strong(
				&index->slots[slot].state, &expected, SPARK_KV_SHARED_SLOT_WRITING)) {
			*slot_out = SparkKvSharedIndexClaim(index, slot, generation_out);
			return 1u;
		}
		atomic_fetch_and(&index->slots[slot].holders, ~SPARK_KV_SHARED_INDEX_RECLAIM_LOCK);
	}
	return 0u;
}

static inline uint32_t sksi_find_victim(SparkKvSharedIndex *index)
{
	uint32_t slot;
	uint32_t victim = SPARK_KV_SHARED_NO_SLOT;
	uint64_t oldest = UINT64_MAX;
	for (slot = 0u; slot < index->slot_count; slot++) {
		uint64_t last_use;
		if (atomic_load(&index->slots[slot].state) != SPARK_KV_SHARED_SLOT_READY) {
			continue;
		}
		if (atomic_load(&index->slots[slot].holders) != 0u) {
			continue;
		}
		last_use = atomic_load(&index->slots[slot].last_use);
		if (last_use < oldest) {
			oldest = last_use;
			victim = slot;
		}
	}
	return victim;
}

static inline SparkStatus SparkKvSharedIndexReserve(
	SparkKvSharedIndex *index,
	uint32_t *slot_out,
	uint64_t *generation_out)
{
	if (index == 0 || index->slots == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (slot_out == 0 || generation_out == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	*slot_out = SPARK_KV_SHARED_NO_SLOT;
	*generation_out = 0u;
	if (sksi_try_free(index, slot_out, generation_out) != 0u) {
		return SPARK_STATUS_OK;
	}
	for (;;) {
		uint32_t victim = sksi_find_victim(index);
		uint64_t unheld = 0u;
		uint32_t expected = SPARK_KV_SHARED_SLOT_READY;
		if (victim == SPARK_KV_SHARED_NO_SLOT) {
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		}
		if (!atomic_compare_exchange_strong(
				&index->slots[victim].holders, &unheld, SPARK_KV_SHARED_INDEX_RECLAIM_LOCK)) {
			continue;
		}
		if (!atomic_compare_exchange_strong(
				&index->slots[victim].state, &expected, SPARK_KV_SHARED_SLOT_WRITING)) {
			atomic_fetch_and(&index->slots[victim].holders, ~SPARK_KV_SHARED_INDEX_RECLAIM_LOCK);
			continue;
		}
		*slot_out = SparkKvSharedIndexClaim(index, victim, generation_out);
		return SPARK_STATUS_OK;
	}
}

static inline uint32_t SparkKvSharedIndexWriting(const SparkKvSharedIndex *index, uint32_t slot)
{
	if (index == 0 || index->slots == 0 || slot >= index->slot_count) {
		return 0u;
	}
	return (atomic_load(&index->slots[slot].state) == SPARK_KV_SHARED_SLOT_WRITING &&
		atomic_load(&index->slots[slot].writer) == index->holder) ? 1u : 0u;
}

static inline SparkStatus SparkKvSharedPublish(const SparkKvSharedPubReq *req)
{
	SparkKvSharedIndexSlot *entry;
	uint64_t words[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS];
	uint32_t word;
	if (req == 0 || SparkKvSharedIndexWriting(req->index, req->slot) == 0u ||
		req->identity == 0 || req->token_count == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (req->parent_slot != SPARK_KV_SHARED_NO_SLOT && req->parent_slot >= req->index->slot_count) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	entry = &req->index->slots[req->slot];
	memcpy(words, req->identity, sizeof(words));
	for (word = 0u; word < SPARK_KV_SHARED_INDEX_IDENTITY_WORDS; word++) {
		atomic_store_explicit(&entry->identity[word], words[word], memory_order_relaxed);
	}
	atomic_store_explicit(&entry->token_count, req->token_count, memory_order_relaxed);
	atomic_store_explicit(&entry->parent_slot, req->parent_slot, memory_order_relaxed);
	atomic_store_explicit(&entry->parent_generation, req->parent_generation, memory_order_relaxed);
	atomic_store(&entry->last_use, atomic_fetch_add(&req->index->header->clock, 1u));
	atomic_store(&entry->writer, SPARK_KV_SHARED_NO_HOLDER);
	atomic_store(&entry->state, SPARK_KV_SHARED_SLOT_READY);
	return SPARK_STATUS_OK;
}
#define SparkKvSharedIndexPublish(idx, slot, id, tcnt, pslot, pgen) \
	SparkKvSharedPublish(&(const SparkKvSharedPubReq){ \
		(idx), (slot), (id), (tcnt), (pslot), (pgen)})

static inline void SparkKvSharedIndexAbandon(SparkKvSharedIndex *index, uint32_t slot)
{
	uint64_t mask;
	if (SparkKvSharedIndexWriting(index, slot) == 0u) {
		return;
	}
	mask = SparkKvSharedIndexBit(index->holder) | SPARK_KV_SHARED_INDEX_RECLAIM_LOCK;
	atomic_store(&index->slots[slot].writer, SPARK_KV_SHARED_NO_HOLDER);
	atomic_store(&index->slots[slot].state, SPARK_KV_SHARED_SLOT_FREE);
	atomic_fetch_and(&index->slots[slot].holders, ~mask);
}

static inline uint32_t SparkKvSharedIndexRead(
	const SparkKvSharedIndex *index,
	uint32_t slot,
	SparkKvSharedIndexView *view)
{
	const SparkKvSharedIndexSlot *entry;
	uint64_t before;
	uint32_t word;
	if (index == 0 || index->slots == 0) {
		return 0u;
	}
	if (slot >= index->slot_count || view == 0) {
		return 0u;
	}
	entry = &index->slots[slot];
	before = atomic_load(&entry->generation);
	if (atomic_load(&entry->state) != SPARK_KV_SHARED_SLOT_READY) {
		return 0u;
	}
	for (word = 0u; word < SPARK_KV_SHARED_INDEX_IDENTITY_WORDS; word++) {
		view->identity[word] = atomic_load_explicit(&entry->identity[word], memory_order_relaxed);
	}
	view->token_count = atomic_load_explicit(&entry->token_count, memory_order_relaxed);
	view->parent_slot = atomic_load_explicit(&entry->parent_slot, memory_order_relaxed);
	view->parent_generation = atomic_load_explicit(&entry->parent_generation, memory_order_relaxed);
	atomic_thread_fence(memory_order_acquire);
	if (atomic_load(&entry->state) != SPARK_KV_SHARED_SLOT_READY ||
		atomic_load(&entry->generation) != before) {
		return 0u;
	}
	view->generation = before;
	return 1u;
}

static inline uint32_t SparkKvSharedIndexFind(
	const SparkKvSharedIndex *index,
	const uint8_t identity[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS * sizeof(uint64_t)],
	uint32_t token_count,
	SparkKvSharedIndexView *view)
{
	uint64_t words[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS];
	uint32_t slot;
	if (index == 0 || index->slots == 0) {
		return SPARK_KV_SHARED_NO_SLOT;
	}
	if (identity == 0 || view == 0) {
		return SPARK_KV_SHARED_NO_SLOT;
	}
	memcpy(words, identity, sizeof(words));
	for (slot = 0u; slot < index->slot_count; slot++) {
		if (atomic_load_explicit(&index->slots[slot].identity[0], memory_order_relaxed) != words[0]) {
			continue;
		}
		if (SparkKvSharedIndexRead(index, slot, view) != 0u &&
			view->token_count == token_count &&
			memcmp(view->identity, words, sizeof(words)) == 0) {
			return slot;
		}
	}
	return SPARK_KV_SHARED_NO_SLOT;
}

static inline uint32_t sksi_ready_gen(const SparkKvSharedIndexSlot *entry, uint64_t generation)
{
	return (atomic_load(&entry->state) == SPARK_KV_SHARED_SLOT_READY &&
		atomic_load(&entry->generation) == generation) ? 1u : 0u;
}

static inline SparkStatus SparkKvSharedIndexAcquire(
	SparkKvSharedIndex *index,
	uint32_t slot,
	uint64_t generation)
{
	SparkKvSharedIndexSlot *entry;
	uint64_t bit;
	uint64_t cur;
	if (index == 0 || index->slots == 0 || slot >= index->slot_count) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	entry = &index->slots[slot];
	bit = SparkKvSharedIndexBit(index->holder);
	cur = atomic_load(&entry->holders);
	for (;;) {
		if (sksi_ready_gen(entry, generation) == 0u ||
			(cur & SPARK_KV_SHARED_INDEX_RECLAIM_LOCK) != 0u) {
			return SPARK_STATUS_NOT_FOUND;
		}
		if ((cur & bit) != 0u) {
			return SPARK_STATUS_VALIDATION_FAILED;
		}
		if (atomic_compare_exchange_weak(&entry->holders, &cur, cur | bit)) {
			break;
		}
	}
	if (sksi_ready_gen(entry, generation) == 0u) {
		atomic_fetch_and(&entry->holders, ~bit);
		return SPARK_STATUS_NOT_FOUND;
	}
	atomic_store(&entry->last_use, atomic_fetch_add(&index->header->clock, 1u));
	return SPARK_STATUS_OK;
}

static inline void SparkKvSharedIndexRelease(SparkKvSharedIndex *index, uint32_t slot)
{
	if (index == 0 || index->slots == 0 || slot >= index->slot_count) {
		return;
	}
	atomic_store(&index->slots[slot].last_use, atomic_fetch_add(&index->header->clock, 1u));
	atomic_fetch_and(&index->slots[slot].holders, ~SparkKvSharedIndexBit(index->holder));
}

static inline uint32_t SparkKvSharedClear(void *memory, uint64_t bytes, uint32_t holder)
{
	SparkKvSharedIndexHeader *header = (SparkKvSharedIndexHeader *)memory;
	SparkKvSharedIndexSlot *slots;
	uint32_t slot;
	uint32_t freed = 0u;
	if (memory == 0 || bytes < sizeof(*header) || holder >= SPARK_KV_SHARED_INDEX_HOLDERS_MAX) {
		return 0u;
	}
	if (header->magic != SPARK_KV_SHARED_INDEX_MAGIC ||
		bytes < SparkKvSharedIndexBytes(header->slot_count)) {
		return 0u;
	}
	slots = (SparkKvSharedIndexSlot *)(header + 1);
	for (slot = 0u; slot < header->slot_count; slot++) {
		atomic_fetch_and(&slots[slot].holders, ~SparkKvSharedIndexBit(holder));
		if (atomic_load(&slots[slot].state) == SPARK_KV_SHARED_SLOT_WRITING &&
			atomic_load(&slots[slot].writer) == holder) {
			uint64_t mask = SparkKvSharedIndexBit(holder) | SPARK_KV_SHARED_INDEX_RECLAIM_LOCK;
			atomic_store(&slots[slot].writer, SPARK_KV_SHARED_NO_HOLDER);
			atomic_store(&slots[slot].state, SPARK_KV_SHARED_SLOT_FREE);
			atomic_fetch_and(&slots[slot].holders, ~mask);
			freed++;
		}
	}
	return freed;
}
#define SparkKvSharedIndexClearHolder SparkKvSharedClear

#endif
