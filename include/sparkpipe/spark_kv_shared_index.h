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
	_Atomic uint32_t acquiring;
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
	return sizeof(SparkKvSharedIndexHeader) + (uint64_t)slot_count * sizeof(SparkKvSharedIndexSlot);
}

static inline SparkStatus SparkKvSharedIndexFormat(
	void *memory,
	uint64_t bytes,
	uint32_t slot_count,
	uint64_t page_bytes,
	const uint8_t layout_sha256[SPARK_KV_SHARED_INDEX_LAYOUT_BYTES])
{
	SparkKvSharedIndexHeader *h = (SparkKvSharedIndexHeader *)memory;
	uint64_t need = SparkKvSharedIndexBytes(slot_count);
	if (memory == 0 || layout_sha256 == 0 || slot_count == 0u)
		return SPARK_STATUS_INVALID_ARGUMENT;
	if (page_bytes == 0u || bytes < need)
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(memory, 0, (size_t)need);
	h->version = SPARK_KV_SHARED_INDEX_VERSION;
	h->slot_count = slot_count;
	h->page_bytes = page_bytes;
	memcpy(h->layout_sha256, layout_sha256, SPARK_KV_SHARED_INDEX_LAYOUT_BYTES);
	atomic_init(&h->clock, 1u);
	SparkKvSharedIndexSlot *s = (SparkKvSharedIndexSlot *)(h + 1);
	for (uint32_t i = 0u; i < slot_count; i++) {
		atomic_init(&s[i].state, SPARK_KV_SHARED_SLOT_FREE);
		atomic_init(&s[i].writer, SPARK_KV_SHARED_NO_HOLDER);
		atomic_init(&s[i].acquiring, 0u);
		atomic_init(&s[i].parent_slot, SPARK_KV_SHARED_NO_SLOT);
	}
	atomic_thread_fence(memory_order_seq_cst);
	h->magic = SPARK_KV_SHARED_INDEX_MAGIC;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkKvSharedAttach(const SparkKvSharedAttachReq *req)
{
	if (req == 0 || req->index == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	SparkKvSharedIndex *idx = req->index;
	SparkKvSharedIndexHeader *h = (SparkKvSharedIndexHeader *)req->memory;
	memset(idx, 0, sizeof(*idx));
	if (h == 0 || req->layout_sha256 == 0 ||
		req->bytes < sizeof(*h) || req->holder >= SPARK_KV_SHARED_INDEX_HOLDERS_MAX) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (h->magic != SPARK_KV_SHARED_INDEX_MAGIC || h->version != SPARK_KV_SHARED_INDEX_VERSION ||
		h->slot_count == 0u || req->bytes < SparkKvSharedIndexBytes(h->slot_count)) {
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (h->page_bytes != req->page_bytes ||
		memcmp(h->layout_sha256, req->layout_sha256, SPARK_KV_SHARED_INDEX_LAYOUT_BYTES) != 0) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	idx->header = h;
	idx->slots = (SparkKvSharedIndexSlot *)(h + 1);
	idx->slot_count = h->slot_count;
	idx->holder = req->holder;
	return SPARK_STATUS_OK;
}
#define SparkKvSharedIndexAttach(a,b,c,d,e,f) SparkKvSharedAttach(&(SparkKvSharedAttachReq){(a),(b),(c),(d),(e),(f)})

static inline uint64_t SparkKvSharedIndexBit(uint32_t holder)
{
	return holder < SPARK_KV_SHARED_INDEX_HOLDERS_MAX ? (UINT64_C(1) << holder) : 0u;
}

static inline uint32_t sksi_valid_slot(const SparkKvSharedIndex *idx, uint32_t slot)
{
	return (idx != 0 && idx->slots != 0 && slot < idx->slot_count) ? 1u : 0u;
}

static inline void sksi_touch(SparkKvSharedIndex *idx, SparkKvSharedIndexSlot *s)
{
	atomic_store(&s->last_use, atomic_fetch_add(&idx->header->clock, 1u));
}

static inline uint32_t sksi_claim_slot(
	SparkKvSharedIndex *idx,
	uint32_t slot,
	uint32_t expected,
	uint32_t *slot_out,
	uint64_t *gen_out)
{
	SparkKvSharedIndexSlot *s = &idx->slots[slot];
	uint64_t unheld = 0u;
	if (atomic_load_explicit(&s->state, memory_order_acquire) != expected ||
		atomic_load_explicit(&s->acquiring, memory_order_acquire) != 0u ||
		!atomic_compare_exchange_strong(&s->holders, &unheld, SPARK_KV_SHARED_INDEX_RECLAIM_LOCK))
		return 0u;
	if (atomic_load(&s->acquiring) != 0u ||
		!atomic_compare_exchange_strong(&s->state, &expected, SPARK_KV_SHARED_SLOT_WRITING)) {
		atomic_fetch_and(&s->holders, ~SPARK_KV_SHARED_INDEX_RECLAIM_LOCK);
		return 0u;
	}
	*gen_out = atomic_fetch_add(&s->generation, 1u) + 1u;
	atomic_store(&s->writer, idx->holder);
	atomic_store(&s->parent_slot, SPARK_KV_SHARED_NO_SLOT);
	atomic_fetch_or(
		&s->holders, SparkKvSharedIndexBit(idx->holder) | SPARK_KV_SHARED_INDEX_RECLAIM_LOCK);
	*slot_out = slot;
	return 1u;
}

static inline uint32_t sksi_find_victim(SparkKvSharedIndex *idx)
{
	uint32_t victim = SPARK_KV_SHARED_NO_SLOT;
	uint64_t oldest = UINT64_MAX;
	for (uint32_t i = 0u; i < idx->slot_count; i++) {
		SparkKvSharedIndexSlot *s = &idx->slots[i];
		if (atomic_load(&s->state) == SPARK_KV_SHARED_SLOT_READY && atomic_load(&s->holders) == 0u) {
			uint64_t lu = atomic_load(&s->last_use);
			if (lu < oldest) {
				oldest = lu;
				victim = i;
			}
		}
	}
	return victim;
}

static inline SparkStatus SparkKvSharedIndexReserve(
	SparkKvSharedIndex *idx,
	uint32_t *slot_out,
	uint64_t *gen_out)
{
	if (idx == 0 || idx->slots == 0 || slot_out == 0 || gen_out == 0)
		return SPARK_STATUS_INVALID_ARGUMENT;
	*slot_out = SPARK_KV_SHARED_NO_SLOT;
	*gen_out = 0u;
	for (;;) {
		for (uint32_t i = 0u; i < idx->slot_count; i++) {
			if (sksi_claim_slot(idx, i, SPARK_KV_SHARED_SLOT_FREE, slot_out, gen_out) != 0u)
				return SPARK_STATUS_OK;
		}
		uint32_t victim = sksi_find_victim(idx);
		if (victim == SPARK_KV_SHARED_NO_SLOT)
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		if (sksi_claim_slot(idx, victim, SPARK_KV_SHARED_SLOT_READY, slot_out, gen_out) != 0u)
			return SPARK_STATUS_OK;
	}
}

static inline uint32_t SparkKvSharedIndexWriting(const SparkKvSharedIndex *idx, uint32_t slot)
{
	if (!sksi_valid_slot(idx, slot))
		return 0u;
	const SparkKvSharedIndexSlot *s = &idx->slots[slot];
	return (atomic_load(&s->state) == SPARK_KV_SHARED_SLOT_WRITING &&
		atomic_load(&s->writer) == idx->holder) ? 1u : 0u;
}

static inline SparkStatus SparkKvSharedPublish(const SparkKvSharedPubReq *req)
{
	if (req == 0 || SparkKvSharedIndexWriting(req->index, req->slot) == 0u ||
		req->identity == 0 || req->token_count == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	SparkKvSharedIndex *idx = req->index;
	if (req->parent_slot != SPARK_KV_SHARED_NO_SLOT && req->parent_slot >= idx->slot_count)
		return SPARK_STATUS_INVALID_ARGUMENT;
	SparkKvSharedIndexSlot *s = &idx->slots[req->slot];
	uint64_t words[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS];
	memcpy(words, req->identity, sizeof(words));
	for (uint32_t w = 0u; w < SPARK_KV_SHARED_INDEX_IDENTITY_WORDS; w++) {
		atomic_store_explicit(&s->identity[w], words[w], memory_order_relaxed);
	}
	atomic_store_explicit(&s->token_count, req->token_count, memory_order_relaxed);
	atomic_store_explicit(&s->parent_slot, req->parent_slot, memory_order_relaxed);
	atomic_store_explicit(&s->parent_generation, req->parent_generation, memory_order_relaxed);
	sksi_touch(idx, s);
	atomic_store_explicit(&s->writer, SPARK_KV_SHARED_NO_HOLDER, memory_order_relaxed);
	atomic_store_explicit(&s->state, SPARK_KV_SHARED_SLOT_READY, memory_order_release);
	atomic_fetch_and_explicit(&s->holders, ~SPARK_KV_SHARED_INDEX_RECLAIM_LOCK, memory_order_release);
	return SPARK_STATUS_OK;
}
#define SparkKvSharedIndexPublish(a,b,c,d,e,f) SparkKvSharedPublish(&(SparkKvSharedPubReq){(a),(b),(c),(d),(e),(f)})

static inline void sksi_free_writing(SparkKvSharedIndexSlot *s, uint32_t holder)
{
	atomic_store(&s->writer, SPARK_KV_SHARED_NO_HOLDER);
	atomic_store(&s->state, SPARK_KV_SHARED_SLOT_FREE);
	atomic_fetch_and(
		&s->holders, ~(SparkKvSharedIndexBit(holder) | SPARK_KV_SHARED_INDEX_RECLAIM_LOCK));
}

static inline void SparkKvSharedIndexAbandon(SparkKvSharedIndex *idx, uint32_t slot)
{
	if (SparkKvSharedIndexWriting(idx, slot) != 0u) {
		sksi_free_writing(&idx->slots[slot], idx->holder);
	}
}

static inline uint32_t sksi_ready_gen(const SparkKvSharedIndexSlot *s, uint64_t gen)
{
	return atomic_load_explicit(&s->state, memory_order_acquire) == SPARK_KV_SHARED_SLOT_READY &&
		atomic_load_explicit(&s->generation, memory_order_acquire) == gen;
}

static inline uint32_t SparkKvSharedIndexRead(
	const SparkKvSharedIndex *idx,
	uint32_t slot,
	SparkKvSharedIndexView *view)
{
	if (!sksi_valid_slot(idx, slot) || view == 0)
		return 0u;
	const SparkKvSharedIndexSlot *s = &idx->slots[slot];
	uint64_t before = atomic_load_explicit(&s->generation, memory_order_acquire);
	if (atomic_load_explicit(&s->state, memory_order_acquire) != SPARK_KV_SHARED_SLOT_READY)
		return 0u;
	for (uint32_t w = 0u; w < SPARK_KV_SHARED_INDEX_IDENTITY_WORDS; w++) {
		view->identity[w] = atomic_load_explicit(&s->identity[w], memory_order_relaxed);
	}
	view->token_count = atomic_load_explicit(&s->token_count, memory_order_relaxed);
	view->parent_slot = atomic_load_explicit(&s->parent_slot, memory_order_relaxed);
	view->parent_generation = atomic_load_explicit(&s->parent_generation, memory_order_relaxed);
	atomic_thread_fence(memory_order_acquire);
	if (sksi_ready_gen(s, before) == 0u)
		return 0u;
	view->generation = before;
	return 1u;
}

static inline uint32_t SparkKvSharedIndexFind(
	const SparkKvSharedIndex *idx,
	const uint8_t identity[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS * sizeof(uint64_t)],
	uint32_t token_count,
	SparkKvSharedIndexView *view)
{
	if (idx == 0 || idx->slots == 0 || identity == 0 || view == 0)
		return SPARK_KV_SHARED_NO_SLOT;
	uint64_t words[SPARK_KV_SHARED_INDEX_IDENTITY_WORDS];
	memcpy(words, identity, sizeof(words));
	for (uint32_t i = 0u; i < idx->slot_count; i++) {
		if (atomic_load_explicit(&idx->slots[i].identity[0], memory_order_relaxed) == words[0] &&
			SparkKvSharedIndexRead(idx, i, view) != 0u &&
			view->token_count == token_count &&
			memcmp(view->identity, words, sizeof(words)) == 0) {
			return i;
		}
	}
	return SPARK_KV_SHARED_NO_SLOT;
}

static inline SparkStatus sksi_acquire_cas(SparkKvSharedIndexSlot *s, uint64_t gen, uint64_t bit)
{
	uint64_t cur = atomic_load_explicit(&s->holders, memory_order_acquire);
	while (sksi_ready_gen(s, gen)) {
		if (cur & SPARK_KV_SHARED_INDEX_RECLAIM_LOCK) {
			cur = atomic_load_explicit(&s->holders, memory_order_acquire);
			continue;
		}
		if (cur & bit)
			return SPARK_STATUS_VALIDATION_FAILED;
		if (atomic_compare_exchange_weak(&s->holders, &cur, cur | bit))
			return SPARK_STATUS_OK;
	}
	return SPARK_STATUS_NOT_FOUND;
}

static inline SparkStatus SparkKvSharedIndexAcquire(
	SparkKvSharedIndex *idx,
	uint32_t slot,
	uint64_t gen)
{
	uint64_t bit = idx != 0 ? SparkKvSharedIndexBit(idx->holder) : 0u;
	if (!sksi_valid_slot(idx, slot) || bit == 0u)
		return SPARK_STATUS_INVALID_ARGUMENT;
	SparkKvSharedIndexSlot *s = &idx->slots[slot];
	atomic_fetch_add(&s->acquiring, 1u);
	SparkStatus st = sksi_acquire_cas(s, gen, bit);
	atomic_fetch_sub(&s->acquiring, 1u);
	if (st == SPARK_STATUS_OK) {
		sksi_touch(idx, s);
	}
	return st;
}

static inline void SparkKvSharedIndexRelease(SparkKvSharedIndex *idx, uint32_t slot)
{
	if (sksi_valid_slot(idx, slot)) {
		sksi_touch(idx, &idx->slots[slot]);
		atomic_fetch_and(&idx->slots[slot].holders, ~SparkKvSharedIndexBit(idx->holder));
	}
}

static inline uint32_t SparkKvSharedClear(void *memory, uint64_t bytes, uint32_t holder)
{
	SparkKvSharedIndexHeader *h = (SparkKvSharedIndexHeader *)memory;
	uint64_t bit = SparkKvSharedIndexBit(holder);
	uint32_t freed = 0u;
	if (h == 0 || bytes < sizeof(*h) || bit == 0u)
		return 0u;
	if (h->magic != SPARK_KV_SHARED_INDEX_MAGIC || bytes < SparkKvSharedIndexBytes(h->slot_count))
		return 0u;
	SparkKvSharedIndexSlot *s = (SparkKvSharedIndexSlot *)(h + 1);
	for (uint32_t i = 0u; i < h->slot_count; i++) {
		atomic_fetch_and(&s[i].holders, ~bit);
		if (atomic_load(&s[i].state) == SPARK_KV_SHARED_SLOT_WRITING &&
			atomic_load(&s[i].writer) == holder) {
			sksi_free_writing(&s[i], holder);
			freed++;
		}
	}
	return freed;
}
#define SparkKvSharedIndexClearHolder SparkKvSharedClear

#endif
