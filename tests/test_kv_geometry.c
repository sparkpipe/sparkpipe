#include "inference/kernels/kv.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GLM_KV_BITS 16u
#define GLM_LATENT 512u
#define GLM_ROPE_DIM 64u
#define GLM_KV_PAGE_SLOTS 64u

#define KV_LATENT_SLOT_BYTES(bits, latent, rope) ((((latent) + (rope)) * (bits)) / 8u)
#define KV_HEADS_SLOT_BYTES(bits, kv_heads, head_dim) (((kv_heads) * (head_dim) * 2u * (bits)) / 8u)
#define KV_PAGE_BYTES(slot_bytes, page_slots) ((slot_bytes) * (page_slots))
#define KV_PAGE_OF(position, page_slots) ((position) / (page_slots))
#define KV_SLOT_IN_PAGE(position, page_slots) ((position) % (page_slots))
#define KV_PAGES_FOR_TOKENS(tokens, page_slots) (((uint64_t)(tokens) + (page_slots) - 1u) / (page_slots))

#define GLM_KV_SLOT_BYTES KV_LATENT_SLOT_BYTES(GLM_KV_BITS, GLM_LATENT, GLM_ROPE_DIM)
#define GLM_KV_PAGE_BYTES KV_PAGE_BYTES(GLM_KV_SLOT_BYTES, GLM_KV_PAGE_SLOTS)
#define GLM_KV_GROWS 1u

#define MIMO25_FULL_SLOT_BYTES KV_HEADS_SLOT_BYTES(16u, 4u, 128u)
#define MIMO25_FULL_PAGE_SLOTS 64u
#define MIMO25_FULL_PAGE_BYTES KV_PAGE_BYTES(MIMO25_FULL_SLOT_BYTES, MIMO25_FULL_PAGE_SLOTS)
#define MIMO25_FULL_GROWS 1u

#define QWEN36_GDN_SLOT_BYTES 131072u
#define QWEN36_GDN_PAGE_SLOTS 1u
#define QWEN36_GDN_PAGE_BYTES KV_PAGE_BYTES(QWEN36_GDN_SLOT_BYTES, QWEN36_GDN_PAGE_SLOTS)
#define QWEN36_GDN_GROWS 0u

#define GLM_KV_FP8_SLOT_BYTES KV_LATENT_SLOT_BYTES(8u, GLM_LATENT, GLM_ROPE_DIM)
#define GLM_KV_FP8_PAGE_SLOTS GLM_KV_PAGE_SLOTS
#define GLM_KV_FP8_PAGE_BYTES KV_PAGE_BYTES(GLM_KV_FP8_SLOT_BYTES, GLM_KV_FP8_PAGE_SLOTS)
#define GLM_KV_FP8_GROWS 1u

_Static_assert(GLM_KV_PAGE_SLOTS != 0u && (GLM_KV_PAGE_SLOTS & (GLM_KV_PAGE_SLOTS - 1u)) == 0u,
	"GlmKv page size must be a power of two");
_Static_assert(GLM_KV_SLOT_BYTES % 16u == 0u,
	"GlmKv slot must be 16-byte aligned");
_Static_assert(GLM_KV_GROWS || GLM_KV_PAGE_SLOTS == 1u,
	"GlmKv non-growing pool requires 1 slot per page");

_Static_assert(MIMO25_FULL_PAGE_SLOTS != 0u && (MIMO25_FULL_PAGE_SLOTS & (MIMO25_FULL_PAGE_SLOTS - 1u)) == 0u,
	"Mimo25Full page size must be a power of two");
_Static_assert(MIMO25_FULL_SLOT_BYTES % 16u == 0u,
	"Mimo25Full slot must be 16-byte aligned");
_Static_assert(MIMO25_FULL_GROWS || MIMO25_FULL_PAGE_SLOTS == 1u,
	"Mimo25Full non-growing pool requires 1 slot per page");

_Static_assert(QWEN36_GDN_PAGE_SLOTS != 0u && (QWEN36_GDN_PAGE_SLOTS & (QWEN36_GDN_PAGE_SLOTS - 1u)) == 0u,
	"Qwen36Gdn page size must be a power of two");
_Static_assert(QWEN36_GDN_SLOT_BYTES % 16u == 0u,
	"Qwen36Gdn slot must be 16-byte aligned");
_Static_assert(QWEN36_GDN_GROWS || QWEN36_GDN_PAGE_SLOTS == 1u,
	"Qwen36Gdn non-growing pool requires 1 slot per page");

_Static_assert(GLM_KV_FP8_PAGE_SLOTS != 0u && (GLM_KV_FP8_PAGE_SLOTS & (GLM_KV_FP8_PAGE_SLOTS - 1u)) == 0u,
	"GlmKvFp8 page size must be a power of two");
_Static_assert(GLM_KV_FP8_SLOT_BYTES % 16u == 0u,
	"GlmKvFp8 slot must be 16-byte aligned");

_Static_assert(GLM_KV_SLOT_BYTES == 1152u, "MLA latent slot: (512+64) x bf16");
_Static_assert(GLM_KV_PAGE_BYTES == 73728u, "64-slot page is 72 KB");
_Static_assert(KV_PAGE_OF(129u, GLM_KV_PAGE_SLOTS) == 2u, "position 129 is in page 2");
_Static_assert(KV_SLOT_IN_PAGE(129u, GLM_KV_PAGE_SLOTS) == 1u, "position 129 is slot 1 of it");
_Static_assert(KV_PAGES_FOR_TOKENS(1048576u, GLM_KV_PAGE_SLOTS) == 16384u, "1M context is 16384 pages");
_Static_assert(MIMO25_FULL_SLOT_BYTES == 2048u, "4 KV heads x 128 dim x (k+v) x bf16");
_Static_assert(QWEN36_GDN_GROWS == 0u, "recurrent state does not grow");
_Static_assert(QWEN36_GDN_PAGE_SLOTS == 1u, "state is one slot per sequence");

_Static_assert(GLM_KV_FP8_SLOT_BYTES == 576u, "FP8 cache halves the slot");
_Static_assert(GLM_KV_FP8_SLOT_BYTES * 2u == GLM_KV_SLOT_BYTES, "exactly half of BF16");
_Static_assert(KV_PAGES_FOR_TOKENS(1048576u, GLM_KV_FP8_PAGE_SLOTS) == KV_PAGES_FOR_TOKENS(1048576u, GLM_KV_PAGE_SLOTS),
	"page count is a function of slots, not bytes, so it is unchanged");

typedef struct KvGeometryDesc
{
	uint32_t slot_bytes;
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t grows;
}
KvGeometryDesc;

static const KvGeometryDesc kGlmKv = {
	GLM_KV_SLOT_BYTES, GLM_KV_PAGE_SLOTS, GLM_KV_PAGE_BYTES, GLM_KV_GROWS
};

static const KvGeometryDesc kMimo25Full = {
	MIMO25_FULL_SLOT_BYTES, MIMO25_FULL_PAGE_SLOTS, MIMO25_FULL_PAGE_BYTES, MIMO25_FULL_GROWS
};

static const KvGeometryDesc kQwen36Gdn = {
	QWEN36_GDN_SLOT_BYTES, QWEN36_GDN_PAGE_SLOTS, QWEN36_GDN_PAGE_BYTES, QWEN36_GDN_GROWS
};

static const KvGeometryDesc kGlmKvFp8 = {
	GLM_KV_FP8_SLOT_BYTES, GLM_KV_FP8_PAGE_SLOTS, GLM_KV_FP8_PAGE_BYTES, GLM_KV_FP8_GROWS
};

static inline uint64_t kv_pages_for_tokens(const KvGeometryDesc *geom, uint64_t tokens)
{
	return (tokens + (uint64_t)geom->page_slots - 1u) / (uint64_t)geom->page_slots;
}

static inline uint64_t kv_bytes_for_sequence(const KvGeometryDesc *geom, uint32_t length)
{
	return kv_pages_for_tokens(geom, (uint64_t)length) * (uint64_t)geom->page_bytes;
}

static inline const uint8_t *kv_slot(const KvGeometryDesc *geom, const LmKvView *view, uint32_t sequence, uint32_t position)
{
	uint32_t logical_page;
	uint32_t physical_page;
	if ( view == 0 || view->pool == 0 || view->page_table == 0 || sequence >= view->sequence_count )
		return 0;
	logical_page = position / geom->page_slots;
	if ( logical_page >= view->page_table_stride )
		return 0;
	physical_page = view->page_table[((uint64_t)sequence * view->page_table_stride) + logical_page];
	if ( physical_page == LM_KV_PAGE_UNMAPPED || physical_page >= view->pool_page_count )
		return 0;
	return view->pool
		+ ((uint64_t)physical_page * geom->page_bytes)
		+ ((uint64_t)(position % geom->page_slots) * geom->slot_bytes);
}

static void probe_null_view(void)
{
	LmKvView view;
	memset(&view, 0, sizeof(view));
	assert(LmKvViewIsConfigured(view) == 0);
	assert(kv_slot(&kGlmKv, &view, 0u, 0u) == 0);
	assert(kv_slot(&kQwen36Gdn, &view, 0u, 0u) == 0);
	assert(kv_bytes_for_sequence(&kGlmKv, 1024u) == 16u * (uint64_t)GLM_KV_PAGE_BYTES);
	assert(kv_bytes_for_sequence(&kGlmKvFp8, 1024u) * 2u == kv_bytes_for_sequence(&kGlmKv, 1024u));
	assert(kv_bytes_for_sequence(&kMimo25Full, 129u) == 3u * (uint64_t)MIMO25_FULL_PAGE_BYTES);
}

static void probe_configured_view(void)
{
	static uint8_t pool[4u * GLM_KV_PAGE_BYTES];
	const uint32_t page_table[2u * 3u] = {
		1u, 3u, LM_KV_PAGE_UNMAPPED,
		2u, 99u, 0u
	};
	LmKvAccessError err;
	LmKvView view;
	const uint8_t *slot_ptr;

	LmKvAccessErrorReset(&err);
	assert(LmKvViewInitialize(0, pool, page_table, 3u, 2u, 4u, &err) == -1);
	assert(LmKvViewInitialize(&view, pool, page_table, 3u, 2u, 4u, &err) == 0);
	assert(LmKvViewIsConfigured(view) != 0);

	slot_ptr = kv_slot(&kGlmKv, &view, 0u, 129u);
	assert(slot_ptr == 0);

	slot_ptr = kv_slot(&kGlmKv, &view, 0u, 65u);
	assert(slot_ptr == pool + (3u * GLM_KV_PAGE_BYTES) + (1u * GLM_KV_SLOT_BYTES));

	slot_ptr = kv_slot(&kGlmKv, &view, 1u, 64u);
	assert(slot_ptr == 0);

	slot_ptr = kv_slot(&kGlmKv, &view, 1u, 129u);
	assert(slot_ptr == pool + (0u * GLM_KV_PAGE_BYTES) + (1u * GLM_KV_SLOT_BYTES));

	slot_ptr = kv_slot(&kGlmKv, &view, 2u, 0u);
	assert(slot_ptr == 0);

	slot_ptr = kv_slot(&kGlmKv, &view, 0u, 3u * GLM_KV_PAGE_SLOTS);
	assert(slot_ptr == 0);
}

int main(void)
{
	probe_null_view();
	probe_configured_view();
	printf("PASS kv_geometry\n");
	return 0;
}
