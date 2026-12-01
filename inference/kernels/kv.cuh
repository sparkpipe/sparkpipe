#pragma once

#include <stdint.h>

#define LM_KV_PAGE_UNMAPPED 0xffffffffu
#define LM_KV_POSITION_UNUSED 0xffffffffu

typedef enum LmKvAccessKind
{
	LM_KV_ACCESS_READ = 1u,
	LM_KV_ACCESS_WRITE = 2u
}
LmKvAccessKind;

#include "inference/kernels/frame_error.h"

typedef LmFrameError LmKvAccessError;
typedef LmFrameErrorCode LmKvAccessErrorCode;

#define LM_KV_ACCESS_ERROR_NONE LM_FRAME_ERROR_NONE
#define LM_KV_ACCESS_ERROR_INVALID_VIEW LM_FRAME_ERROR_INVALID_VIEW
#define LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE
#define LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE
#define LM_KV_ACCESS_ERROR_PAGE_UNMAPPED LM_FRAME_ERROR_PAGE_UNMAPPED
#define LM_KV_ACCESS_ERROR_POOL_PAGE_OUT_OF_RANGE LM_FRAME_ERROR_POOL_PAGE_OUT_OF_RANGE
#define LM_KV_ACCESS_ERROR_INVALID_GQA_GEOMETRY LM_FRAME_ERROR_INVALID_GQA_GEOMETRY
#define LM_KV_ACCESS_ERROR_RECORDING LM_FRAME_ERROR_RECORDING

typedef struct LmKvView
{
	uint8_t *pool;
	const uint32_t *page_table;
	uint32_t page_table_stride;
	uint32_t sequence_count;
	uint32_t pool_page_count;
	LmKvAccessError *access_error;
}
LmKvView;

static inline void LmKvAccessErrorReset(LmKvAccessError *error) { LmFrameErrorReset(error); }

static inline int32_t LmKvViewInitialize(LmKvView *view, uint8_t *pool, const uint32_t *page_table,
	uint32_t page_table_stride, uint32_t sequence_count, uint32_t pool_page_count, LmKvAccessError *access_error)
{
	if ( view == 0 ) return(-1);
	view->pool = pool;
	view->page_table = page_table;
	view->page_table_stride = page_table_stride;
	view->sequence_count = sequence_count;
	view->pool_page_count = pool_page_count;
	view->access_error = access_error;
	return (pool && page_table && page_table_stride && sequence_count && pool_page_count && access_error) ? 0 : -1;
}

static inline int32_t LmKvViewIsConfigured(LmKvView view)
{
	return (view.pool != 0 && view.page_table != 0 && view.page_table_stride != 0u &&
		view.sequence_count != 0u && view.pool_page_count != 0u && view.access_error != 0);
}

#if defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#define LM_GPU_LAUNCH_ACTIVE 1
#endif

#if defined(LM_GPU_LAUNCH_ACTIVE) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmKvStoreLaunchC(LmKvView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row,
	const uint32_t *position_of_row, uint32_t row_count, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, SparkGpuStream stream)
{
	struct { LmKvView pages; uint32_t degree, rank, grain; } single = { view, 1u, 0u, 1u };
	return AttnSharedSkl2_sh_kv_shard_store_256(row_count, 1u, 1u, 0u, 1u, stream,
		&single, rows_bf16, sequence_of_row, position_of_row, row_count, elements, page_slots, page_bytes, slot_bytes);
}
#endif

#ifdef __cplusplus
template<uint32_t SLOT_BYTES, uint32_t PAGE_SLOTS, bool GROWS>
struct LmKvGeometry
{
	static constexpr uint32_t kSlotBytes = SLOT_BYTES;
	static constexpr uint32_t kPageSlots = PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = SLOT_BYTES * PAGE_SLOTS;
	static constexpr bool kGrows = GROWS;
	static_assert(PAGE_SLOTS != 0u && (PAGE_SLOTS & (PAGE_SLOTS - 1u)) == 0u, "page size must be a power of two so position/page is a shift");
	static_assert(SLOT_BYTES % 16u == 0u, "slot must be 16-byte aligned so a cache read is a vector load");
	static_assert(GROWS || PAGE_SLOTS == 1u, "a non-growing pool holds one slot per sequence; pages have no meaning");
	static constexpr uint32_t PageOf(uint32_t position) { return position / PAGE_SLOTS; }
	static constexpr uint32_t SlotInPage(uint32_t position) { return position % PAGE_SLOTS; }
	static constexpr uint64_t PagesForTokens(uint64_t tokens) { return (tokens + PAGE_SLOTS - 1u) / PAGE_SLOTS; }
	static constexpr uint64_t PoolBytes(uint64_t pages) { return pages * (uint64_t)kPageBytes; }
};

template<class Geometry>
static inline uint64_t LmKvBytesForSequence(uint32_t length) { return (uint64_t)Geometry::PagesForTokens(length) * (uint64_t)Geometry::kPageBytes; }
template<uint32_t ELEMENT_BITS, uint32_t LATENT_ELEMENTS, uint32_t ROPE_ELEMENTS, uint32_t PAGE_SLOTS>
using LmKvLatent = LmKvGeometry<(((LATENT_ELEMENTS + ROPE_ELEMENTS) * ELEMENT_BITS) / 8u), PAGE_SLOTS, true>;
template<uint32_t ELEMENT_BITS, uint32_t KV_HEADS, uint32_t HEAD_DIM, uint32_t PAGE_SLOTS>
using LmKvHeads = LmKvGeometry<((KV_HEADS * HEAD_DIM * 2u * ELEMENT_BITS) / 8u), PAGE_SLOTS, true>;
template<uint32_t STATE_BYTES>
using LmKvState = LmKvGeometry<STATE_BYTES, 1u, false>;

#if defined(LM_GPU_LAUNCH_ACTIVE) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvStoreLaunch(LmKvView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row,
	const uint32_t *position_of_row, uint32_t row_count, uint32_t elements, SparkGpuStream stream)
{
	(void)THREADS;
	return LmKvStoreLaunchC(view, rows_bf16, sequence_of_row, position_of_row, row_count, elements,
		Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, stream);
}
#endif
#endif
