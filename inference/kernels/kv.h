#pragma once

#include <stdint.h>

#define LM_KV_PAGE_UNMAPPED 0xffffffffu
#define LM_KV_POSITION_UNUSED 0xffffffffu

typedef enum LmKvAccessKind
{
	LM_KV_ACCESS_READ = 1u,
	LM_KV_ACCESS_WRITE = 2u
} LmKvAccessKind;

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
} LmKvView;

static inline void LmKvAccessErrorReset(LmKvAccessError *error)
{
	LmFrameErrorReset(error);
}

static inline int32_t LmKvViewReady(const LmKvView *v)
{
	if (v == 0 || v->pool == 0 || v->page_table == 0 || v->access_error == 0) {
		return 0;
	}
	return (v->page_table_stride != 0u && v->sequence_count != 0u && v->pool_page_count != 0u) ? 1 : 0;
}

static inline int32_t LmKvViewInitFrom(LmKvView *view, const LmKvView *src)
{
	if (view == 0) {
		return -1;
	}
	*view = *src;
	return LmKvViewReady(view) != 0 ? 0 : -1;
}

#define LmKvViewInitialize(vw, pl, pt, pts, sc, ppc, err) \
	LmKvViewInitFrom((vw), &(const LmKvView){ (pl), (pt), (pts), (sc), (ppc), (err) })

static inline int32_t LmKvViewIsConfigured(LmKvView view)
{
	return LmKvViewReady(&view);
}

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#define LM_GPU_LAUNCH_ACTIVE 1
#endif

#if defined(LM_GPU_LAUNCH_ACTIVE)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmKvStoreReq
{
	LmKvView view;
	const uint16_t *rows_bf16;
	const uint32_t *sequence_of_row, *position_of_row;
	uint32_t row_count, elements, page_slots, page_bytes, slot_bytes;
} LmKvStoreReq;

typedef struct LmKvStoreShard
{
	LmKvView pages;
	uint32_t degree, rank, grain;
} LmKvStoreShard;

static inline SparkGpuError LmKvStoreRun(const LmKvStoreReq *r, SparkGpuStream stream)
{
	LmKvStoreShard single = { r->view, 1u, 0u, 1u };
	return AttnSharedSkl2_sh_kv_shard_store_256(
		r->row_count, 1u, 1u, 0u, 1u, stream,
		&single, r->rows_bf16, r->sequence_of_row, r->position_of_row,
		r->row_count, r->elements, r->page_slots, r->page_bytes, r->slot_bytes);
}

#define LmKvStoreLaunchC(vw, rbf, seq, pos, rc, el, ps, pb, sb, sm) \
	LmKvStoreRun(&(const LmKvStoreReq){ \
		(vw), (rbf), (seq), (pos), (rc), (el), (ps), (pb), (sb) }, (sm))
#endif
