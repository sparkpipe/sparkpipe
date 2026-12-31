#pragma once

#include "inference/kernels/kv.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_kv_shard.h"
#include <stdint.h>

#define LM_KV_ACCESS_ERROR_SHARD_NOT_OWNED LM_FRAME_ERROR_SHARD_NOT_OWNED
#define LM_KV_SHARD_UNPACK_BLOCKS 4096u
#define LM_KV_SHARD_KEYS_ALL 0xffffffffu

static inline uint32_t LmIdxShardSpanBad(SparkKvShard shard, uint32_t rows, uint32_t keep)
{
	return (rows == 0u || keep == 0u || shard.degree == 0u || shard.grain == 0u) ? 1u : 0u;
}

typedef struct LmKvShardView
{
	LmKvView pages;
	SparkKvShard shard;
} LmKvShardView;

typedef struct LmKvShardReplicaView
{
	LmKvView pages;
	SparkKvShard shard;
} LmKvShardReplicaView;

typedef struct LmKvShardGatherView
{
	LmKvView pages;
	SparkKvShard shard;
	const uint8_t *keys;
	const uint32_t *key_offset;
	const uint32_t *key_context;
	uint32_t key_begin;
	uint32_t key_end;
} LmKvShardGatherView;

typedef struct LmKvShardGatherAllView
{
	LmKvView pages;
	SparkKvShard shard;
	SparkKvShard owner_shard;
	const uint8_t *keys;
	uint64_t rank_stride;
	const uint32_t *key_offset;
	const uint32_t *key_context;
	uint32_t key_begin;
	uint32_t key_end;
} LmKvShardGatherAllView;

typedef struct LmKvAnyView
{
	LmKvView pages;
	SparkKvShard shard;
	SparkKvShard owner_shard;
	uint32_t mode;
	const uint8_t *keys;
	uint64_t rank_stride;
	const uint32_t *key_offset;
	const uint32_t *key_context;
	uint32_t key_begin;
	uint32_t key_end;
} LmKvAnyView;

typedef struct LmKvViewInitReq
{
	LmKvShardView *view;
	uint32_t page_slots;
	uint32_t grows;
	uint8_t *pool;
	const uint32_t *page_table;
	uint32_t page_table_stride;
	uint32_t sequence_count;
	uint32_t pool_page_count;
	LmKvAccessError *access_error;
	SparkKvShard shard;
} LmKvViewInitReq;

static inline int32_t LmKvViewInitRun(const LmKvViewInitReq *q)
{
	if ( q->view == 0 || q->grows == 0u || SparkKvShardValid(q->shard, q->page_slots) == 0u )
		return -1;
	q->view->shard = q->shard;
	return LmKvViewInitialize(
		&q->view->pages, q->pool, q->page_table, q->page_table_stride,
		q->sequence_count, q->pool_page_count, q->access_error);
}

#define LmKvShardViewInitC(vw_, ps_, gr_, pl_, pt_, pts_, sc_, ppc_, ae_, sh_) \
	LmKvViewInitRun(&(const LmKvViewInitReq){ \
		(vw_), (ps_), (gr_), (pl_), (pt_), (pts_), (sc_), (ppc_), (ae_), (sh_) })

static inline int32_t LmKvGatherWin(LmKvShardGatherView *view, uint32_t key_begin, uint32_t key_end)
{
	if ( view == 0 || key_end <= key_begin )
		return -1;
	view->key_begin = key_begin;
	view->key_end = key_end;
	return 0;
}

#define LmKvShardGatherViewWindow LmKvGatherWin

typedef struct LmKvGatherInitReq
{
	LmKvShardGatherView *gv;
	LmKvShardGatherAllView *av;
	uint32_t page_slots;
	uint32_t grows;
	LmKvView pages;
	SparkKvShard shard;
	const uint8_t *keys;
	uint64_t rank_stride;
	const uint32_t *key_offset;
	const uint32_t *key_context;
} LmKvGatherInitReq;

static inline uint32_t LmKvGatherReqOk(const LmKvGatherInitReq *q)
{
	if ( q->grows == 0u || SparkKvShardValid(q->shard, q->page_slots) == 0u )
		return 0u;
	if ( !LmKvViewIsConfigured(q->pages) || q->keys == 0 )
		return 0u;
	return q->key_offset != 0 && q->key_context != 0 ? 1u : 0u;
}

static inline int32_t LmKvGatherInitRun(const LmKvGatherInitReq *q)
{
	if ( (q->gv == 0 && q->av == 0) || LmKvGatherReqOk(q) == 0u )
		return -1;
	if ( q->gv != 0 )
	{
		q->gv->pages = q->pages;
		q->gv->shard = q->shard;
		q->gv->keys = q->keys;
		q->gv->key_offset = q->key_offset;
		q->gv->key_context = q->key_context;
		q->gv->key_begin = 0u;
		q->gv->key_end = LM_KV_SHARD_KEYS_ALL;
		return 0;
	}
	const SparkKvShard one = { 1u, 0u, 1u };
	q->av->pages = q->pages;
	q->av->shard = one;
	q->av->owner_shard = q->shard;
	q->av->keys = q->keys;
	q->av->rank_stride = q->rank_stride;
	q->av->key_offset = q->key_offset;
	q->av->key_context = q->key_context;
	q->av->key_begin = 0u;
	q->av->key_end = LM_KV_SHARD_KEYS_ALL;
	return 0;
}

#define LmKvShardGatherViewInitC(v_, ps_, gr_, p_, sh_, ky_, ko_, kc_) \
	LmKvGatherInitRun(&(const LmKvGatherInitReq){ \
		(v_), 0, (ps_), (gr_), (p_), (sh_), (ky_), 0u, (ko_), (kc_) })

#define LmKvShardGatherAllViewInitC(v_, ps_, gr_, p_, osh_, ky_, rs_, ko_, kc_) \
	LmKvGatherInitRun(&(const LmKvGatherInitReq){ \
		0, (v_), (ps_), (gr_), (p_), (osh_), (ky_), (rs_), (ko_), (kc_) })

static inline LmKvAnyView LmKvToAny(LmKvShardView view)
{
	const LmKvAnyView out = {
		view.pages, view.shard, view.shard, 0u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL
	};
	return out;
}

#define LmKvShardToAnyView LmKvToAny

static inline LmKvAnyView LmKvGatherAny(LmKvShardGatherView v)
{
	const LmKvAnyView out = {
		v.pages, v.shard, v.shard, 1u, v.keys, 0u,
		v.key_offset, v.key_context, v.key_begin, v.key_end
	};
	return out;
}

#define LmKvShardGatherToAnyView LmKvGatherAny

static inline LmKvAnyView LmKvAllAny(LmKvShardGatherAllView v)
{
	const LmKvAnyView out = {
		v.pages, v.shard, v.owner_shard, 2u, v.keys, v.rank_stride,
		v.key_offset, v.key_context, v.key_begin, v.key_end
	};
	return out;
}

#define LmKvShardGatherAllToAnyView LmKvAllAny

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmKvShardWriteReq
{
	LmKvShardView view;
	const uint16_t *rows_bf16;
	const uint32_t *sequence_of_row;
	const uint32_t *position_of_row;
	const uint32_t *path_rows;
	const uint32_t *path_count;
	const uint32_t *slots;
	uint32_t row_count;
	uint32_t elements;
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t slot_bytes;
	uint32_t is_move;
	SparkGpuStream stream;
} LmKvShardWriteReq;

static inline SparkGpuError LmKvShardWriteRun(const LmKvShardWriteReq *q)
{
	if ( q->is_move != 0u )
		return AttnSharedSkl2_sh_kv_shard_path_move_256(
			q->row_count, 1u, 1u, 0u, 1u, q->stream,
			&q->view, q->sequence_of_row, q->path_rows, q->path_count, q->slots,
			q->elements, q->page_slots, q->page_bytes, q->slot_bytes);
	return AttnSharedSkl2_sh_kv_shard_store_256(
		q->row_count, 1u, 1u, 0u, 1u, q->stream,
		&q->view, q->rows_bf16, q->sequence_of_row, q->position_of_row,
		q->row_count, q->elements, q->page_slots, q->page_bytes, q->slot_bytes);
}

#define LmKvShardStoreLaunchC(vw_, rb_, sq_, pr_, rc_, el_, ps_, pb_, sb_, sm_) \
	LmKvShardWriteRun(&(const LmKvShardWriteReq){ \
		(vw_), (rb_), (sq_), (pr_), 0, 0, 0, (rc_), (el_), (ps_), (pb_), (sb_), 0u, (sm_) })

#define LmKvShardPathMoveLaunchC(vw_, sq_, prw_, pct_, sl_, rw_, el_, ps_, pb_, sb_, sm_) \
	LmKvShardWriteRun(&(const LmKvShardWriteReq){ \
		(vw_), 0, (sq_), 0, (prw_), (pct_), (sl_), (rw_), (el_), (ps_), (pb_), (sb_), 1u, (sm_) })

typedef struct LmKvRemapReq
{
	SparkKvShard shard;
	SparkKvShardSectionLayout layout;
	const uint32_t *old_bound;
	uint32_t capacity;
	uint32_t *table;
	SparkGpuStream stream;
} LmKvRemapReq;

static inline uint32_t LmKvLayoutBad(SparkKvShardSectionLayout l)
{
	if ( l.keys == 0u )
		return 0u;
	return l.chunk_bytes == 0u || l.slot_bytes == 0u || (l.chunk_bytes % l.slot_bytes) != 0u ? 1u : 0u;
}

static inline SparkGpuError LmKvRemapRun(const LmKvRemapReq *q)
{
	if ( q->old_bound == 0 || q->table == 0 || q->capacity == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( q->shard.degree == 0u || q->shard.grain == 0u || LmKvLayoutBad(q->layout) != 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t blocks = (q->capacity + 255u) / 256u;
	const uint32_t gx = blocks < LM_KV_SHARD_UNPACK_BLOCKS ? blocks : LM_KV_SHARD_UNPACK_BLOCKS;
	const uint32_t chunk_slots = q->layout.keys == 0u
		? 1u : (uint32_t)(q->layout.chunk_bytes / q->layout.slot_bytes);
	return AttnSharedSkl2_sh_kv_shard_remap_256(
		gx, 1u, 1u, 0u, 1u, q->stream,
		q->shard.degree, q->shard.grain, chunk_slots, q->old_bound, q->capacity, q->table);
}

#define LmKvShardRemapLaunchC(sh_, ly_, ob_, cap_, tb_, sm_) \
	LmKvRemapRun(&(const LmKvRemapReq){ (sh_), (ly_), (ob_), (cap_), (tb_), (sm_) })

typedef struct LmKvRowsRemapReq
{
	const uint32_t *position_of_row;
	uint32_t row_count;
	uint32_t tail_slot;
	uint32_t capacity;
	uint32_t *table;
	LmKvAccessError *error;
	SparkGpuStream stream;
} LmKvRowsRemapReq;

static inline SparkGpuError LmKvRowsRemap(const LmKvRowsRemapReq *q)
{
	if ( q->position_of_row == 0 || q->table == 0 || q->row_count == 0u || q->capacity == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_kv_rows_remap_256(
		(q->row_count + 255u) / 256u, 1u, 1u, 0u, 1u, q->stream,
		q->position_of_row, q->row_count, q->tail_slot, q->capacity, q->table, q->error);
}

#define LmKvRowsRemapLaunchC(pr_, rc_, ts_, cap_, tb_, er_, sm_) \
	LmKvRowsRemap(&(const LmKvRowsRemapReq){ (pr_), (rc_), (ts_), (cap_), (tb_), (er_), (sm_) })

typedef struct LmKvPackReq
{
	LmKvShardView view;
	const uint32_t *sequences;
	const uint32_t *key_offset;
	const uint32_t *key_context;
	uint32_t sequence_count;
	uint32_t key_begin;
	uint32_t key_end;
	uint32_t out_base;
	uint32_t grid_x;
	uint8_t *keys;
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t slot_bytes;
	SparkGpuStream stream;
} LmKvPackReq;

static inline uint32_t LmKvPackValid(const LmKvPackReq *q)
{
	if ( q->sequences == 0 || q->key_offset == 0 || q->key_context == 0 || q->keys == 0 )
		return 0u;
	if ( q->sequence_count == 0u || q->grid_x == 0u || q->out_base > q->key_begin )
		return 0u;
	return SparkKvShardValid(q->view.shard, q->page_slots) != 0u && LmKvViewIsConfigured(q->view.pages) ? 1u : 0u;
}

static inline SparkGpuError LmKvPackRun(const LmKvPackReq *q)
{
	if ( LmKvPackValid(q) == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_kv_shard_gather_pack_256(
		q->grid_x, q->sequence_count, 1u, 0u, 1u, q->stream,
		&q->view, q->sequences, q->key_offset, q->key_context,
		q->key_begin, q->key_end, q->out_base, q->keys,
		q->page_slots, q->page_bytes, q->slot_bytes);
}

#define LmKvShardGatherPackRangeBaseLaunchC( \
		vw_, sq_, ko_, kc_, sc_, kb_, ke_, ob_, gx_, ky_, ps_, pb_, sb_, sm_) \
	LmKvPackRun(&(const LmKvPackReq){ \
		(vw_), (sq_), (ko_), (kc_), (sc_), (kb_), (ke_), (ob_), (gx_), (ky_), (ps_), (pb_), (sb_), (sm_) })

#define LmKvShardGatherPackRangeLaunchC(vw_, sq_, ko_, kc_, sc_, kb_, ke_, gx_, ky_, ps_, pb_, sb_, sm_) \
	LmKvPackRun(&(const LmKvPackReq){ \
		(vw_), (sq_), (ko_), (kc_), (sc_), (kb_), (ke_), 0u, (gx_), (ky_), (ps_), (pb_), (sb_), (sm_) })
#endif
