#pragma once

#include <stdint.h>
#include "inference/kernels/kv.h"
#include "sparkpipe/spark_kv_shard.h"
#include "sparkpipe/spark_gpu.h"

#define LM_KV_ACCESS_ERROR_SHARD_NOT_OWNED LM_FRAME_ERROR_SHARD_NOT_OWNED
#define LM_KV_SHARD_UNPACK_BLOCKS 4096u
#define LM_KV_SHARD_KEYS_ALL 0xffffffffu

typedef struct LmKvShardView { LmKvView pages; SparkKvShard shard; } LmKvShardView;
typedef struct LmKvShardReplicaView { LmKvView pages; SparkKvShard shard; } LmKvShardReplicaView;
typedef struct LmKvShardGatherView { LmKvView pages; SparkKvShard shard; const uint8_t *keys; const uint32_t *key_offset; const uint32_t *key_context; uint32_t key_begin; uint32_t key_end; } LmKvShardGatherView;
typedef struct LmKvShardGatherAllView { LmKvView pages; SparkKvShard shard; SparkKvShard owner_shard; const uint8_t *keys; uint64_t rank_stride; const uint32_t *key_offset; const uint32_t *key_context; uint32_t key_begin; uint32_t key_end; } LmKvShardGatherAllView;
typedef struct LmKvAnyView { LmKvView pages; SparkKvShard shard; SparkKvShard owner_shard; uint32_t mode; const uint8_t *keys; uint64_t rank_stride; const uint32_t *key_offset; const uint32_t *key_context; uint32_t key_begin; uint32_t key_end; } LmKvAnyView;

static inline int32_t LmKvShardViewInitC(LmKvShardView *view, uint32_t page_slots, uint32_t grows, uint8_t *pool,
	const uint32_t *page_table, uint32_t page_table_stride, uint32_t sequence_count, uint32_t pool_page_count,
	LmKvAccessError *access_error, SparkKvShard shard)
{
	if ( view == 0 || grows == 0u || SparkKvShardValid(shard, page_slots) == 0u ) return -1;
	view->shard = shard;
	return LmKvViewInitialize(&view->pages, pool, page_table, page_table_stride, sequence_count, pool_page_count, access_error);
}

static inline int32_t LmKvShardGatherViewWindow(LmKvShardGatherView *view, uint32_t key_begin, uint32_t key_end)
{
	if ( view == 0 || key_end <= key_begin ) return -1;
	view->key_begin = key_begin;
	view->key_end = key_end;
	return 0;
}

static inline int32_t LmKvShardReplicaViewInitC(LmKvShardReplicaView *v, uint32_t page_slots, uint32_t grows, LmKvView p, SparkKvShard sh)
{
	if ( v == 0 || grows == 0u || SparkKvShardValid(sh, page_slots) == 0u || !LmKvViewIsConfigured(p) ) return -1;
	v->pages = p; v->shard = sh; return 0;
}

static inline int32_t LmKvShardGatherViewInitC(LmKvShardGatherView *v, uint32_t page_slots, uint32_t grows, LmKvView p, SparkKvShard sh,
	const uint8_t *keys, const uint32_t *ko, const uint32_t *kc)
{
	if ( v == 0 || grows == 0u || SparkKvShardValid(sh, page_slots) == 0u || !LmKvViewIsConfigured(p) || !keys || !ko || !kc ) return -1;
	v->pages = p; v->shard = sh; v->keys = keys; v->key_offset = ko; v->key_context = kc; v->key_begin = 0u; v->key_end = LM_KV_SHARD_KEYS_ALL; return 0;
}

static inline int32_t LmKvShardGatherAllViewInitC(LmKvShardGatherAllView *v, uint32_t page_slots, uint32_t grows, LmKvView p, SparkKvShard osh,
	const uint8_t *keys, uint64_t rs, const uint32_t *ko, const uint32_t *kc)
{
	const SparkKvShard one = { 1u, 0u, 1u };
	if ( v == 0 || grows == 0u || SparkKvShardValid(osh, page_slots) == 0u || !LmKvViewIsConfigured(p) || !keys || !ko || !kc ) return -1;
	v->pages = p; v->shard = one; v->owner_shard = osh; v->keys = keys; v->rank_stride = rs; v->key_offset = ko; v->key_context = kc; v->key_begin = 0u; v->key_end = LM_KV_SHARD_KEYS_ALL; return 0;
}

static inline LmKvAnyView LmKvShardToAnyView(LmKvShardView view)
{
	LmKvAnyView out = { view.pages, view.shard, view.shard, 0u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL };
	return out;
}

static inline LmKvAnyView LmKvShardGatherToAnyView(LmKvShardGatherView v)
{
	LmKvAnyView out = { v.pages, v.shard, v.shard, 1u, v.keys, 0u, v.key_offset, v.key_context, v.key_begin, v.key_end };
	return out;
}

static inline LmKvAnyView LmKvShardGatherAllToAnyView(LmKvShardGatherAllView v)
{
	LmKvAnyView out = { v.pages, v.shard, v.owner_shard, 2u, v.keys, v.rank_stride, v.key_offset, v.key_context, v.key_begin, v.key_end };
	return out;
}

static inline LmKvAnyView LmKvShardReplicaToAnyView(LmKvShardReplicaView v)
{
	LmKvAnyView out = { v.pages, v.shard, v.shard, 3u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL };
	return out;
}

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmKvShardStoreLaunchC(LmKvShardView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row,
	const uint32_t *position_of_row, uint32_t row_count, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, SparkGpuStream stream)
{
	return AttnSharedSkl2_sh_kv_shard_store_256(row_count, 1u, 1u, 0u, 1u, stream,
		&view, rows_bf16, sequence_of_row, position_of_row, row_count, elements, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmKvShardPathMoveLaunchC(LmKvShardView view, const uint32_t *sequence_of_row, const uint32_t *path_rows,
	const uint32_t *path_count, const uint32_t *slots, uint32_t rows, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, SparkGpuStream stream)
{
	return AttnSharedSkl2_sh_kv_shard_path_move_256(rows, 1u, 1u, 0u, 1u, stream,
		&view, sequence_of_row, path_rows, path_count, slots, elements, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmKvShardRemapLaunchC(SparkKvShard shard, SparkKvShardSectionLayout layout,
	const uint32_t *old_bound, uint32_t capacity, uint32_t *table, SparkGpuStream stream)
{
	const uint32_t blocks = (capacity + 255u) / 256u;
	uint32_t chunk_slots;
	if ( old_bound == 0 || table == 0 || capacity == 0u || shard.degree == 0u || shard.grain == 0u ||
		(layout.keys != 0u && (layout.chunk_bytes == 0u || layout.slot_bytes == 0u || layout.chunk_bytes % layout.slot_bytes != 0u)) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	chunk_slots = layout.keys == 0u ? 1u : (uint32_t)(layout.chunk_bytes / layout.slot_bytes);
	return AttnSharedSkl2_sh_kv_shard_remap_256(blocks < LM_KV_SHARD_UNPACK_BLOCKS ? blocks : LM_KV_SHARD_UNPACK_BLOCKS, 1u, 1u, 0u, 1u, stream,
		shard.degree, shard.grain, chunk_slots, old_bound, capacity, table);
}

static inline SparkGpuError LmKvRowsRemapLaunchC(const uint32_t *position_of_row, uint32_t row_count, uint32_t tail_slot,
	uint32_t capacity, uint32_t *table, LmKvAccessError *error, SparkGpuStream stream)
{
	if ( position_of_row == 0 || table == 0 || row_count == 0u || capacity == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_kv_rows_remap_256((row_count + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
		position_of_row, row_count, tail_slot, capacity, table, error);
}

static inline SparkGpuError LmKvShardGatherPackRangeBaseLaunchC(LmKvShardView view, const uint32_t *sequences, const uint32_t *key_offset,
	const uint32_t *key_context, uint32_t sequence_count, uint32_t key_begin, uint32_t key_end, uint32_t out_base, uint32_t grid_x,
	uint8_t *keys, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, SparkGpuStream stream)
{
	if ( sequences == 0 || key_offset == 0 || key_context == 0 || keys == 0 || sequence_count == 0u || grid_x == 0u || out_base > key_begin ||
		SparkKvShardValid(view.shard, page_slots) == 0u || !LmKvViewIsConfigured(view.pages) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_kv_shard_gather_pack_256(grid_x, sequence_count, 1u, 0u, 1u, stream,
		&view, sequences, key_offset, key_context, key_begin, key_end, out_base, keys, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmKvShardGatherPackRangeLaunchC(LmKvShardView view, const uint32_t *sequences, const uint32_t *key_offset,
	const uint32_t *key_context, uint32_t sequence_count, uint32_t key_begin, uint32_t key_end, uint32_t grid_x,
	uint8_t *keys, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, SparkGpuStream stream)
{
	return LmKvShardGatherPackRangeBaseLaunchC(view, sequences, key_offset, key_context, sequence_count, key_begin, key_end, 0u, grid_x,
		keys, page_slots, page_bytes, slot_bytes, stream);
}
#endif
