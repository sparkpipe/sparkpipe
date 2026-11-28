#pragma once

#include <stdint.h>

#include "inference/kernels/kv.cuh"
#include "sparkpipe/spark_kv_shard.h"
#include "sparkpipe/spark_gpu.h"

#define LM_KV_ACCESS_ERROR_SHARD_NOT_OWNED LM_FRAME_ERROR_SHARD_NOT_OWNED
#define LM_KV_SHARD_UNPACK_BLOCKS 4096u

struct LmKvShardView
{
	LmKvView pages;
	SparkKvShard shard;
};

struct LmKvShardReplicaView
{
	LmKvView pages;
	SparkKvShard shard;
};

struct LmKvShardGatherView
{
	LmKvView pages;
	SparkKvShard shard;
	const uint8_t *keys;
	const uint32_t *key_offset;
	const uint32_t *key_context;
	uint32_t key_begin;
	uint32_t key_end;
};

struct LmKvShardGatherAllView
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
};

#define LM_KV_SHARD_KEYS_ALL 0xffffffffu

template<class Pages>
static __host__ __device__ __forceinline__ uint32_t LmKvKeyWindowBegin(const Pages &)
{
	return(0u);
}

template<class Pages>
static __host__ __device__ __forceinline__ uint32_t LmKvKeyWindowEnd(const Pages &)
{
	return(LM_KV_SHARD_KEYS_ALL);
}

static __host__ __device__ __forceinline__ uint32_t LmKvKeyWindowBegin(const LmKvShardGatherView &view)
{
	return(view.key_begin);
}

static __host__ __device__ __forceinline__ uint32_t LmKvKeyWindowEnd(const LmKvShardGatherView &view)
{
	return(view.key_end);
}

static __host__ __device__ __forceinline__ uint32_t LmKvKeyWindowBegin(const LmKvShardGatherAllView &view)
{
	return(view.key_begin);
}

static __host__ __device__ __forceinline__ uint32_t LmKvKeyWindowEnd(const LmKvShardGatherAllView &view)
{
	return(view.key_end);
}

template<class Geometry>
static __host__ __forceinline__ int32_t LmKvShardViewInitialize(
	LmKvShardView *view,
	uint8_t *pool,
	const uint32_t *page_table,
	uint32_t page_table_stride,
	uint32_t sequence_count,
	uint32_t pool_page_count,
	LmKvAccessError *access_error,
	SparkKvShard shard)
{
	if ( view == 0 || !Geometry::kGrows || SparkKvShardValid(shard,Geometry::kPageSlots) == 0u )
		return(-1);
	view->shard = shard;
	return(LmKvViewInitialize(&view->pages,pool,page_table,page_table_stride,sequence_count,pool_page_count,access_error));
}

template<class Geometry>
static __host__ __forceinline__ int32_t LmKvShardReplicaViewInitialize(
	LmKvShardReplicaView *view,
	const LmKvView &pages,
	SparkKvShard shard)
{
	if ( view == 0 || !Geometry::kGrows || SparkKvShardValid(shard,Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(pages) )
		return(-1);
	view->pages = pages;
	view->shard = shard;
	return(0);
}

template<class Geometry>
static __host__ __forceinline__ int32_t LmKvShardGatherViewInitialize(
	LmKvShardGatherView *view,
	const LmKvView &pages,
	SparkKvShard shard,
	const uint8_t *keys,
	const uint32_t *key_offset,
	const uint32_t *key_context)
{
	if ( view == 0 || !Geometry::kGrows || SparkKvShardValid(shard,Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(pages) ||
		keys == 0 || key_offset == 0 || key_context == 0 )
		return(-1);
	view->pages = pages;
	view->shard = shard;
	view->keys = keys;
	view->key_offset = key_offset;
	view->key_context = key_context;
	view->key_begin = 0u;
	view->key_end = LM_KV_SHARD_KEYS_ALL;
	return(0);
}

static __host__ __forceinline__ int32_t LmKvShardGatherViewWindow(LmKvShardGatherView *view, uint32_t key_begin, uint32_t key_end)
{
	if ( view == 0 || key_end <= key_begin )
		return(-1);
	view->key_begin = key_begin;
	view->key_end = key_end;
	return(0);
}

template<class Geometry>
static __host__ __forceinline__ int32_t LmKvShardGatherAllViewInitialize(
	LmKvShardGatherAllView *view,
	const LmKvView &pages,
	SparkKvShard owner_shard,
	const uint8_t *keys,
	uint64_t rank_stride,
	const uint32_t *key_offset,
	const uint32_t *key_context)
{
	if ( view == 0 || !Geometry::kGrows || SparkKvShardValid(owner_shard,Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(pages) ||
		keys == 0 || key_offset == 0 || key_context == 0 )
		return(-1);
	view->pages = pages;
	view->shard.degree = 1u;
	view->shard.rank = 0u;
	view->shard.grain = 1u;
	view->owner_shard = owner_shard;
	view->keys = keys;
	view->rank_stride = rank_stride;
	view->key_offset = key_offset;
	view->key_context = key_context;
	view->key_begin = 0u;
	view->key_end = LM_KV_SHARD_KEYS_ALL;
	return(0);
}

template<class Geometry>
static __host__ __device__ __forceinline__ uint64_t LmKvShardPageStride(SparkKvShard shard)
{
	return((uint64_t)Geometry::kPageBytes / shard.degree);
}

template<class Geometry>
static __device__ __forceinline__ uint32_t LmKvShardReportForeign(
	const LmKvView &pages,
	SparkKvShard shard,
	uint32_t sequence,
	uint32_t position,
	uint32_t row,
	LmKvAccessKind access_kind)
{
	if ( SparkKvShardOwns(shard,position) != 0u )
		return(0u);
	LmKvReportRequiredAccessFailure(
		pages,
		LM_KV_ACCESS_ERROR_SHARD_NOT_OWNED,
		access_kind,
		row,
		sequence,
		position,
		Geometry::PageOf(position));
	return(1u);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(
	const LmKvShardView &view,
	uint32_t sequence,
	uint32_t position,
	uint32_t row,
	LmKvAccessKind access_kind)
{
	uint32_t physical_page;

	if ( view.shard.degree == 1u )
		return(LmKvSlotRequired<Geometry>(view.pages,sequence,position,row,access_kind));
	if ( LmKvShardReportForeign<Geometry>(view.pages,view.shard,sequence,position,row,access_kind) != 0u )
		return(0);
	physical_page = LmKvPhysicalPageRequired<Geometry>(
		view.pages,sequence,position,row,access_kind);
	if ( physical_page == LM_KV_PAGE_UNMAPPED )
		return(0);
	return(view.pages.pool
		+ (uint64_t)physical_page * LmKvShardPageStride<Geometry>(view.shard)
		+ (uint64_t)SparkKvShardSlotInPage(view.shard,Geometry::kPageSlots,position) * Geometry::kSlotBytes);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(
	const LmKvShardReplicaView &view,
	uint32_t sequence,
	uint32_t position,
	uint32_t row,
	LmKvAccessKind access_kind)
{
	if ( LmKvShardReportForeign<Geometry>(view.pages,view.shard,sequence,position,row,access_kind) != 0u )
		return(0);
	return(LmKvSlotRequired<Geometry>(view.pages,sequence,position,row,access_kind));
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(
	const LmKvShardGatherView &view,
	uint32_t sequence,
	uint32_t position,
	uint32_t row,
	LmKvAccessKind access_kind)
{
	if ( LmKvShardReportForeign<Geometry>(view.pages,view.shard,sequence,position,row,access_kind) != 0u )
		return(0);
	const uint32_t local = SparkKvShardLocalIndex(view.shard,position);
	if ( sequence >= view.pages.sequence_count || position >= view.key_context[sequence] || local < view.key_begin || local >= view.key_end )
	{
		LmKvReportRequiredAccessFailure(
			view.pages,
			sequence >= view.pages.sequence_count ? LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE : LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE,
			access_kind,
			row,
			sequence,
			position,
			Geometry::PageOf(position));
		return(0);
	}
	return(view.keys + ((uint64_t)view.key_offset[sequence] + local - view.key_begin) * Geometry::kSlotBytes);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(
	const LmKvShardGatherAllView &view,
	uint32_t sequence,
	uint32_t position,
	uint32_t row,
	LmKvAccessKind access_kind)
{
	const uint32_t owner = SparkKvShardOwner(view.owner_shard,position);
	const uint32_t local = SparkKvShardLocalIndex(view.owner_shard,position);
	if ( sequence >= view.pages.sequence_count || position >= view.key_context[sequence] || local < view.key_begin || local >= view.key_end )
	{
		LmKvReportRequiredAccessFailure(
			view.pages,
			sequence >= view.pages.sequence_count ? LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE : LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE,
			access_kind,
			row,
			sequence,
			position,
			Geometry::PageOf(position));
		return(0);
	}
	return(view.keys + (uint64_t)owner * view.rank_stride + ((uint64_t)view.key_offset[sequence] + local - view.key_begin) * Geometry::kSlotBytes);
}

struct LmKvAnyView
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
};

static __host__ __forceinline__ LmKvAnyView LmKvToAnyView(const LmKvShardView &view)
{
	const LmKvAnyView out = { view.pages, view.shard, view.shard, 0u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL };
	return out;
}

static __host__ __forceinline__ LmKvAnyView LmKvToAnyView(const LmKvShardGatherView &view)
{
	const LmKvAnyView out = { view.pages, view.shard, view.shard, 1u, view.keys, 0u, view.key_offset, view.key_context, view.key_begin, view.key_end };
	return out;
}

static __host__ __forceinline__ LmKvAnyView LmKvToAnyView(const LmKvShardGatherAllView &view)
{
	const LmKvAnyView out = { view.pages, view.shard, view.owner_shard, 2u, view.keys, view.rank_stride, view.key_offset, view.key_context, view.key_begin, view.key_end };
	return out;
}

static __host__ __forceinline__ LmKvAnyView LmKvToAnyView(const LmKvShardReplicaView &view)
{
	const LmKvAnyView out = { view.pages, view.shard, view.shard, 3u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL };
	return out;
}

#if defined(__CUDACC__) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardStoreLaunch(
	LmKvShardView view,
	const uint16_t *rows_bf16,
	const uint32_t *sequence_of_row,
	const uint32_t *position_of_row,
	uint32_t row_count,
	uint32_t elements,
	SparkGpuStream stream)
{
	(void)THREADS;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_store_256, dim3(row_count, 1u, 1u), 256u, 0u, stream,
		view, rows_bf16, sequence_of_row, position_of_row, row_count, elements, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardPathMoveLaunch(
	LmKvShardView view,
	const uint32_t *sequence_of_row,
	const uint32_t *path_rows,
	const uint32_t *path_count,
	const uint32_t *slots,
	uint32_t rows,
	uint32_t elements,
	SparkGpuStream stream)
{
	(void)THREADS;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_path_move_256, dim3(rows, 1u, 1u), 256u, 0u, stream,
		view, sequence_of_row, path_rows, path_count, slots, elements, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}

template<uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardRemapLaunch(
	SparkKvShard shard,
	SparkKvShardSectionLayout layout,
	const uint32_t *old_bound,
	uint32_t capacity,
	uint32_t *table,
	SparkGpuStream stream)
{
	const uint32_t blocks = (capacity + 255u) / 256u;
	(void)THREADS;
	if ( old_bound == 0 || table == 0 || capacity == 0u || shard.degree == 0u || shard.grain == 0u ||
		(layout.keys != 0u && (layout.chunk_bytes == 0u || layout.slot_bytes == 0u || layout.chunk_bytes % layout.slot_bytes != 0u)) )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	const uint32_t chunk_slots = layout.keys == 0u ? 1u : (uint32_t)(layout.chunk_bytes / layout.slot_bytes);
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_remap_256,
		dim3(blocks < LM_KV_SHARD_UNPACK_BLOCKS ? blocks : LM_KV_SHARD_UNPACK_BLOCKS, 1u, 1u), 256u, 0u, stream,
		shard.degree, shard.grain, chunk_slots, old_bound, capacity, table);
}

template<uint32_t THREADS = 256u>
static inline SparkGpuError LmKvRowsRemapLaunch(
	const uint32_t *position_of_row,
	uint32_t row_count,
	uint32_t tail_slot,
	uint32_t capacity,
	uint32_t *table,
	LmKvAccessError *error,
	SparkGpuStream stream)
{
	(void)THREADS;
	if ( position_of_row == 0 || table == 0 || row_count == 0u || capacity == 0u )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_rows_remap_256,
		dim3((row_count + 255u) / 256u, 1u, 1u), 256u, 0u, stream,
		position_of_row, row_count, tail_slot, capacity, table, error);
}

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardGatherPackLaunch(
	LmKvShardView view,
	const uint32_t *sequences,
	const uint32_t *key_offset,
	const uint32_t *key_context,
	uint32_t sequence_count,
	uint32_t most_keys,
	uint8_t *keys,
	SparkGpuStream stream)
{
	(void)THREADS;
	if ( sequences == 0 || key_offset == 0 || key_context == 0 || keys == 0 || sequence_count == 0u || most_keys == 0u ||
		SparkKvShardValid(view.shard,Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(view.pages) )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_gather_pack_256,
		dim3(most_keys, sequence_count, 1u), 256u, 0u, stream,
		view, sequences, key_offset, key_context, 0u, LM_KV_SHARD_KEYS_ALL, keys, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}

template<class Geometry, uint32_t THREADS = 256u>
static inline SparkGpuError LmKvShardGatherPackRangeLaunch(
	LmKvShardView view,
	const uint32_t *sequences,
	const uint32_t *key_offset,
	const uint32_t *key_context,
	uint32_t sequence_count,
	uint32_t key_begin,
	uint32_t key_end,
	uint8_t *keys,
	SparkGpuStream stream)
{
	(void)THREADS;
	if ( sequences == 0 || key_offset == 0 || key_context == 0 || keys == 0 || sequence_count == 0u || key_end <= key_begin ||
		SparkKvShardValid(view.shard,Geometry::kPageSlots) == 0u || !LmKvViewIsConfigured(view.pages) )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_gather_pack_256,
		dim3(key_end - key_begin, sequence_count, 1u), 256u, 0u, stream,
		view, sequences, key_offset, key_context, key_begin, key_end, keys, Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}
#endif
