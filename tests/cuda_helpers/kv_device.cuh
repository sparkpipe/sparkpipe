#pragma once

#include <stdint.h>
#include "inference/kernels/frame_error.h"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/topk.cuh"
#include "tests/cuda_helpers/inference/kernels/dtype.cuh"

template<class Geometry>
static __host__ __device__ __forceinline__ const uint8_t *LmKvSlot(const LmKvView &view, uint32_t sequence, uint32_t position)
{
	if ( view.pool == 0 || view.page_table == 0 || sequence >= view.sequence_count ) return(0);
	const uint32_t logical_page = position / Geometry::kPageSlots;
	if ( logical_page >= view.page_table_stride ) return(0);
	const uint32_t physical_page = view.page_table[((uint64_t)sequence * view.page_table_stride) + logical_page];
	if ( physical_page == LM_KV_PAGE_UNMAPPED || physical_page >= view.pool_page_count ) return(0);
	return(view.pool + ((uint64_t)physical_page * Geometry::kPageBytes) + ((uint64_t)(position % Geometry::kPageSlots) * Geometry::kSlotBytes));
}

static __device__ __forceinline__ uint32_t LmFrameErrorCompareExchange(uint32_t *address, uint32_t expected, uint32_t desired)
{
#if defined(__CUDA_ARCH__)
	return(atomicCAS(address, expected, desired));
#else
	uint32_t previous = *address;
	if ( previous == expected ) *address = desired;
	return(previous);
#endif
}

static __device__ __forceinline__ void LmFrameErrorPublish(uint32_t *address, uint32_t value)
{
#if defined(__CUDA_ARCH__)
	__threadfence_system();
	atomicExch(address, value);
#else
	*address = value;
#endif
}

#ifndef LM_FRAME_ERROR_REPORT_DEFINED
#define LM_FRAME_ERROR_REPORT_DEFINED 1
static __device__ __forceinline__ void LmFrameErrorReport(LmFrameError *error, uint32_t error_code, uint32_t access_kind, uint32_t row, uint32_t sequence, uint32_t position, uint32_t page)
{
	if ( error == 0 ) return;
	if ( LmFrameErrorCompareExchange(&error->error_code, LM_FRAME_ERROR_NONE, LM_FRAME_ERROR_RECORDING) != LM_FRAME_ERROR_NONE ) return;
	error->access_kind = access_kind;
	error->row = row;
	error->sequence = sequence;
	error->position = position;
	error->page = page;
	LmFrameErrorPublish(&error->error_code, error_code);
}
#endif

static __device__ __forceinline__ bool ProbeKvViewIsConfigured(const LmKvView &view)
{
	return(view.pool != 0 && view.page_table != 0 && view.page_table_stride != 0u && view.sequence_count != 0u && view.pool_page_count != 0u);
}

static __device__ __forceinline__ void LmKvReportRequiredAccessFailure(const LmKvView &view, LmKvAccessErrorCode error_code, LmKvAccessKind access_kind, uint32_t row, uint32_t sequence, uint32_t position, uint32_t page)
{
	LmFrameErrorReport(view.access_error, (uint32_t)error_code, (uint32_t)access_kind, row, sequence, position, page);
}

template<class Geometry>
static __device__ __forceinline__ uint32_t LmKvPhysicalPageRequired(const LmKvView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	if ( view.pool == 0 || view.page_table == 0 || view.page_table_stride == 0u || view.sequence_count == 0u || view.pool_page_count == 0u || view.access_error == 0 )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_INVALID_VIEW, access_kind, row, sequence, position, 0xffffffffu);
		return(LM_KV_PAGE_UNMAPPED);
	}
	if ( sequence >= view.sequence_count )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE, access_kind, row, sequence, position, 0xffffffffu);
		return(LM_KV_PAGE_UNMAPPED);
	}
	const uint32_t logical_page = position / Geometry::kPageSlots;
	if ( logical_page >= view.page_table_stride )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE, access_kind, row, sequence, position, logical_page);
		return(LM_KV_PAGE_UNMAPPED);
	}
	const uint32_t physical_page = view.page_table[((uint64_t)sequence * view.page_table_stride) + logical_page];
	if ( physical_page == LM_KV_PAGE_UNMAPPED )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_PAGE_UNMAPPED, access_kind, row, sequence, position, logical_page);
		return(LM_KV_PAGE_UNMAPPED);
	}
	if ( physical_page >= view.pool_page_count )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_POOL_PAGE_OUT_OF_RANGE, access_kind, row, sequence, position, physical_page);
		return(LM_KV_PAGE_UNMAPPED);
	}
	return(physical_page);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvSlotRequired(const LmKvView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	const uint32_t physical_page = LmKvPhysicalPageRequired<Geometry>(view, sequence, position, row, access_kind);
	if ( physical_page == LM_KV_PAGE_UNMAPPED ) return(0);
	return(view.pool + ((uint64_t)physical_page * Geometry::kPageBytes) + ((uint64_t)(position % Geometry::kPageSlots) * Geometry::kSlotBytes));
}

template<class Geometry>
static __device__ __forceinline__ uint32_t LmKvShardReportForeign(const LmKvView &pages, SparkKvShard shard, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	if ( SparkKvShardOwns(shard, position) != 0u ) return(0u);
	LmKvReportRequiredAccessFailure(pages, LM_KV_ACCESS_ERROR_SHARD_NOT_OWNED, access_kind, row, sequence, position, position / Geometry::kPageSlots);
	return(1u);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(const LmKvShardView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	if ( view.shard.degree == 1u ) return(LmKvSlotRequired<Geometry>(view.pages, sequence, position, row, access_kind));
	if ( LmKvShardReportForeign<Geometry>(view.pages, view.shard, sequence, position, row, access_kind) != 0u ) return(0);
	const uint32_t physical_page = LmKvPhysicalPageRequired<Geometry>(view.pages, sequence, position, row, access_kind);
	if ( physical_page == LM_KV_PAGE_UNMAPPED ) return(0);
	return(view.pages.pool + (uint64_t)physical_page * ((uint64_t)Geometry::kPageBytes / view.shard.degree) +
		(uint64_t)SparkKvShardSlotInPage(view.shard, Geometry::kPageSlots, position) * Geometry::kSlotBytes);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(const LmKvShardGatherView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	if ( LmKvShardReportForeign<Geometry>(view.pages, view.shard, sequence, position, row, access_kind) != 0u ) return(0);
	const uint32_t local = SparkKvShardLocalIndex(view.shard, position);
	if ( sequence >= view.pages.sequence_count || position >= view.key_context[sequence] || local < view.key_begin || local >= view.key_end )
	{
		LmKvReportRequiredAccessFailure(view.pages, sequence >= view.pages.sequence_count ? LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE : LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE, access_kind, row, sequence, position, position / Geometry::kPageSlots);
		return(0);
	}
	return(view.keys + ((uint64_t)view.key_offset[sequence] + local - view.key_begin) * Geometry::kSlotBytes);
}

template<class Geometry>
static __device__ __forceinline__ const uint8_t *LmKvShardSlotRequired(const LmKvShardGatherAllView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	const uint32_t owner = SparkKvShardOwner(view.owner_shard, position);
	const uint32_t local = SparkKvShardLocalIndex(view.owner_shard, position);
	if ( sequence >= view.pages.sequence_count || position >= view.key_context[sequence] || local < view.key_begin || local >= view.key_end )
	{
		LmKvReportRequiredAccessFailure(view.pages, sequence >= view.pages.sequence_count ? LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE : LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE, access_kind, row, sequence, position, position / Geometry::kPageSlots);
		return(0);
	}
	return(view.keys + (uint64_t)owner * view.rank_stride + ((uint64_t)view.key_offset[sequence] + local - view.key_begin) * Geometry::kSlotBytes);
}

#ifndef LM_TOPK_SCORE_DEFINED
#define LM_TOPK_SCORE_DEFINED 1
template<uint32_t SCORE_TRANSFORM>
static __device__ __forceinline__ float LmTopkScore(const float *scores, const uint16_t *logits_bf16, uint64_t index)
{
	const float value = logits_bf16 != 0 ? LmBf16ToFloat(logits_bf16[index]) : scores[index];
	if ( SCORE_TRANSFORM == LM_TOPK_SCORE_SIGMOID ) return(SparkMathSigmoidFast(value));
	if ( SCORE_TRANSFORM == LM_TOPK_SCORE_SQRT_SOFTPLUS ) return(SparkMathSqrtSoftplus(value));
	return(value);
}
#endif
