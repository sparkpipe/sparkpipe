#pragma once
#include_next "inference/kernels/kv.cuh"

static inline void LmKvReportRequiredAccessFailure(const LmKvView &view, LmKvAccessErrorCode error_code, LmKvAccessKind access_kind, uint32_t row, uint32_t sequence, uint32_t position, uint32_t page)
{
	LmFrameErrorReport(view.access_error, (uint32_t)error_code, (uint32_t)access_kind, row, sequence, position, page);
}

static inline bool LmKvCheckSequence(const LmKvView &view, uint32_t row, uint32_t sequence)
{
	if ( view.pool == 0 || view.page_table == 0 || view.page_table_stride == 0u || view.sequence_count == 0u || view.pool_page_count == 0u || view.access_error == 0 )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_INVALID_VIEW, LM_KV_ACCESS_READ, row, sequence, 0xffffffffu, 0xffffffffu);
		return(false);
	}
	if ( sequence >= view.sequence_count )
	{
		LmKvReportRequiredAccessFailure(view, LM_KV_ACCESS_ERROR_SEQUENCE_OUT_OF_RANGE, LM_KV_ACCESS_READ, row, sequence, 0xffffffffu, 0xffffffffu);
		return(false);
	}
	return(true);
}

template<class Geometry>
static inline uint32_t LmKvPhysicalPageRequired(const LmKvView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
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
static inline const uint8_t *LmKvSlotRequired(const LmKvView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	const uint32_t physical_page = LmKvPhysicalPageRequired<Geometry>(view, sequence, position, row, access_kind);
	if ( physical_page == LM_KV_PAGE_UNMAPPED ) return(0);
	return(view.pool + ((uint64_t)physical_page * Geometry::kPageBytes) + ((uint64_t)(position % Geometry::kPageSlots) * Geometry::kSlotBytes));
}

template<class Geometry>
static inline uint8_t *LmKvSlotMutableRequired(const LmKvView &view, uint32_t sequence, uint32_t position, uint32_t row)
{
	return((uint8_t *)LmKvSlotRequired<Geometry>(view, sequence, position, row, LM_KV_ACCESS_WRITE));
}

template<class Geometry, uint32_t THREADS>
static inline void LmKvStoreKernel(LmKvView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row, const uint32_t *position_of_row, uint32_t row_count, uint32_t elements)
{
	const uint32_t row = blockIdx.x;
	if ( row >= row_count || threadIdx.x != 0u )
		return;
	uint8_t *slot = LmKvSlotMutableRequired<Geometry>(view, sequence_of_row[row], position_of_row[row], row);
	if ( slot == 0 )
		return;
	memcpy(slot, rows_bf16 + (uint64_t)row * elements, (size_t)elements * sizeof(uint16_t));
}
