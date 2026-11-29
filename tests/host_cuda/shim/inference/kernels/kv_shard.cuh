#pragma once
#include_next "inference/kernels/kv_shard.cuh"

template<class Geometry>
static inline uint32_t LmKvShardReportForeign(const LmKvView &pages, SparkKvShard shard, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	if ( SparkKvShardOwns(shard, position) != 0u ) return(0u);
	LmKvReportRequiredAccessFailure(pages, LM_KV_ACCESS_ERROR_SHARD_NOT_OWNED, access_kind, row, sequence, position, position / Geometry::kPageSlots);
	return(1u);
}

template<class Geometry>
static inline const uint8_t *LmKvShardSlotRequired(const LmKvShardView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
{
	if ( view.shard.degree == 1u ) return(LmKvSlotRequired<Geometry>(view.pages, sequence, position, row, access_kind));
	if ( LmKvShardReportForeign<Geometry>(view.pages, view.shard, sequence, position, row, access_kind) != 0u ) return(0);
	const uint32_t physical_page = LmKvPhysicalPageRequired<Geometry>(view.pages, sequence, position, row, access_kind);
	if ( physical_page == LM_KV_PAGE_UNMAPPED ) return(0);
	return(view.pages.pool + (uint64_t)physical_page * ((uint64_t)Geometry::kPageBytes / view.shard.degree) +
		(uint64_t)SparkKvShardSlotInPage(view.shard, Geometry::kPageSlots, position) * Geometry::kSlotBytes);
}

template<class Geometry>
static inline const uint8_t *LmKvShardSlotRequired(const LmKvShardGatherView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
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
static inline const uint8_t *LmKvShardSlotRequired(const LmKvShardGatherAllView &view, uint32_t sequence, uint32_t position, uint32_t row, LmKvAccessKind access_kind)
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

template<class Geometry, uint32_t THREADS>
static inline void LmKvShardStoreKernel(LmKvShardView view, const uint16_t *rows_bf16, const uint32_t *sequence_of_row, const uint32_t *position_of_row, uint32_t row_count, uint32_t elements)
{
	const uint32_t row = blockIdx.x;
	if ( row >= row_count || threadIdx.x != 0u || SparkKvShardOwns(view.shard, position_of_row[row]) == 0u )
		return;
	uint8_t *slot = (uint8_t *)LmKvShardSlotRequired<Geometry>(view, sequence_of_row[row], position_of_row[row], row, LM_KV_ACCESS_WRITE);
	if ( slot == 0 )
		return;
	memcpy(slot, rows_bf16 + (uint64_t)row * elements, (size_t)elements * sizeof(uint16_t));
}

template<uint32_t SLOT_BYTES, uint32_t PAGE_SLOTS, uint32_t THREADS>
static inline SparkGpuError LmKvShardGatherUnpackLaunch(
	SparkKvShard shard,
	const uint8_t *gathered,
	uint64_t chunk_bytes,
	uint64_t section_offset,
	const uint32_t *sequences,
	const uint32_t *key_offset,
	const uint32_t *key_context,
	const uint32_t *page_base,
	uint32_t sequence_count,
	uint32_t most_context,
	uint32_t page_table_stride,
	uint32_t *page_table,
	uint8_t *pages,
	SparkGpuStream stream)
{
	(void)THREADS;
	(void)stream;
	if ( gathered == 0 || sequences == 0 || key_offset == 0 || key_context == 0 || page_base == 0 || pages == 0 ||
		sequence_count == 0u || most_context == 0u || page_table_stride == 0u || SparkKvShardValid(shard, PAGE_SLOTS) == 0u ||
		chunk_bytes == 0u || chunk_bytes % SLOT_BYTES != 0u || section_offset % SLOT_BYTES != 0u )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	const uint64_t chunk_slots = chunk_bytes / SLOT_BYTES;
	for (uint32_t entry = 0u; entry < sequence_count; ++entry)
	{
		const uint32_t seq = sequences[entry], ctx = key_context[seq];
		const uint64_t seq_off = key_offset[seq], base = page_base[seq];
		if ( page_table != 0 )
		{
			const uint32_t np = (ctx + PAGE_SLOTS - 1u) / PAGE_SLOTS;
			for (uint32_t p = 0u; p < np && p < page_table_stride; ++p)
				page_table[(uint64_t)seq * page_table_stride + p] = (uint32_t)base + p;
		}
		const uint64_t base_slot = section_offset / SLOT_BYTES + seq_off;
		for (uint32_t pos = 0u; pos < ctx; ++pos)
		{
			const uint64_t slot_idx = base_slot + SparkKvShardLocalIndex(shard, pos);
			const uint64_t chunk = slot_idx / chunk_slots;
			const uint64_t rem = slot_idx - chunk * chunk_slots;
			const uint8_t *src = gathered + (chunk * shard.degree + SparkKvShardOwner(shard, pos)) * chunk_bytes + rem * SLOT_BYTES;
			uint8_t *dst = pages + ((base + pos / PAGE_SLOTS) * PAGE_SLOTS + pos % PAGE_SLOTS) * SLOT_BYTES;
			memcpy(dst, src, SLOT_BYTES);
		}
	}
	return(SPARK_GPU_SUCCESS);
}
