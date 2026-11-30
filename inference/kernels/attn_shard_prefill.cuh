#pragma once

#include "inference/kernels/attn_prefill.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define LM_LATENT_SHARD_PREFILL_MIN_ROWS 17u
#define LM_LATENT_SHARD_QUERIES 32u
#define LM_LATENT_SHARD_ROW_PAD 16u
#define LM_LATENT_SHARD_PREFILL_THREADS ((LM_PREFILL_ATTN_WARPS + 1u) * 32u)
#define LM_LATENT_SHARD_REG_STEPS 11u
#define LM_LATENT_SHARD_SMEM_STEPS_SPARSE 2u
#define LM_LATENT_SHARD_SMEM_BYTES_SPARSE (LM_LATENT_SHARD_SMEM_STEPS_SPARSE * 4u * 32u * 16u)
#define LM_LATENT_SHARD_SMEM_STEP_BYTES (4u * 32u * 16u)
#define LM_LATENT_SHARD_COOP_CHUNK_TILES 1u
#define LM_LATENT_SHARD_COOP_MAX_SPLITS 16u
#define LM_LATENT_SHARD_DEVICES 64u

typedef struct LmLatentShardSelection
{
	const uint32_t *selected_positions;
	const uint32_t *split_positions;
	const uint32_t *split_offsets;
	const uint32_t *fork_positions;
	const uint32_t *slot_offsets;
	uint32_t selected_count;
	uint32_t dense_limit;
	uint32_t record_heads;
	uint32_t record_copies;
	uint32_t empty_rows;
	uint32_t padded_heads;
	float *coop_partials;
	uint32_t *coop_done;
	uint32_t coop_chunk_tiles;
} LmLatentShardSelection;

static inline LmLatentShardSelection LmLatentShardDenseC(uint32_t heads_per_rank, const uint32_t *fork_positions, const uint32_t *slot_offsets)
{
	LmLatentShardSelection selection = { 0, 0, 0, fork_positions, slot_offsets, 0u, 0u, heads_per_rank, 1u, 0u, 0u, 0, 0, 0u };
	return selection;
}

static LM_CONSTEXPR uint64_t LmLatentShardListBytes(uint32_t selected_count)
{
	return ((uint64_t)selected_count + LM_LATENT_SHARD_THREADS) * sizeof(uint32_t);
}

static LM_CONSTEXPR uint32_t LmLatentShardPrefillSharedBytesC(uint32_t dim)
{
	return 2u * 32u * dim * 2u + 2048u * 4u + 2560u + 256u * 4u;
}

static inline uint32_t LmLatentShardPrefillMultiprocessors(void)
{
	static uint32_t known[LM_LATENT_SHARD_DEVICES];
	int device = 0, count = 0;
	if ( SparkGpuGetDevice(&device) != SPARK_GPU_SUCCESS || device < 0 )
		return 1u;
	if ( (uint32_t)device < LM_LATENT_SHARD_DEVICES && known[device] != 0u )
		return known[device];
	if ( SparkGpuDeviceGetAttribute(&count, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != SPARK_GPU_SUCCESS || count < 1 )
		return 1u;
	if ( (uint32_t)device < LM_LATENT_SHARD_DEVICES )
		known[device] = (uint32_t)count;
	return (uint32_t)count;
}

static inline uint32_t LmLatentShardDecodeSplits(uint32_t rows)
{
	return rows >= 16u ? 1u : 16u / rows;
}

static inline uint64_t LmLatentShardDecodeSplitFloats(uint32_t rows, uint32_t total_heads, uint32_t latent)
{
	return (uint64_t)LmLatentShardDecodeSplits(rows) * rows * total_heads * LM_LATENT_SHARD_RECORD_FLOATS(latent);
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmLatentShardPrefillRowsLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope, uint32_t rows_per_block,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale,
	float *partials, uint64_t partial_rank_stride, uint32_t rows, uint32_t split_count, uint64_t split_stride,
	SparkGpuStream stream, LmLatentShardSelection selection)
{
	const uint32_t block_heads = LM_LATENT_SHARD_QUERIES / rows_per_block;
	const uint32_t unsplit_sparse = selection.selected_positions != 0 && selection.split_positions == 0 ? 1u : 0u;
	const uint64_t shared = (uint64_t)LmLatentShardPrefillSharedBytesC(latent + rope)
		+ (unsplit_sparse != 0u ? (uint64_t)(selection.selected_count + 32u) * 4u : 0u);
	if ( rows == 0u || heads_per_rank == 0u || query_bf16 == 0 || partials == 0 || row_position == 0 ||
		total_heads == 0u || (selection.padded_heads != 0u ? rows_per_block != 1u || selection.padded_heads != total_heads || total_heads >= block_heads :
			(total_heads % block_heads) != 0u) ||
		selection.record_heads == 0u || selection.record_copies == 0u || total_heads % selection.record_heads != 0u ||
		(selection.fork_positions == 0) != (selection.slot_offsets == 0) || (selection.fork_positions != 0 && rows_per_block != 1u) ||
		(selection.selected_positions != 0 && (rows_per_block != 1u || (split_count != 1u && selection.coop_partials == 0) || (selection.split_positions == 0) != (selection.split_offsets == 0))) ||
		(selection.coop_partials != 0 && (selection.coop_done == 0 || selection.coop_chunk_tiles == 0u || rows_per_block != 1u || split_count > LM_LATENT_SHARD_COOP_MAX_SPLITS)) ||
		shared > LM_PREFILL_ATTN_SHARED_LIMIT ||
		SparkKvShardValid(any_cache.shard, page_slots) == 0u ||
		query_rank_stride < (uint64_t)rows * heads_per_rank * (latent + rope) ||
		partial_rank_stride < (uint64_t)rows * selection.record_heads * LM_LATENT_SHARD_RECORD_FLOATS(latent) ||
		(partial_rank_stride % 2u) != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const uint32_t blocks = (rows + rows_per_block - 1u) / rows_per_block;
	const uint32_t groups = selection.padded_heads != 0u ? 1u : total_heads / block_heads;
	return rope == 64u
		? AttnSharedSkl2_sh_attn_latent_prefill_512_64(groups, blocks, split_count, (size_t)shared, 1u, stream,
			&any_cache, query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale,
			partials, partial_rank_stride, rows, split_count, split_stride, &selection, rows_per_block, page_slots, page_bytes, slot_bytes)
		: AttnSharedSkl2_sh_attn_latent_prefill_512_0(groups, blocks, split_count, (size_t)shared, 1u, stream,
			&any_cache, query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale,
			partials, partial_rank_stride, rows, split_count, split_stride, &selection, rows_per_block, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmLatentShardSplitLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale,
	float *split_partials, uint64_t split_capacity_floats, float *partials, uint64_t partial_rank_stride,
	uint32_t rows, uint32_t splits, SparkGpuStream stream, const uint32_t *fork_positions, const uint32_t *slot_offsets)
{
	const uint32_t total_heads = heads_per_rank * any_cache.shard.degree;
	const uint64_t row_floats = (uint64_t)splits * total_heads * LM_LATENT_SHARD_RECORD_FLOATS(latent);
	uint32_t first, count, chunk;
	SparkGpuError error;
	if ( rows == 0u || splits == 0u || total_heads == 0u || total_heads % LM_LATENT_SHARD_QUERIES != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( splits == 1u )
		return LmLatentShardPrefillRowsLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, 1u, any_cache, query_bf16, query_rank_stride,
			heads_per_rank, total_heads, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, 1u, 0u, stream,
			LmLatentShardDenseC(heads_per_rank, fork_positions, slot_offsets));
	if ( split_partials == 0 || split_capacity_floats < row_floats )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	chunk = split_capacity_floats / row_floats < rows ? (uint32_t)(split_capacity_floats / row_floats) : rows;
	for ( first = 0u; first < rows; first += count )
	{
		count = rows - first < chunk ? rows - first : chunk;
		const uint64_t split_rank_stride = (uint64_t)count * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(latent);
		const uint64_t split_stride = (uint64_t)any_cache.shard.degree * split_rank_stride;
		const uint64_t records = (uint64_t)first * heads_per_rank;
		error = LmLatentShardPrefillRowsLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, 1u, any_cache, query_bf16 + records * (latent + rope),
			query_rank_stride, heads_per_rank, total_heads, sequence_of_row + first, context_length, row_position + first, qk_scale,
			split_partials, split_rank_stride, count, splits, split_stride, stream,
			LmLatentShardDenseC(heads_per_rank, fork_positions != 0 ? fork_positions + first : 0, slot_offsets != 0 ? slot_offsets + first : 0));
		if ( error != SPARK_GPU_SUCCESS )
			return error;
		error = AttnSharedSkl2_sh_attn_latent_split_merge_256(count, total_heads, 1u, 0u, 1u, stream,
			split_partials, split_rank_stride, split_stride, splits, partials + records * LM_LATENT_SHARD_RECORD_FLOATS(latent),
			partial_rank_stride, heads_per_rank, latent);
		if ( error != SPARK_GPU_SUCCESS )
			return error;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError LmLatentShardDecodeLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale,
	float *split_partials, uint64_t split_capacity_floats, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t total_heads = heads_per_rank * any_cache.shard.degree, splits = rows != 0u ? LmLatentShardDecodeSplits(rows) : 1u;
	if ( rows == 0u || rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS || total_heads % LM_LATENT_SHARD_QUERIES != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( splits > 1u && (split_partials == 0 || split_capacity_floats < LmLatentShardDecodeSplitFloats(rows, total_heads, latent)) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return LmLatentShardSplitLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, any_cache, query_bf16, query_rank_stride, heads_per_rank,
		sequence_of_row, context_length, row_position, qk_scale, split_partials, split_capacity_floats, partials, partial_rank_stride, rows, splits, stream, 0, 0);
}

static inline SparkGpuError LmLatentGatherPrefillLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale,
	float *partials, uint32_t rows, SparkGpuStream stream)
{
	const uint64_t query_stride = (uint64_t)rows * heads_per_rank * (latent + rope);
	const uint64_t partial_stride = (uint64_t)rows * heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(latent);
	const uint32_t rpb = (heads_per_rank % 32u == 0u) ? 1u : (heads_per_rank % 16u == 0u) ? 2u : (heads_per_rank % 8u == 0u) ? 4u : (heads_per_rank % 4u == 0u) ? 8u : (heads_per_rank % 2u == 0u) ? 16u : 32u;
	return LmLatentShardPrefillRowsLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, rpb, any_cache, query_bf16, query_stride,
		heads_per_rank, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, partials, partial_stride, rows, 1u, 0u, stream, LmLatentShardDenseC(heads_per_rank, 0, 0));
}

static inline SparkGpuError LmLatentShardAttendHeadsLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale,
	float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies, uint32_t rows, SparkGpuStream stream,
	const uint32_t *split_positions, const uint32_t *split_offsets, uint32_t heads_per_block_limit,
	const uint32_t *fork_positions, const uint32_t *slot_offsets)
{
	const uint64_t list = selected_positions != 0 && split_positions == 0 ? LmLatentShardListBytes(selected_count) : 0u;
	const uint32_t padded = total_heads < LM_LATENT_SHARD_QUERIES ? total_heads : 0u;
	(void)heads_per_block_limit;
	if ( total_heads % LM_LATENT_SHARD_QUERIES != 0u && padded == 0u )
		LM_GPU_REFUSE("shard prefill attention: %u heads over all ranks; expected < %u or multiple of %u\n", total_heads,
			LM_LATENT_SHARD_QUERIES, LM_LATENT_SHARD_QUERIES);
	if ( row_position == 0 || (partial_rank_stride % 2u) != 0u )
		LM_GPU_REFUSE("shard prefill attention: needs each row's position and an even partial stride (got %llu)\n",
			(unsigned long long)partial_rank_stride);
	if ( LmLatentShardPrefillSharedBytesC(latent + rope) + list > LM_PREFILL_ATTN_SHARED_LIMIT )
		LM_GPU_REFUSE("shard prefill attention: %u selected positions exceed shared memory limit %u\n",
			selected_count, LM_PREFILL_ATTN_SHARED_LIMIT);
	const LmLatentShardSelection selection = { selected_positions, split_positions, split_offsets, fork_positions, slot_offsets, selected_count, dense_limit, record_heads, record_copies, 1u, padded, 0, 0, 0u };
	return LmLatentShardPrefillRowsLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, 1u, any_cache, query_bf16, query_rank_stride,
		heads_per_rank, total_heads, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, 1u, 0u, stream, selection);
}

static inline SparkGpuError LmLatentShardAttendCoopLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t latent, uint32_t rope,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale,
	float *coop_partials, uint64_t coop_capacity_floats, uint32_t *coop_done, uint32_t coop_done_entries,
	float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream,
	const uint32_t *fork_positions, const uint32_t *slot_offsets, uint32_t coop_chunk_tiles)
{
	const uint32_t total_heads = heads_per_rank * any_cache.shard.degree;
	const uint32_t groups = total_heads < LM_LATENT_SHARD_QUERIES ? 1u : total_heads / LM_LATENT_SHARD_QUERIES;
	const uint64_t row_floats = (uint64_t)groups * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(latent);
	if ( rows == 0u || total_heads == 0u || (total_heads >= LM_LATENT_SHARD_QUERIES && total_heads % LM_LATENT_SHARD_QUERIES != 0u) )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( coop_partials == 0 || coop_done == 0 || coop_chunk_tiles == 0u || coop_capacity_floats < row_floats || coop_done_entries < groups )
		return LmLatentShardAttendHeadsLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, any_cache, query_bf16, query_rank_stride,
			heads_per_rank, total_heads, sequence_of_row, context_length, row_position, selected_positions, selected_count, dense_limit, qk_scale,
			partials, partial_rank_stride, heads_per_rank, 1u, rows, stream, 0, 0, 4u, fork_positions, slot_offsets);
	const uint32_t by_partials = (uint32_t)(coop_capacity_floats / row_floats < rows ? coop_capacity_floats / row_floats : rows);
	const uint32_t by_done = coop_done_entries / groups < rows ? coop_done_entries / groups : rows;
	const uint32_t chunk = by_partials < by_done ? by_partials : by_done;
	const uint32_t padded = total_heads < LM_LATENT_SHARD_QUERIES ? total_heads : 0u;
	for ( uint32_t first = 0u; first < rows; first += chunk )
	{
		const uint32_t count = rows - first < chunk ? rows - first : chunk;
		const uint64_t records = (uint64_t)first * heads_per_rank;
		const LmLatentShardSelection selection = {
			selected_positions != 0 ? selected_positions + (uint64_t)first * selected_count : 0, 0, 0,
			fork_positions != 0 ? fork_positions + first : 0, slot_offsets != 0 ? slot_offsets + first : 0,
			selected_count, dense_limit, heads_per_rank, 1u, 1u, padded, coop_partials, coop_done, coop_chunk_tiles
		};
		const SparkGpuError error = LmLatentShardPrefillRowsLaunchC(page_slots, page_bytes, slot_bytes, latent, rope, 1u, any_cache,
			query_bf16 + records * (latent + rope), query_rank_stride, heads_per_rank, total_heads,
			sequence_of_row + first, context_length, row_position + first, qk_scale,
			partials + records * LM_LATENT_SHARD_RECORD_FLOATS(latent), partial_rank_stride, count,
			LM_LATENT_SHARD_COOP_MAX_SPLITS, 0u, stream, selection);
		if ( error != SPARK_GPU_SUCCESS )
			return error;
	}
	return SPARK_GPU_SUCCESS;
}
#endif

#ifdef __cplusplus
static inline LmLatentShardSelection LmLatentShardDense(uint32_t heads_per_rank, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardDenseC(heads_per_rank, fork_positions, slot_offsets);
}

template<uint32_t DIM>
static constexpr uint32_t LmLatentShardPrefillSharedBytes(void) { return LmLatentShardPrefillSharedBytesC(DIM); }

template<class Geometry, uint32_t LATENT, uint32_t ROPE>
static constexpr bool LmLatentShardTensorFits(void)
{
	return (LATENT + ROPE) % 64u == 0u && LATENT % (LM_PREFILL_ATTN_WARPS * 16u) == 0u && Geometry::kSlotBytes >= (LATENT + ROPE) * 2u &&
		LmLatentShardPrefillSharedBytes<LATENT + ROPE>() <= LM_PREFILL_ATTN_SHARED_LIMIT;
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE, uint32_t ROWS>
static inline SparkGpuError LmLatentShardPrefillRowsLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, uint32_t split_count, uint64_t split_stride, SparkGpuStream stream, LmLatentShardSelection selection)
{
	static_assert(LATENT == 512u && (ROPE == 64u || ROPE == 0u), "shared latent shard prefill serves 512+(0|64)");
	return LmLatentShardPrefillRowsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, ROWS, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, total_heads, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, split_count, split_stride, stream, selection);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardSplitLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *split_partials, uint64_t split_capacity_floats, float *partials, uint64_t partial_rank_stride, uint32_t rows, uint32_t splits, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardSplitLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, split_partials, split_capacity_floats, partials, partial_rank_stride, rows, splits, stream, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardDecodeLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *split_partials, uint64_t split_capacity_floats, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream)
{
	return LmLatentShardDecodeLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, split_partials, split_capacity_floats, partials, partial_rank_stride, rows, stream);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardPrefillLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream)
{
	if ( (heads_per_rank * cache.shard.degree) % LM_LATENT_SHARD_QUERIES != 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return LmLatentShardPrefillRowsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, 1u, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, heads_per_rank * cache.shard.degree, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, 1u, 0u, stream, LmLatentShardDenseC(heads_per_rank, 0, 0));
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentGatherPrefillLaunch(Pages cache, const uint16_t *query_bf16, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *partials, uint32_t rows, SparkGpuStream stream)
{
	return LmLatentGatherPrefillLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, heads_per_rank, sequence_of_row, context_length, row_position, qk_scale, partials, rows, stream);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardAttendHeadsLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, uint32_t total_heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies, uint32_t rows, SparkGpuStream stream, const uint32_t *split_positions = 0, const uint32_t *split_offsets = 0, uint32_t heads_per_block_limit = 4u, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	static_assert(LmLatentShardTensorFits<Geometry, LATENT, ROPE>(), "shard prefill attention runs on the tensor-core kernel");
	return LmLatentShardAttendHeadsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, total_heads, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, rows, stream, split_positions, split_offsets, heads_per_block_limit, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardAttendCoopLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *coop_partials, uint64_t coop_capacity_floats, uint32_t *coop_done, uint32_t coop_done_entries, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0, uint32_t coop_chunk_tiles = LM_LATENT_SHARD_COOP_CHUNK_TILES)
{
	return LmLatentShardAttendCoopLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position, selected_positions, selected_count, dense_limit, qk_scale,
		coop_partials, coop_capacity_floats, coop_done, coop_done_entries, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets, coop_chunk_tiles);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardAttendLaunch(Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	return LmLatentShardAttendHeadsLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, LATENT, ROPE, LmKvToAnyView(cache),
		query_bf16, query_rank_stride, heads_per_rank, heads_per_rank * cache.shard.degree, sequence_of_row, context_length, row_position, selected_positions, selected_count,
		dense_limit, qk_scale, partials, partial_rank_stride, heads_per_rank, 1u, rows, stream, 0, 0, 4u, fork_positions, slot_offsets);
}
#endif
#endif
