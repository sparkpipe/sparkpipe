#pragma once

#include "inference/kernels/attn_shard.cuh"

#define LM_LATENT_SHARD_PREFILL_MIN_ROWS 17u

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentShardPrefillLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	float qk_scale,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t rows,
	cudaStream_t stream,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	return LmLatentShardPartialLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank,
		sequence_of_row, context_length, row_position, 0, 0u, 0u, qk_scale, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets);
}

static inline uint32_t LmLatentShardDecodeSplits(uint32_t rows)
{
	return rows >= 16u ? 1u : 16u / rows;
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentShardSplitLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	float qk_scale,
	float *split_partials,
	uint64_t split_capacity_floats,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t rows,
	uint32_t splits,
	cudaStream_t stream,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	(void)split_partials;
	(void)split_capacity_floats;
	if (rows == 0u || splits == 0u || heads_per_rank == 0u)
		return cudaErrorInvalidValue;
	return LmLatentShardPartialLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank,
		sequence_of_row, context_length, row_position, 0, 0u, 0u, qk_scale, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentShardDecodeLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	float qk_scale,
	float *split_partials,
	uint64_t split_capacity_floats,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t rows,
	cudaStream_t stream,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	(void)split_partials;
	(void)split_capacity_floats;
	return LmLatentShardPartialLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank,
		sequence_of_row, context_length, row_position, 0, 0u, 0u, qk_scale, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentGatherPrefillLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	float qk_scale,
	float *partials,
	uint32_t rows,
	cudaStream_t stream)
{
	if (LmKvKeyWindowBegin(cache) != 0u || LmKvKeyWindowEnd(cache) != LM_KV_SHARD_KEYS_ALL)
		return cudaErrorNotSupported;
	return LmLatentShardPartialOwnHeadsLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, heads_per_rank,
		sequence_of_row, context_length, row_position, 0, 0u, 0u, qk_scale, partials, rows, stream);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentShardAttendHeadsLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	uint32_t total_heads,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t dense_limit,
	float qk_scale,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t record_heads,
	uint32_t record_copies,
	uint32_t rows,
	cudaStream_t stream,
	const uint32_t *split_positions = 0,
	const uint32_t *split_offsets = 0,
	uint32_t heads_per_block_limit = 4u,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	return LmLatentShardPartialHeadsLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank, total_heads, sequence_of_row,
		context_length, row_position, selected_positions, selected_count, dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies, rows,
		stream, split_positions, split_offsets, heads_per_block_limit, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentShardAttendCoopLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t dense_limit,
	float qk_scale,
	float *coop_partials,
	uint64_t coop_capacity_floats,
	uint32_t *coop_done,
	uint32_t coop_done_entries,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t rows,
	cudaStream_t stream,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0,
	uint32_t coop_chunk_tiles = 0u)
{
	(void)coop_partials;
	(void)coop_capacity_floats;
	(void)coop_done;
	(void)coop_done_entries;
	(void)coop_chunk_tiles;
	return LmLatentShardPartialLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length,
		row_position, selected_positions, selected_count, dense_limit, qk_scale, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets);
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE>
static inline cudaError_t LmLatentShardAttendLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint64_t query_rank_stride,
	uint32_t heads_per_rank,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t dense_limit,
	float qk_scale,
	float *partials,
	uint64_t partial_rank_stride,
	uint32_t rows,
	cudaStream_t stream,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	return LmLatentShardPartialLaunch<Geometry, Pages, LATENT, ROPE>(cache, query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length,
		row_position, selected_positions, selected_count, dense_limit, qk_scale, partials, partial_rank_stride, rows, stream, fork_positions, slot_offsets);
}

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

static inline cudaError_t LmLatentShardPrefillRowsLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, uint32_t rpb, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, uint32_t th, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	float qks, float *part, uint64_t prs, uint32_t rows, uint32_t split_count, uint64_t split_stride, cudaStream_t stream, LmLatentShardSelection sel)
{
	(void)rpb; (void)split_count; (void)split_stride;
	return LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, th, seq, ctx, rp,
		sel.selected_positions, sel.selected_count, sel.dense_limit, qks, part, prs, sel.record_heads, sel.record_copies, rows, stream,
		sel.split_positions, sel.split_offsets, 4u, sel.fork_positions, sel.slot_offsets);
}

static inline cudaError_t LmLatentShardPrefillLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	float qks, float *part, uint64_t prs, uint32_t rows, cudaStream_t stream, const uint32_t *fp, const uint32_t *so)
{
	return LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, hpr * cache.shard.degree, seq, ctx, rp,
		0, 0u, 0u, qks, part, prs, hpr, 1u, rows, stream, 0, 0, 4u, fp, so);
}

static inline cudaError_t LmLatentShardSplitLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	float qks, float *sp, uint64_t scf, float *part, uint64_t prs, uint32_t rows, uint32_t splits, cudaStream_t stream, const uint32_t *fp, const uint32_t *so)
{
	(void)sp; (void)scf;
	if (rows == 0u || splits == 0u || hpr == 0u) return cudaErrorInvalidValue;
	return LmLatentShardPrefillLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, seq, ctx, rp, qks, part, prs, rows, stream, fp, so);
}

static inline cudaError_t LmLatentShardDecodeLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	float qks, float *sp, uint64_t scf, float *part, uint64_t prs, uint32_t rows, cudaStream_t stream, const uint32_t *fp, const uint32_t *so)
{
	(void)sp; (void)scf;
	return LmLatentShardPrefillLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, seq, ctx, rp, qks, part, prs, rows, stream, fp, so);
}

static inline cudaError_t LmLatentGatherPrefillLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	float qks, float *part, uint32_t rows, cudaStream_t stream)
{
	return LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, 0u, hpr, hpr, seq, ctx, rp,
		0, 0u, 0u, qks, part, 0u, hpr, 1u, rows, stream, 0, 0, 4u, 0, 0);
}

static inline cudaError_t LmLatentShardAttendHeadsLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, uint32_t th, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	const uint32_t *sel, uint32_t sc, uint32_t dl, float qks, float *part, uint64_t prs, uint32_t rh, uint32_t rc,
	uint32_t rows, cudaStream_t stream, const uint32_t *sp, const uint32_t *so, uint32_t hpbl, const uint32_t *fp, const uint32_t *slo)
{
	return LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, th, seq, ctx, rp,
		sel, sc, dl, qks, part, prs, rh, rc, rows, stream, sp, so, hpbl, fp, slo);
}

static inline cudaError_t LmLatentShardAttendCoopLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	const uint32_t *sel, uint32_t sc, uint32_t dl, float qks, float *cp, uint64_t ccf, uint32_t *cd, uint32_t cde,
	float *part, uint64_t prs, uint32_t rows, cudaStream_t stream, const uint32_t *fp, const uint32_t *slo, uint32_t cct)
{
	(void)cp; (void)ccf; (void)cd; (void)cde; (void)cct;
	return LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, hpr * cache.shard.degree, seq, ctx, rp,
		sel, sc, dl, qks, part, prs, hpr, 1u, rows, stream, 0, 0, 4u, fp, slo);
}

static inline cudaError_t LmLatentShardAttendLaunchC(
	uint32_t ps, uint32_t pb, uint32_t sb, uint32_t lat, uint32_t rope, LmKvAnyView cache,
	const uint16_t *q, uint64_t qrs, uint32_t hpr, const uint32_t *seq, const uint32_t *ctx, const uint32_t *rp,
	const uint32_t *sel, uint32_t sc, uint32_t dl, float qks, float *part, uint64_t prs, uint32_t rows,
	cudaStream_t stream, const uint32_t *fp, const uint32_t *slo)
{
	return LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rope, cache, q, qrs, hpr, hpr * cache.shard.degree, seq, ctx, rp,
		sel, sc, dl, qks, part, prs, hpr, 1u, rows, stream, 0, 0, 4u, fp, slo);
}
