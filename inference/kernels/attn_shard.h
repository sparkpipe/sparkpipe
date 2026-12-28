#pragma once

#include "inference/kernels/kv_shard.h"
#include "sparkpipe/spark_gpu.h"
#include <math.h>
#include <stdint.h>

#define LM_LATENT_SHARD_WARPS 8u
#define LM_LATENT_SHARD_THREADS (LM_LATENT_SHARD_WARPS * 32u)
#define LM_LATENT_SHARD_UNROLL 2u
#define LM_LATENT_SHARD_LIST_CAPACITY 4096u
#define LM_LATENT_SHARD_RECORD_FLOATS(latent) ((latent) + 2u)

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmLatShardSplitReq
{
	SparkKvShard shard;
	const uint32_t *selected_positions;
	const uint32_t *row_position;
	uint32_t *split_positions;
	uint32_t *split_offsets;
	uint32_t selected_count;
	uint32_t rows;
} LmLatShardSplitReq;

typedef struct LmLatShardPartReq
{
	LmKvAnyView any_cache;
	const uint16_t *query_bf16;
	const uint32_t *sequence_of_row;
	const uint32_t *context_length;
	const uint32_t *row_position;
	const uint32_t *selected_positions;
	const uint32_t *split_positions;
	const uint32_t *split_offsets;
	const uint32_t *fork_positions;
	const uint32_t *slot_offsets;
	float *partials;
	float qk_scale;
	uint64_t query_rank_stride;
	uint64_t partial_rank_stride;
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t slot_bytes;
	uint32_t latent;
	uint32_t rope;
	uint32_t heads_per_rank;
	uint32_t total_heads;
	uint32_t selected_count;
	uint32_t dense_limit;
	uint32_t record_heads;
	uint32_t record_copies;
	uint32_t rows;
	uint32_t heads_per_block_limit;
} LmLatShardPartReq;

typedef struct LmLatShardMergeReq
{
	const float *partials;
	const float *sinks;
	float *running;
	uint16_t *output_bf16;
	uint64_t source_stride;
	uint32_t latent;
	uint32_t sources;
	uint32_t heads_per_rank;
	uint32_t rows;
	uint32_t first;
	uint32_t is_fold;
} LmLatShardMergeReq;

static inline SparkGpuError LmLatShardSplitRun(const LmLatShardSplitReq *r, SparkGpuStream stream)
{
	if ( r->rows == 0u || r->selected_positions == 0 || r->split_positions == 0 || r->split_offsets == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( r->shard.degree == 0u || r->shard.degree > SPARK_KV_SHARD_MAX_DEGREE || r->shard.grain == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( r->selected_count > LM_LATENT_SHARD_LIST_CAPACITY )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_attn_latent_shard_split_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->shard.degree, r->shard.rank, r->shard.grain,
		r->selected_positions, r->selected_count, r->row_position,
		r->split_positions, r->split_offsets);
}

static inline uint32_t LmLatShardPartBad(const LmLatShardPartReq *r)
{
	if ( r->rows == 0u || r->heads_per_rank == 0u || r->query_bf16 == 0 || r->partials == 0 )
		return 1u;
	if ( r->record_heads == 0u || r->record_copies == 0u || (r->total_heads % r->record_heads) != 0u )
		return 1u;
	if ( (r->fork_positions == 0) != (r->slot_offsets == 0) )
		return 1u;
	if ( SparkKvShardValid(r->any_cache.shard, r->page_slots) == 0u )
		return 1u;
	if ( r->selected_positions != 0 && r->selected_count > LM_LATENT_SHARD_LIST_CAPACITY )
		return 1u;
	const uint64_t q_need = (uint64_t)r->rows * r->heads_per_rank * (r->latent + r->rope);
	const uint64_t p_need = (uint64_t)r->rows * r->record_heads * LM_LATENT_SHARD_RECORD_FLOATS(r->latent);
	return (r->query_rank_stride < q_need || r->partial_rank_stride < p_need) ? 1u : 0u;
}

#define LM_LAT_PART_CALL(fn_, r_, gx_, sh_, sm_) \
	fn_((gx_), (r_)->rows, 1u, (sh_), 1u, (sm_), &(r_)->any_cache, (r_)->query_bf16, \
		(r_)->query_rank_stride, (r_)->heads_per_rank, (r_)->sequence_of_row, (r_)->context_length, \
		(r_)->row_position, (r_)->selected_positions, (r_)->selected_count, (r_)->dense_limit, \
		(r_)->qk_scale, (r_)->partials, (r_)->partial_rank_stride, (r_)->record_heads, \
		(r_)->record_copies, (r_)->split_positions, (r_)->split_offsets, (r_)->fork_positions, \
		(r_)->slot_offsets, (r_)->page_slots, (r_)->page_bytes, (r_)->slot_bytes)

static inline SparkGpuError LmLatShardDispatch(
	const LmLatShardPartReq *r, uint32_t gx, uint32_t shared, uint32_t pair, SparkGpuStream stream)
{
	if ( r->rope == 64u )
		return pair != 0u
			? LM_LAT_PART_CALL(AttnSharedSkl2_sh_attn_latent_partial_512_64_h2, r, gx, shared, stream)
			: LM_LAT_PART_CALL(AttnSharedSkl2_sh_attn_latent_partial_512_64_h1, r, gx, shared, stream);
	return pair != 0u
		? LM_LAT_PART_CALL(AttnSharedSkl2_sh_attn_latent_partial_512_0_h2, r, gx, shared, stream)
		: LM_LAT_PART_CALL(AttnSharedSkl2_sh_attn_latent_partial_512_0_h1, r, gx, shared, stream);
}

#undef LM_LAT_PART_CALL

static inline SparkGpuError LmLatShardPartRun(const LmLatShardPartReq *r, SparkGpuStream stream)
{
	if ( LmLatShardPartBad(r) != 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint32_t per_block = (r->heads_per_block_limit >= 2u && (r->total_heads % 2u) == 0u) ? 2u : 1u;
	if ( per_block == 2u && (uint64_t)r->rows * (r->total_heads / 2u) < 48u )
		per_block = 1u;
	const uint32_t need_sh = (r->selected_positions != 0 && r->split_positions == 0) ? 1u : 0u;
	const uint32_t shared = need_sh != 0u ? (r->selected_count + 32u) * 4u : 0u;
	const uint32_t gx = r->total_heads / per_block;
	const uint32_t pair = per_block == 2u ? 1u : 0u;
	return LmLatShardDispatch(r, gx, shared, pair, stream);
}

static inline uint32_t LmLatShardMergeBad(const LmLatShardMergeReq *r)
{
	if ( r->rows == 0u || r->heads_per_rank == 0u || r->partials == 0 )
		return 1u;
	if ( r->sources == 0u || r->sources > SPARK_KV_SHARD_MAX_DEGREE )
		return 1u;
	const uint64_t need = (uint64_t)r->rows * r->heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(r->latent);
	return r->source_stride < need ? 1u : 0u;
}

static inline SparkGpuError LmLatShardReduceRun(const LmLatShardMergeReq *r, SparkGpuStream stream)
{
	if ( LmLatShardMergeBad(r) != 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if ( r->is_fold != 0u )
	{
		if ( r->running == 0 )
			return SPARK_GPU_ERROR_INVALID_VALUE;
		return AttnSharedSkl2_sh_attn_latent_fold_256(
			r->rows, r->heads_per_rank, 1u, 0u, 1u, stream,
			r->partials, r->source_stride, r->sources, r->heads_per_rank,
			r->running, r->latent, r->first);
	}
	if ( r->output_bf16 == 0 )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_attn_latent_merge_256(
		r->rows, r->heads_per_rank, 1u, 0u, 1u, stream,
		r->partials, r->source_stride, r->sources, r->heads_per_rank,
		r->output_bf16, r->latent, r->sinks);
}

#define LmLatentShardSplitLaunch(sh, spos, scnt, rpos, sp, so, rws, sm) \
	LmLatShardSplitRun(&(const LmLatShardSplitReq){ \
		(sh), (spos), (rpos), (sp), (so), (scnt), (rws) }, (sm))

#define LmLatentShardPartialHeadsLaunchC(ps, pb, sb, lat, rp, ac, q, qrs, hpr, th, seq, ctx, rpos, spos, scnt, \
		dl, sc, prt, prs, rh, rc, rws, sm, spp, spo, hlim, fp, so) \
	LmLatShardPartRun(&(const LmLatShardPartReq){ \
		(ac), (q), (seq), (ctx), (rpos), (spos), (spp), (spo), (fp), (so), (prt), (sc), \
		(qrs), (prs), (ps), (pb), (sb), (lat), (rp), (hpr), (th), (scnt), (dl), (rh), (rc), (rws), (hlim) }, (sm))

#define LmLatentShardFoldLaunchC(lat, prt, sstr, srcs, hpr, run, rws, fst, sm) \
	LmLatShardReduceRun(&(const LmLatShardMergeReq){ \
		(prt), 0, (run), 0, (sstr), (lat), (srcs), (hpr), (rws), (fst), 1u }, (sm))

#define LmLatentShardMergeLaunchC(lat, prt, sstr, srcs, hpr, out, rws, sm, snk) \
	LmLatShardReduceRun(&(const LmLatShardMergeReq){ \
		(prt), (snk), 0, (out), (sstr), (lat), (srcs), (hpr), (rws), 0u, 0u }, (sm))

#endif
