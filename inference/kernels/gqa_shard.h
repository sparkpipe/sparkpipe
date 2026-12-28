#pragma once

#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/kv_shard.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <math.h>
#include <stdint.h>

#define LM_GQA_SHARD_MAX_GROUP 32u
#define LM_GQA_SHARD_TILED_WARPS 8u
#define LM_GQA_SHARD_TILED_THREADS (LM_GQA_SHARD_TILED_WARPS * 32u)
#define LM_GQA_SHARD_TILED_QUERIES (LM_GQA_SHARD_TILED_WARPS * 16u)
#define LM_GQA_SHARD_TILED_VALUE_PART 128u
#define LM_GQA_SHARD_MERGE_SLOTS 64u

static inline uint32_t LmGqaShardWidth(uint32_t heads, uint32_t value_dim, uint32_t degree)
{
	return heads * value_dim / degree;
}

static inline uint32_t LmGqaShardHeadSlots(uint32_t heads, uint32_t value_dim, uint32_t degree)
{
	return (LmGqaShardWidth(heads, value_dim, degree) + value_dim - 1u) / value_dim + 1u;
}

static inline uint32_t LmGqaShardRecordFloats(uint32_t heads, uint32_t value_dim, uint32_t degree)
{
	return LmGqaShardWidth(heads, value_dim, degree) + 2u * LmGqaShardHeadSlots(heads, value_dim, degree);
}

static inline uint32_t LmGqaShardGeometryValid(uint32_t heads, uint32_t kv_heads, uint32_t value_dim, uint32_t degree)
{
	if ( degree == 0u || degree > SPARK_KV_SHARD_MAX_DEGREE || kv_heads == 0u || heads < kv_heads )
		return 0u;
	return (heads % kv_heads) == 0u && heads / kv_heads <= LM_GQA_SHARD_MAX_GROUP &&
		((uint64_t)heads * value_dim) % degree == 0u ? 1u : 0u;
}

static inline uint32_t LmGqaTiledTile(uint32_t head_dim)
{
	return head_dim <= 192u ? 64u : 32u;
}

#define LmGqaShardTiledTileC LmGqaTiledTile

static inline uint32_t LmGqaValuePart(uint32_t value_dim)
{
	return value_dim < LM_GQA_SHARD_TILED_VALUE_PART ? value_dim : LM_GQA_SHARD_TILED_VALUE_PART;
}

#define LmGqaShardTiledValuePartC LmGqaValuePart

static inline uint32_t LmGqaTiledShared(
	uint32_t head_dim, uint32_t value_dim, uint32_t group_warps, uint32_t block_warps, uint32_t single_row)
{
	const uint32_t tile = LmGqaTiledTile(head_dim);
	const uint32_t warps = single_row != 0u ? group_warps : block_warps;
	const uint32_t red = group_warps > 1u ? warps * (tile / 8u) * 512u : 0u;
	return tile * (head_dim + LmGqaValuePart(value_dim) * group_warps) * 2u + red + tile * 8u;
}

#define LmGqaShardTiledSharedForC LmGqaTiledShared

static inline uint32_t LmGqaValueGroups(uint32_t head_dim, uint32_t value_dim)
{
	const uint32_t part = LmGqaValuePart(value_dim);
	const uint32_t sh = LmGqaTiledShared(head_dim, value_dim, 2u, LM_GQA_SHARD_TILED_WARPS, 0u);
	return (value_dim / part) % 2u == 0u && ((head_dim / 16u) % 2u) == 0u &&
		sh <= LM_PREFILL_ATTN_SHARED_LIMIT ? 2u : 1u;
}

#define LmGqaShardTiledValueGroupsC LmGqaValueGroups

static inline bool LmGqaTiledFits(uint32_t head_dim, uint32_t value_dim)
{
	if ( (head_dim == 128u || head_dim == 192u) && value_dim == 128u )
		return true;
	return (head_dim == 256u && value_dim == 256u) || (head_dim == 512u && value_dim == 512u);
}

#define LmGqaShardTiledFitsC LmGqaTiledFits

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"

typedef struct LmGqaPartialReq
{
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t slot_bytes;
	uint32_t kv_heads;
	uint32_t head_dim;
	uint32_t value_dim;
	LmKvAnyView any_cache;
	const uint16_t *query_bf16;
	uint32_t heads;
	const uint32_t *sequence_of_row;
	const uint32_t *context_length;
	const uint32_t *row_position;
	float qk_scale;
	float *send;
	uint64_t destination_stride;
	uint32_t rows;
	SparkGpuStream stream;
	const uint32_t *block_mask;
	uint32_t mask_words;
	uint32_t block_tokens;
	uint32_t window;
	const uint32_t *fork_positions;
	const uint32_t *slot_offsets;
} LmGqaPartialReq;

static inline uint32_t LmGqaPartialValid(const LmGqaPartialReq *q)
{
	const uint32_t degree = q->any_cache.shard.degree;
	if ( q->rows == 0u || q->query_bf16 == 0 || q->send == 0 )
		return 0u;
	if ( q->sequence_of_row == 0 || q->context_length == 0 || (q->fork_positions == 0) != (q->slot_offsets == 0) )
		return 0u;
	if ( !LmGqaTiledFits(q->head_dim, q->value_dim) ||
		LmGqaShardGeometryValid(q->heads, q->kv_heads, q->value_dim, degree) == 0u ||
		SparkKvShardValid(q->any_cache.shard, q->page_slots) == 0u )
		return 0u;
	if ( q->destination_stride < (uint64_t)q->rows * LmGqaShardRecordFloats(q->heads, q->value_dim, degree) )
		return 0u;
	return q->block_mask != 0 && (q->mask_words == 0u || q->block_tokens == 0u) ? 0u : 1u;
}

#define LM_GQA_TILED_CALL(fn_, q_, gx_, sh_) \
	fn_((gx_), (q_)->kv_heads, 1u, (sh_), 1u, (q_)->stream, &(q_)->any_cache, (q_)->query_bf16, \
		(q_)->heads, (q_)->kv_heads, (q_)->sequence_of_row, (q_)->context_length, (q_)->row_position, \
		(q_)->qk_scale, (q_)->send, (q_)->destination_stride, (q_)->rows, (q_)->block_mask, \
		(q_)->mask_words, (q_)->block_tokens, (q_)->window, (q_)->fork_positions, (q_)->slot_offsets, \
		(q_)->page_slots, (q_)->page_bytes, (q_)->slot_bytes)

static inline SparkGpuError LmGqaTiledDispatch(
	const LmGqaPartialReq *q, uint32_t gx, uint32_t sh, uint32_t single)
{
	if ( q->head_dim == 128u )
		return single != 0u
			? LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_128_128_d, q, gx, sh)
			: LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_128_128_p, q, gx, sh);
	if ( q->head_dim == 192u )
		return single != 0u
			? LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_192_128_d, q, gx, sh)
			: LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_192_128_p, q, gx, sh);
	if ( q->head_dim == 256u )
		return single != 0u
			? LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_256_256_d, q, gx, sh)
			: LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_256_256_p, q, gx, sh);
	return single != 0u
		? LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_512_512_d, q, gx, sh)
		: LM_GQA_TILED_CALL(AttnSharedSkl2_sh_gqa_shard_tiled_512_512_p, q, gx, sh);
}

static inline SparkGpuError LmGqaPartialRun(const LmGqaPartialReq *q)
{
	if ( LmGqaPartialValid(q) == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t part = LmGqaValuePart(q->value_dim);
	const uint32_t v_groups = LmGqaValueGroups(q->head_dim, q->value_dim);
	const uint32_t z_parts = q->value_dim / (part * v_groups);
	const uint32_t group = q->heads / q->kv_heads;
	const uint32_t single = q->rows <= 64u ? 1u : 0u;
	const uint32_t prefill_q = (LM_GQA_SHARD_TILED_WARPS / v_groups) * 16u;
	const uint32_t bw = single != 0u ? 4u : LM_GQA_SHARD_TILED_WARPS;
	const uint32_t shared = LmGqaTiledShared(q->head_dim, q->value_dim, v_groups, bw, single);
	const uint32_t gx = single != 0u
		? q->rows * ((group + 15u) >> 4u) * z_parts
		: ((q->rows * group + prefill_q - 1u) / prefill_q) * z_parts;
	return LmGqaTiledDispatch(q, gx, shared, single);
}

#undef LM_GQA_TILED_CALL

#define LmGqaShardPartialLaunchC( \
		ps_, pb_, sb_, kvh_, hd_, vd_, ac_, qb_, hds_, sq_, cl_, rp_, sc_, snd_, ds_, rw_, sm_, bm_, mw_, \
		bt_, wn_, fp_, so_) \
	LmGqaPartialRun(&(const LmGqaPartialReq){ \
		(ps_), (pb_), (sb_), (kvh_), (hd_), (vd_), (ac_), (qb_), (hds_), (sq_), (cl_), (rp_), \
		(sc_), (snd_), (ds_), (rw_), (sm_), (bm_), (mw_), (bt_), (wn_), (fp_), (so_) })

typedef struct LmGqaMergeReq
{
	uint32_t value_dim;
	const float *received;
	uint64_t source_stride;
	uint32_t sources;
	uint32_t heads;
	uint32_t rank;
	uint16_t *output_bf16;
	uint32_t rows;
	SparkGpuStream stream;
	const float *sinks;
} LmGqaMergeReq;

static inline uint32_t LmGqaMergeValid(const LmGqaMergeReq *q)
{
	if ( q->rows == 0u || q->received == 0 || q->output_bf16 == 0 )
		return 0u;
	if ( q->sources == 0u || q->sources > SPARK_KV_SHARD_MAX_DEGREE || q->rank >= q->sources )
		return 0u;
	if ( ((uint64_t)q->heads * q->value_dim) % q->sources != 0u )
		return 0u;
	return q->source_stride >= (uint64_t)q->rows * LmGqaShardRecordFloats(q->heads, q->value_dim, q->sources)
		? 1u : 0u;
}

static inline SparkGpuError LmGqaMergeRun(const LmGqaMergeReq *q)
{
	if ( LmGqaMergeValid(q) == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_gqa_shard_merge_256(
		q->rows, 1u, 1u, 0u, 1u, q->stream,
		q->received, q->source_stride, q->sources, q->heads, q->rank,
		q->output_bf16, q->rows, q->sinks, q->value_dim);
}

#define LmGqaShardMergeLaunchC(vd_, rcv_, ss_, src_, hds_, rnk_, out_, rw_, sm_, snk_) \
	LmGqaMergeRun(&(const LmGqaMergeReq){ \
		(vd_), (rcv_), (ss_), (src_), (hds_), (rnk_), (out_), (rw_), (sm_), (snk_) })
#endif
