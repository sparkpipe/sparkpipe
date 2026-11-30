#pragma once

#include "inference/kernels/attn_prefill.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "runtime/launch.h"
#include <math.h>
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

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
	return degree != 0u && degree <= SPARK_KV_SHARD_MAX_DEGREE && kv_heads != 0u && heads >= kv_heads &&
		(heads % kv_heads) == 0u && heads / kv_heads <= LM_GQA_SHARD_MAX_GROUP &&
		((uint64_t)heads * value_dim) % degree == 0u ? 1u : 0u;
}

static LM_CONSTEXPR uint32_t LmGqaShardTiledTileC(uint32_t head_dim)
{
	return head_dim <= 192u ? 64u : 32u;
}

static LM_CONSTEXPR uint32_t LmGqaShardTiledValuePartC(uint32_t value_dim)
{
	return value_dim < LM_GQA_SHARD_TILED_VALUE_PART ? value_dim : LM_GQA_SHARD_TILED_VALUE_PART;
}

static LM_CONSTEXPR uint32_t LmGqaShardTiledSharedForC(uint32_t head_dim, uint32_t value_dim, uint32_t group_warps, uint32_t block_warps, uint32_t single_row)
{
	return LmGqaShardTiledTileC(head_dim) * (head_dim + LmGqaShardTiledValuePartC(value_dim) * group_warps) * 2u +
		(group_warps > 1u ? (single_row != 0u ? group_warps : block_warps) * (LmGqaShardTiledTileC(head_dim) / 8u) * 512u : 0u) +
		LmGqaShardTiledTileC(head_dim) * 8u;
}

static LM_CONSTEXPR uint32_t LmGqaShardTiledValueGroupsC(uint32_t head_dim, uint32_t value_dim)
{
	return (value_dim / LmGqaShardTiledValuePartC(value_dim)) % 2u == 0u && ((head_dim / 16u) % 2u) == 0u &&
		LmGqaShardTiledSharedForC(head_dim, value_dim, 2u, LM_GQA_SHARD_TILED_WARPS, 0u) <= LM_PREFILL_ATTN_SHARED_LIMIT ? 2u : 1u;
}

static LM_CONSTEXPR bool LmGqaShardTiledFitsC(uint32_t head_dim, uint32_t value_dim)
{
	return (head_dim == 128u && value_dim == 128u) || (head_dim == 192u && value_dim == 128u) ||
		(head_dim == 256u && value_dim == 256u) || (head_dim == 512u && value_dim == 512u);
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmGqaShardPartialLaunchC(
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t kv_heads, uint32_t head_dim, uint32_t value_dim,
	LmKvAnyView any_cache, const uint16_t *query_bf16, uint32_t heads, const uint32_t *sequence_of_row,
	const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *send, uint64_t destination_stride,
	uint32_t rows, SparkGpuStream stream, const uint32_t *block_mask, uint32_t mask_words, uint32_t block_tokens,
	uint32_t window, const uint32_t *fork_positions, const uint32_t *slot_offsets)
{
	const uint32_t degree = any_cache.shard.degree;
	if ( rows == 0u || query_bf16 == 0 || send == 0 || sequence_of_row == 0 || context_length == 0 || (fork_positions == 0) != (slot_offsets == 0) ||
		!LmGqaShardTiledFitsC(head_dim, value_dim) ||
		LmGqaShardGeometryValid(heads, kv_heads, value_dim, degree) == 0u ||
		SparkKvShardValid(any_cache.shard, page_slots) == 0u ||
		destination_stride < (uint64_t)rows * LmGqaShardRecordFloats(heads, value_dim, degree) ||
		(block_mask != 0 && (mask_words == 0u || block_tokens == 0u)) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t part = LmGqaShardTiledValuePartC(value_dim);
	const uint32_t v_groups = LmGqaShardTiledValueGroupsC(head_dim, value_dim);
	const uint32_t z_parts = value_dim / (part * v_groups);
	const uint32_t group = heads / kv_heads;
	const uint32_t single = rows <= 64u ? 1u : 0u;
	const uint32_t prefill_q = (LM_GQA_SHARD_TILED_WARPS / v_groups) * 16u;
	const uint32_t shared = LmGqaShardTiledSharedForC(head_dim, value_dim, v_groups, single != 0u ? 4u : LM_GQA_SHARD_TILED_WARPS, single);
	const uint32_t gx = single != 0u ? rows * ((group + 15u) >> 4u) * z_parts : ((rows * group + prefill_q - 1u) / prefill_q) * z_parts;
	if ( head_dim == 128u && value_dim == 128u )
		return single != 0u
			? AttnSharedSkl2_sh_gqa_shard_tiled_128_128_d(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes)
			: AttnSharedSkl2_sh_gqa_shard_tiled_128_128_p(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
	if ( head_dim == 192u && value_dim == 128u )
		return single != 0u
			? AttnSharedSkl2_sh_gqa_shard_tiled_192_128_d(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes)
			: AttnSharedSkl2_sh_gqa_shard_tiled_192_128_p(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
	if ( head_dim == 256u && value_dim == 256u )
		return single != 0u
			? AttnSharedSkl2_sh_gqa_shard_tiled_256_256_d(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes)
			: AttnSharedSkl2_sh_gqa_shard_tiled_256_256_p(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
	return single != 0u
		? AttnSharedSkl2_sh_gqa_shard_tiled_512_512_d(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes)
		: AttnSharedSkl2_sh_gqa_shard_tiled_512_512_p(gx, kv_heads, 1u, shared, 1u, stream, &any_cache, query_bf16, heads, kv_heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets, page_slots, page_bytes, slot_bytes);
}

static inline SparkGpuError LmGqaShardMergeLaunchC(
	uint32_t value_dim, const float *received, uint64_t source_stride, uint32_t sources, uint32_t heads, uint32_t rank,
	uint16_t *output_bf16, uint32_t rows, SparkGpuStream stream, const float *sinks)
{
	if ( rows == 0u || received == 0 || output_bf16 == 0 || sources == 0u || sources > SPARK_KV_SHARD_MAX_DEGREE ||
		rank >= sources || ((uint64_t)heads * value_dim) % sources != 0u ||
		source_stride < (uint64_t)rows * LmGqaShardRecordFloats(heads, value_dim, sources) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	return AttnSharedSkl2_sh_gqa_shard_merge_256(rows, 1u, 1u, 0u, 1u, stream,
		received, source_stride, sources, heads, rank, output_bf16, rows, sinks, value_dim);
}
#endif

#ifdef __cplusplus
template<uint32_t HEAD_DIM> static constexpr uint32_t LmGqaShardTiledTile(void) { return LmGqaShardTiledTileC(HEAD_DIM); }
template<uint32_t VALUE_DIM> static constexpr uint32_t LmGqaShardTiledValuePart(void) { return LmGqaShardTiledValuePartC(VALUE_DIM); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, uint32_t GROUP_WARPS>
static constexpr uint32_t LmGqaShardTiledSharedFor(uint32_t block_warps, bool single_row = false) { return LmGqaShardTiledSharedForC(HEAD_DIM, VALUE_DIM, GROUP_WARPS, block_warps, single_row ? 1u : 0u); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM> static constexpr uint32_t LmGqaShardTiledValueGroups(void) { return LmGqaShardTiledValueGroupsC(HEAD_DIM, VALUE_DIM); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM> static constexpr bool LmGqaShardTiledFits(void) { return LmGqaShardTiledFitsC(HEAD_DIM, VALUE_DIM); }
template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, uint32_t BLOCK_WARPS = LM_GQA_SHARD_TILED_WARPS, bool SINGLE_ROW = false>
static constexpr uint32_t LmGqaShardTiledSharedBytes(void) { return LmGqaShardTiledSharedForC(HEAD_DIM, VALUE_DIM, LmGqaShardTiledValueGroupsC(HEAD_DIM, VALUE_DIM), BLOCK_WARPS, SINGLE_ROW ? 1u : 0u); }

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<class Geometry, class Pages, uint32_t KV_HEADS, uint32_t HEAD_DIM, uint32_t VALUE_DIM>
static inline SparkGpuError LmGqaShardPartialLaunch(Pages cache, const uint16_t *query_bf16, uint32_t heads, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, float qk_scale, float *send, uint64_t destination_stride, uint32_t rows, SparkGpuStream stream, const uint32_t *block_mask = 0, uint32_t mask_words = 0u, uint32_t block_tokens = 1u, uint32_t window = 0u, const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	static_assert(LmGqaShardTiledFits<HEAD_DIM, VALUE_DIM>(), "shared GQA shard partial serves (128,128), (192,128), (256,256), (512,512)");
	return LmGqaShardPartialLaunchC(Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes, KV_HEADS, HEAD_DIM, VALUE_DIM,
		LmKvToAnyView(cache), query_bf16, heads, sequence_of_row, context_length, row_position, qk_scale, send, destination_stride,
		rows, stream, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets);
}

template<uint32_t VALUE_DIM>
static inline SparkGpuError LmGqaShardMergeLaunch(const float *received, uint64_t source_stride, uint32_t sources, uint32_t heads, uint32_t rank, uint16_t *output_bf16, uint32_t rows, SparkGpuStream stream, const float *sinks = 0)
{
	return LmGqaShardMergeLaunchC(VALUE_DIM, received, source_stride, sources, heads, rank, output_bf16, rows, stream, sinks);
}
#endif
#endif
