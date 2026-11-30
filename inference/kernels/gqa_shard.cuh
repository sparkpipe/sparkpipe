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
	return(heads * value_dim / degree);
}

static inline uint32_t LmGqaShardHeadSlots(uint32_t heads, uint32_t value_dim, uint32_t degree)
{
	return((LmGqaShardWidth(heads,value_dim,degree) + value_dim - 1u) / value_dim + 1u);
}

static inline uint32_t LmGqaShardRecordFloats(uint32_t heads, uint32_t value_dim, uint32_t degree)
{
	return(LmGqaShardWidth(heads,value_dim,degree) + 2u * LmGqaShardHeadSlots(heads,value_dim,degree));
}

static inline uint32_t LmGqaShardGeometryValid(uint32_t heads, uint32_t kv_heads, uint32_t value_dim, uint32_t degree)
{
	return(degree != 0u && degree <= SPARK_KV_SHARD_MAX_DEGREE && kv_heads != 0u && heads >= kv_heads &&
		(heads % kv_heads) == 0u && heads / kv_heads <= LM_GQA_SHARD_MAX_GROUP &&
		((uint64_t)heads * value_dim) % degree == 0u ? 1u : 0u);
}

template<uint32_t HEAD_DIM>
static constexpr uint32_t LmGqaShardTiledTile(void)
{
	return(HEAD_DIM <= 192u ? 64u : 32u);
}

template<uint32_t VALUE_DIM>
static constexpr uint32_t LmGqaShardTiledValuePart(void)
{
	return(VALUE_DIM < LM_GQA_SHARD_TILED_VALUE_PART ? VALUE_DIM : LM_GQA_SHARD_TILED_VALUE_PART);
}

template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, uint32_t GROUP_WARPS>
static constexpr uint32_t LmGqaShardTiledSharedFor(uint32_t block_warps, bool single_row = false)
{
	return(LmGqaShardTiledTile<HEAD_DIM>() * (HEAD_DIM + LmGqaShardTiledValuePart<VALUE_DIM>() * GROUP_WARPS) * 2u +
		(GROUP_WARPS > 1u ? (single_row ? GROUP_WARPS : block_warps) * (LmGqaShardTiledTile<HEAD_DIM>() / 8u) * 512u : 0u) +
		LmGqaShardTiledTile<HEAD_DIM>() * 16u);
}

template<uint32_t HEAD_DIM, uint32_t VALUE_DIM>
static constexpr uint32_t LmGqaShardTiledValueGroups(void)
{
	return((VALUE_DIM / LmGqaShardTiledValuePart<VALUE_DIM>()) % 2u == 0u && ((HEAD_DIM / 16u) % 2u) == 0u &&
		LmGqaShardTiledSharedFor<HEAD_DIM,VALUE_DIM,2u>(LM_GQA_SHARD_TILED_WARPS) <= LM_PREFILL_ATTN_SHARED_LIMIT ? 2u : 1u);
}

template<uint32_t HEAD_DIM, uint32_t VALUE_DIM>
static constexpr bool LmGqaShardTiledFits(void)
{
	return((HEAD_DIM == 128u && VALUE_DIM == 128u) || (HEAD_DIM == 192u && VALUE_DIM == 128u) ||
		(HEAD_DIM == 256u && VALUE_DIM == 256u) || (HEAD_DIM == 512u && VALUE_DIM == 512u));
}

template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, uint32_t BLOCK_WARPS = LM_GQA_SHARD_TILED_WARPS, bool SINGLE_ROW = false>
static constexpr uint32_t LmGqaShardTiledSharedBytes(void)
{
	return(LmGqaShardTiledSharedFor<HEAD_DIM,VALUE_DIM,LmGqaShardTiledValueGroups<HEAD_DIM,VALUE_DIM>()>(BLOCK_WARPS,SINGLE_ROW));
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

template<uint32_t HEAD_DIM, uint32_t VALUE_DIM, bool SINGLE_ROW, bool WIDE = false>
static constexpr uint32_t LmGqaShardTiledKernelId(void)
{
	if constexpr ( HEAD_DIM == 128u && VALUE_DIM == 128u )
		return SINGLE_ROW ? (uint32_t)(WIDE ? ATTNSHAREDSKL2_sh_gqa_shard_tiled_128_128_d8 : ATTNSHAREDSKL2_sh_gqa_shard_tiled_128_128_d) : (uint32_t)ATTNSHAREDSKL2_sh_gqa_shard_tiled_128_128_p;
	else if constexpr ( HEAD_DIM == 192u && VALUE_DIM == 128u )
		return SINGLE_ROW ? (uint32_t)(WIDE ? ATTNSHAREDSKL2_sh_gqa_shard_tiled_192_128_d8 : ATTNSHAREDSKL2_sh_gqa_shard_tiled_192_128_d) : (uint32_t)ATTNSHAREDSKL2_sh_gqa_shard_tiled_192_128_p;
	else if constexpr ( HEAD_DIM == 256u && VALUE_DIM == 256u )
		return SINGLE_ROW ? (uint32_t)(WIDE ? ATTNSHAREDSKL2_sh_gqa_shard_tiled_256_256_d8 : ATTNSHAREDSKL2_sh_gqa_shard_tiled_256_256_d) : (uint32_t)ATTNSHAREDSKL2_sh_gqa_shard_tiled_256_256_p;
	else
		return SINGLE_ROW ? (uint32_t)(WIDE ? ATTNSHAREDSKL2_sh_gqa_shard_tiled_512_512_d8 : ATTNSHAREDSKL2_sh_gqa_shard_tiled_512_512_d) : (uint32_t)ATTNSHAREDSKL2_sh_gqa_shard_tiled_512_512_p;
}

template<class Geometry, class Pages, uint32_t KV_HEADS, uint32_t HEAD_DIM, uint32_t VALUE_DIM>
static inline SparkGpuError LmGqaShardPartialLaunch(
	Pages cache,
	const uint16_t *query_bf16,
	uint32_t heads,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *row_position,
	float qk_scale,
	float *send,
	uint64_t destination_stride,
	uint32_t rows,
	SparkGpuStream stream,
	const uint32_t *block_mask = 0,
	uint32_t mask_words = 0u,
	uint32_t block_tokens = 1u,
	uint32_t window = 0u,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	static_assert(LmGqaShardTiledFits<HEAD_DIM, VALUE_DIM>(), "shared GQA shard partial serves (128,128), (192,128), (256,256), (512,512)");
	const uint32_t degree = cache.shard.degree;
	if ( rows == 0u || query_bf16 == 0 || send == 0 || sequence_of_row == 0 || context_length == 0 || (fork_positions == 0) != (slot_offsets == 0) ||
		LmGqaShardGeometryValid(heads,KV_HEADS,VALUE_DIM,degree) == 0u ||
		SparkKvShardValid(cache.shard,Geometry::kPageSlots) == 0u ||
		destination_stride < (uint64_t)rows * LmGqaShardRecordFloats(heads,VALUE_DIM,degree) ||
		(block_mask != 0 && (mask_words == 0u || block_tokens == 0u)) )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	constexpr uint32_t PART = LmGqaShardTiledValuePart<VALUE_DIM>();
	constexpr uint32_t V_GROUPS = LmGqaShardTiledValueGroups<HEAD_DIM,VALUE_DIM>();
	constexpr uint32_t Z_PARTS = VALUE_DIM / (PART * V_GROUPS);
	const uint32_t group = heads / KV_HEADS;
	const LmKvAnyView any_cache = LmKvToAnyView(cache);
	if ( rows <= 64u )
	{
		constexpr uint32_t shared = LmGqaShardTiledSharedBytes<HEAD_DIM,VALUE_DIM,4u,true>();
		const uint32_t head_tiles = (group + 15u) >> 4u, wide = rows <= 2u && (uint64_t)rows * head_tiles * KV_HEADS * Z_PARTS <= 24u ? 1u : 0u;
		return AttnSharedSkl2Launch(wide != 0u ? LmGqaShardTiledKernelId<HEAD_DIM,VALUE_DIM,true,true>() : LmGqaShardTiledKernelId<HEAD_DIM,VALUE_DIM,true>(),
			dim3(rows * head_tiles * Z_PARTS, KV_HEADS, 1u), wide != 0u ? LM_GQA_SHARD_TILED_THREADS : 128u, shared, stream,
			any_cache, query_bf16, heads, KV_HEADS, sequence_of_row, context_length, row_position, qk_scale,
			send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets,
			Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
	}
	constexpr uint32_t PREFILL_QUERIES = (LM_GQA_SHARD_TILED_WARPS / V_GROUPS) * 16u;
	constexpr uint32_t shared = LmGqaShardTiledSharedBytes<HEAD_DIM,VALUE_DIM,LM_GQA_SHARD_TILED_WARPS,false>();
	return AttnSharedSkl2Launch(LmGqaShardTiledKernelId<HEAD_DIM,VALUE_DIM,false>(),
		dim3(((rows * group + PREFILL_QUERIES - 1u) / PREFILL_QUERIES) * Z_PARTS, KV_HEADS, 1u), LM_GQA_SHARD_TILED_THREADS, shared, stream,
		any_cache, query_bf16, heads, KV_HEADS, sequence_of_row, context_length, row_position, qk_scale,
		send, destination_stride, rows, block_mask, mask_words, block_tokens, window, fork_positions, slot_offsets,
		Geometry::kPageSlots, Geometry::kPageBytes, Geometry::kSlotBytes);
}

template<uint32_t VALUE_DIM>
static inline SparkGpuError LmGqaShardMergeLaunch(
	const float *received,
	uint64_t source_stride,
	uint32_t sources,
	uint32_t heads,
	uint32_t rank,
	uint16_t *output_bf16,
	uint32_t rows,
	SparkGpuStream stream,
	const float *sinks = 0)
{
	if ( rows == 0u || received == 0 || output_bf16 == 0 || sources == 0u || sources > SPARK_KV_SHARD_MAX_DEGREE ||
		rank >= sources || ((uint64_t)heads * VALUE_DIM) % sources != 0u ||
		source_stride < (uint64_t)rows * LmGqaShardRecordFloats(heads,VALUE_DIM,sources) )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_gqa_shard_merge_256, dim3(rows, 1u, 1u), 256u, 0u, stream,
		received, source_stride, sources, heads, rank, output_bf16, rows, sinks, VALUE_DIM);
}
#endif
