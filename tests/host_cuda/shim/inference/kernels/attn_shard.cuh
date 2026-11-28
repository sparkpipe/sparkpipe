#pragma once
#include_next "inference/kernels/attn_shard.cuh"

template<uint32_t LATENT, uint32_t ROPE>
static inline SparkGpuError LmLatentShardQueryPackLaunch(
	const uint16_t *latent_bf16, const uint16_t *rope_bf16, uint32_t heads, uint32_t rows, uint16_t *query_bf16, SparkGpuStream stream)
{
	(void)stream;
	if (latent_bf16 == 0 || rope_bf16 == 0 || query_bf16 == 0 || heads == 0u || rows == 0u)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	for (uint32_t r = 0u; r < rows; ++r)
		for (uint32_t h = 0u; h < heads; ++h)
		{
			const uint64_t p = (uint64_t)r * heads + h;
			memcpy(query_bf16 + p * (LATENT + ROPE), latent_bf16 + p * LATENT, (size_t)LATENT * 2u);
			memcpy(query_bf16 + p * (LATENT + ROPE) + LATENT, rope_bf16 + p * ROPE, (size_t)ROPE * 2u);
		}
	return SPARK_GPU_SUCCESS;
}

template<class Geometry, class Pages, uint32_t LATENT, uint32_t ROPE, uint32_t HEADS_PER_BLOCK = 1u>
static inline void LmLatentShardPartialKernel(
	Pages cache, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale,
	float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies,
	const uint32_t *split_positions, const uint32_t *split_offsets,
	const uint32_t *fork_positions = 0, const uint32_t *slot_offsets = 0)
{
	if (blockIdx.x != 0u || blockIdx.y != 0u || threadIdx.x != 0u)
		return;
	const uint32_t total_heads = gridDim.x * HEADS_PER_BLOCK, rows = gridDim.y;
	const uint32_t kid = ROPE == 64u
		? (HEADS_PER_BLOCK == 2u ? (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h2 : (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h1)
		: (HEADS_PER_BLOCK == 2u ? (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h2 : (uint32_t)ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h1);
	(void)AttnSharedSkl2Launch(kid, dim3(total_heads / HEADS_PER_BLOCK, rows, 1u), 256u, 0u, 0,
		LmKvToAnyView(cache), query_bf16, query_rank_stride, heads_per_rank, sequence_of_row, context_length, row_position,
		selected_positions, selected_count, dense_limit, qk_scale, partials, partial_rank_stride, record_heads, record_copies,
		split_positions, split_offsets, fork_positions, slot_offsets, Geometry::kPageSlots, Geometry::kSlotBytes);
}
