#pragma once
#include_next "inference/kernels/attn.cuh"
#include <math.h>
#include <vector>

template<class Geometry, uint32_t THREADS, uint32_t LATENT, uint32_t ROPE>
static inline void LmAttentionDecodeKernel(
	const uint16_t *query_latent_bf16,
	const uint16_t *query_rope_bf16,
	LmKvView cache,
	const uint32_t *sequence_of_row,
	const uint32_t *context_length,
	const uint32_t *selected_positions,
	uint32_t selected_count,
	uint32_t heads,
	float qk_scale,
	uint16_t *output_bf16,
	const uint32_t *row_position = 0,
	const uint32_t *fork_positions = 0,
	const uint32_t *slot_offsets = 0)
{
	(void)query_rope_bf16;
	if ( threadIdx.x != 0u )
		return;
	const uint32_t row = blockIdx.x, head = blockIdx.y;
	const uint32_t sequence = sequence_of_row[row];
	if ( !LmKvCheckSequence(cache, row, sequence) )
		return;
	const uint32_t fork = fork_positions != 0 ? fork_positions[row] : 0xffffffffu;
	const uint32_t offset = slot_offsets != 0 ? slot_offsets[row] : 0u;
	const uint32_t max_pos = row_position != 0 ? row_position[row] : 0xffffffffu;
	const uint32_t positions = selected_positions != 0 ? selected_count : context_length[sequence];
	const uint16_t *q = query_latent_bf16 + ((uint64_t)row * heads + head) * (LATENT + ROPE);
	std::vector<float> acc(LATENT, 0.0f);
	float running_max = -INFINITY, running_sum = 0.0f;
	for (uint32_t step = 0u; step < positions; ++step)
	{
		uint32_t position = selected_positions != 0 ? selected_positions[(uint64_t)row * selected_count + step] : step;
		if ( row_position != 0 && position > max_pos )
			continue;
		if ( position >= fork )
			position += offset;
		const uint8_t *slot = LmKvSlotRequired<Geometry>(cache, sequence, position, row, LM_KV_ACCESS_READ);
		if ( slot == 0 )
			return;
		float score = 0.0f;
		for (uint32_t i = 0u; i < LATENT + ROPE; ++i)
			score += LmBf16ToFloat(q[i]) * LmBf16ToFloat(((const uint16_t *)slot)[i]);
		score *= qk_scale;
		const float prev = running_max;
		running_max = fmaxf(running_max, score);
		const float sc = prev == -INFINITY ? 0.0f : expf(prev - running_max);
		const float pr = expf(score - running_max);
		running_sum = running_sum * sc + pr;
		const float vw = SparkMathAttentionValueWeight(pr);
		for (uint32_t i = 0u; i < LATENT; ++i)
			acc[i] = acc[i] * sc + vw * LmBf16ToFloat(((const uint16_t *)slot)[i]);
	}
	const float denom = fmaxf(running_sum, 1.0e-20f);
	uint16_t *out = output_bf16 + ((uint64_t)row * heads + head) * LATENT;
	for (uint32_t i = 0u; i < LATENT; ++i)
		out[i] = LmFloatToBf16(acc[i] / denom);
}

template<class Geometry, uint32_t LATENT>
static inline SparkGpuError LmLatentAttentionHeadsLaunch(
	const uint16_t *query_latent_bf16, LmKvView cache, const uint32_t *sequence_of_row,
	const uint32_t *context_length, const uint32_t *selected_positions, uint32_t selected_count,
	uint32_t heads, float qk_scale, uint16_t *output_bf16, const uint32_t *row_position,
	uint32_t rows, uint32_t position_bound, uint32_t split_context_threshold,
	float *split_partials, uint32_t split_partial_blocks, uint32_t multiprocessor_count,
	SparkGpuStream stream)
{
	(void)position_bound; (void)split_context_threshold; (void)split_partials; (void)split_partial_blocks; (void)multiprocessor_count; (void)stream;
	if (heads != 1u && heads != 2u && heads != 4u)
		return SPARK_GPU_ERROR_NOT_SUPPORTED;
	for (uint32_t row = 0u; row < rows; ++row)
	{
		const uint32_t seq = sequence_of_row[row];
		if (!LmKvCheckSequence(cache, row, seq)) continue;
		const uint32_t maxp = row_position != 0 ? row_position[row] : 0xffffffffu;
		const uint32_t positions = selected_positions != 0 ? selected_count : context_length[seq];
		for (uint32_t head = 0u; head < heads; ++head)
		{
			const uint16_t *q = query_latent_bf16 + ((uint64_t)row * heads + head) * LATENT;
			std::vector<float> acc(LATENT, 0.0f);
			float rmax = -INFINITY, rsum = 0.0f;
			bool failed = false;
			for (uint32_t step = 0u; step < positions; ++step)
			{
				const uint32_t pos = selected_positions != 0 ? selected_positions[(uint64_t)row * selected_count + step] : step;
				if (pos == 0xffffffffu || (row_position != 0 && pos > maxp)) continue;
				const uint8_t *slot = LmKvSlotRequired<Geometry>(cache, seq, pos, row, LM_KV_ACCESS_READ);
				if (slot == 0) { failed = true; break; }
				float s = 0.0f;
				for (uint32_t i = 0u; i < LATENT; ++i) s += LmBf16ToFloat(q[i]) * LmBf16ToFloat(((const uint16_t *)slot)[i]);
				s *= qk_scale;
				const float prev = rmax; rmax = fmaxf(rmax, s);
				const float sc = prev == -INFINITY ? 0.0f : expf(prev - rmax);
				const float pr = expf(s - rmax);
				rsum = rsum * sc + pr;
				const float vw = SparkMathAttentionValueWeight(pr);
				for (uint32_t i = 0u; i < LATENT; ++i) acc[i] = acc[i] * sc + vw * LmBf16ToFloat(((const uint16_t *)slot)[i]);
			}
			if (failed) continue;
			const float den = fmaxf(rsum, 1.0e-20f);
			uint16_t *out = output_bf16 + ((uint64_t)row * heads + head) * LATENT;
			for (uint32_t i = 0u; i < LATENT; ++i) out[i] = LmFloatToBf16(acc[i] / den);
		}
	}
	return SPARK_GPU_SUCCESS;
}
