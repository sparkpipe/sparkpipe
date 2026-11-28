#pragma once

#include "inference/kernels/topk.cuh"

#define LM_TOPK_WARP_PER_LANE 16u
#define LM_TOPK_WARPS 8u
#define LM_TOPK_WARPS_PER_LANE 4u

template<uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static __device__ __forceinline__ void LmTopkWarpsRow(const float *__restrict__ scores, uint32_t n, uint32_t *__restrict__ out_indices, float *__restrict__ out_values, const float *__restrict__ selection_bias, const uint16_t *__restrict__ logits_bf16, float mixture_scale, uint32_t *__restrict__ fault, uint32_t row)
{
	static_assert(K > 0u && K <= LM_WARP_LANES, "top-k must fit within one warp");
	constexpr uint32_t width = LM_WARP_LANES;
	const uint32_t lane = threadIdx.x % width,warp = threadIdx.x / width;
	const uint64_t base = (uint64_t)row * n;
	__shared__ uint32_t warp_keys[LM_TOPK_WARPS][K],warp_slots[LM_TOPK_WARPS][K];
	__shared__ float warp_values[LM_TOPK_WARPS][K];
	uint32_t keys[LM_TOPK_WARPS_PER_LANE];
	float raw[LM_TOPK_WARPS_PER_LANE];
	uint32_t item,round,slot,step,best_key,best_slot,chosen = 0u,last_key = 0u;
	float value = 0.0f,tree,total;
	#pragma unroll
	for ( item = 0u; item < LM_TOPK_WARPS_PER_LANE; item++ )
	{
		const uint32_t index = (warp * LM_TOPK_WARPS_PER_LANE + item) * width + lane;
		if ( index < n )
		{
			raw[item] = LmTopkScore<SCORE_TRANSFORM>(scores,logits_bf16,base + index);
			keys[item] = LmTopkRouteKey(raw[item] + (selection_bias != 0 ? selection_bias[index] : 0.0f));
		}
		else
		{
			raw[item] = 0.0f;
			keys[item] = 0u;
		}
	}
	for ( round = 0u; round < K; round++ )
	{
		best_key = 0u;
		best_slot = n;
		#pragma unroll
		for ( item = 0u; item < LM_TOPK_WARPS_PER_LANE; item++ )
		{
			const uint32_t index = (warp * LM_TOPK_WARPS_PER_LANE + item) * width + lane;
			if ( keys[item] > best_key || (keys[item] == best_key && index < best_slot) )
			{
				best_key = keys[item];
				best_slot = index;
			}
		}
		#pragma unroll
		for ( step = width / 2u; step > 0u; step >>= 1u )
		{
			const uint32_t other_key = __shfl_xor_sync(0xffffffffu,best_key,step);
			const uint32_t other_slot = __shfl_xor_sync(0xffffffffu,best_slot,step);
			if ( other_key > best_key || (other_key == best_key && other_slot < best_slot) )
			{
				best_key = other_key;
				best_slot = other_slot;
			}
		}
		if ( best_slot < n )
		{
			const uint32_t winner_item = best_slot / width - warp * LM_TOPK_WARPS_PER_LANE;
			const uint32_t winner_lane = best_slot % width;
			float winner_value = 0.0f;
			if ( lane == winner_lane )
			{
				winner_value = raw[winner_item];
				keys[winner_item] = 0u;
			}
			winner_value = __shfl_sync(0xffffffffu,winner_value,winner_lane);
			if ( lane == 0u )
			{
				warp_keys[warp][round] = best_key;
				warp_slots[warp][round] = best_slot;
				warp_values[warp][round] = winner_value;
			}
		}
		else if ( lane == 0u )
		{
			warp_keys[warp][round] = 0u;
			warp_slots[warp][round] = n;
			warp_values[warp][round] = 0.0f;
		}
	}
	__syncthreads();
	if ( warp != 0u )
		return;
	constexpr uint32_t merged = (LM_TOPK_WARPS * K + width - 1u) / width;
	uint32_t mkeys[merged],mslots[merged];
	float mraw[merged];
	#pragma unroll
	for ( item = 0u; item < merged; item++ )
	{
		const uint32_t flat = item * width + lane;
		if ( flat < LM_TOPK_WARPS * K )
		{
			mkeys[item] = warp_keys[flat / K][flat % K];
			mslots[item] = warp_slots[flat / K][flat % K];
			mraw[item] = warp_values[flat / K][flat % K];
		}
		else
		{
			mkeys[item] = 0u;
			mslots[item] = n;
			mraw[item] = 0.0f;
		}
	}
	for ( round = 0u; round < K; round++ )
	{
		best_key = 0u;
		best_slot = n;
		slot = merged;
		#pragma unroll
		for ( item = 0u; item < merged; item++ )
			if ( mkeys[item] > best_key || (mkeys[item] == best_key && mslots[item] < best_slot) )
			{
				best_key = mkeys[item];
				best_slot = mslots[item];
				slot = item;
			}
		#pragma unroll
		for ( step = width / 2u; step > 0u; step >>= 1u )
		{
			const uint32_t other_key = __shfl_xor_sync(0xffffffffu,best_key,step);
			const uint32_t other_slot = __shfl_xor_sync(0xffffffffu,best_slot,step);
			if ( other_key > best_key || (other_key == best_key && other_slot < best_slot) )
			{
				best_key = other_key;
				best_slot = other_slot;
			}
		}
		last_key = best_key;
		const uint32_t mask = __ballot_sync(0xffffffffu,slot < merged && mslots[slot] == best_slot);
		const uint32_t winner_lane = mask != 0u ? (uint32_t)__ffs((int)mask) - 1u : 0u;
		float winner_value = 0.0f;
		if ( lane == winner_lane && slot < merged )
		{
			winner_value = mraw[slot];
			mkeys[slot] = 0u;
			mslots[slot] = n;
		}
		winner_value = __shfl_sync(0xffffffffu,winner_value,winner_lane);
		if ( lane == round )
		{
			chosen = best_slot;
			value = winner_value;
		}
	}
	if ( lane == 0u )
		LmTopkRouteFault(fault,last_key);
	if ( lane < K )
		out_indices[(uint64_t)row * K + lane] = chosen;
	if ( out_values == 0 )
		return;
	tree = lane < K ? value : 0.0f;
	#pragma unroll
	for ( step = width / 2u; step > 0u; step >>= 1u )
	{
		float other = __shfl_down_sync(0xffffffffu,tree,step);
		tree = lane < step ? tree + other : tree;
	}
	total = __shfl_sync(0xffffffffu,tree,0) + 1e-20f;
	if ( lane < K )
		out_values[(uint64_t)row * K + lane] = RENORMALISE ? (value / total) * mixture_scale : value * mixture_scale;
}

template<uint32_t THREADS, uint32_t K, bool RENORMALISE, uint32_t SCORE_TRANSFORM>
static SparkGpuError LmTopkRouteLaunch(uint32_t rows, const float *scores, uint32_t n, uint32_t *out_indices, float *out_values, const float *selection_bias, const uint16_t *logits_bf16, float mixture_scale, uint32_t *fault, SparkGpuStream stream)
{
	if ( fault == 0 || n < K || n > LM_TOPK_SMALL_LIMIT )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( rows == 0u )
		return(SPARK_GPU_SUCCESS);
#if defined(__CUDACC__) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2Launch(ROUTESKL2_route_topk_select_256, dim3(rows), 256u, stream,
		scores, logits_bf16, selection_bias, n, K, 1u, 1u, SCORE_TRANSFORM,
		RENORMALISE ? 1u : 0u, mixture_scale, out_indices, out_values, fault);
#else
	(void)scores; (void)out_indices; (void)out_values; (void)selection_bias; (void)logits_bf16; (void)mixture_scale; (void)stream;
	return(SPARK_GPU_ERROR_NOT_SUPPORTED);
#endif
}
