#pragma once

#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/dtype.cuh"
#include "inference/kernels/norm.cuh"
#include "runtime/launch.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

#define LM_DELTA_SNAPSHOT_MAX 8u
#define LM_DELTA_COLUMN_WARPS 4u
#define LM_DELTA_COLUMN_THREADS (LM_DELTA_COLUMN_WARPS * LM_WARP_LANES)
#define LM_DELTA_COLUMN_RING 3u
#define LM_DELTA_CHUNK 16u
#define LM_DELTA_CHUNK_THREADS 256u
#define LM_DELTA_CHUNK_SPLIT 4u
#define LM_CAUSAL_CONV_STREAMS 3u
#define LM_CAUSAL_CONV_TILE_THREADS 256u
#define LM_CAUSAL_CONV_TILE_CHANNELS 32u
#define LM_CAUSAL_CONV_TILE_ROWS 64u
#define LM_CAUSAL_CONV_SERIAL_ROWS 4u

enum LmConvActivation
{
	LM_CONV_NONE = 0,
	LM_CONV_SWISH = 1,
	LM_CONV_SWISH_ONCE = 2
};

template<class Weight>
struct LmCausalConvStreams
{
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const Weight *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
};

static inline uint64_t LmDeltaRuleSnapshotBytes(uint32_t key_heads, uint32_t key_dimension, uint32_t value_dimension)
{
	return((uint64_t)LM_DELTA_SNAPSHOT_MAX * key_heads * key_dimension * value_dimension * sizeof(float));
}

#if defined(__CUDACC__) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

template<uint32_t REDUCE_THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float, uint32_t COL_SLICE = VALUE_DIM>
static inline SparkGpuError LmDeltaRuleChunkDispatch(
	uint8_t *state_pool,
	uint32_t slot_bytes,
	const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count,
	const uint16_t *query_bf16,
	const uint16_t *key_bf16,
	const uint16_t *value_bf16,
	const float *forget_gate,
	const float *write_gate,
	uint16_t *output_bf16,
	uint32_t key_heads,
	uint32_t value_heads_per_key,
	uint32_t sequences,
	uint32_t commit,
	const uint32_t *sequence_row_indices,
	SparkGpuStream stream)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule chunk serves 128x128 fp32 state");
	constexpr uint32_t V_GROUPS = COL_SLICE / 16u;
	constexpr uint32_t K_SPLIT = 8u / V_GROUPS;
	constexpr uint32_t shared = (12432u + 2u * V_GROUPS * (K_SPLIT - 1u) * 256u) * 4u;
	constexpr uint32_t kid = COL_SLICE == 16u ? (uint32_t)ATTNSHAREDSKL2_sh_delta_rule_chunk_16
		: (COL_SLICE == 32u ? (uint32_t)ATTNSHAREDSKL2_sh_delta_rule_chunk_32
		: (COL_SLICE == 64u ? (uint32_t)ATTNSHAREDSKL2_sh_delta_rule_chunk_64 : (uint32_t)ATTNSHAREDSKL2_sh_delta_rule_chunk_128));
	(void)REDUCE_THREADS;
	return AttnSharedSkl2Launch(kid, dim3(sequences, key_heads, VALUE_DIM / COL_SLICE), LM_DELTA_CHUNK_THREADS, shared, stream,
		state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16,
		forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
}

template<uint32_t REDUCE_THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleChunkLaunch(
	uint8_t *state_pool,
	uint32_t slot_bytes,
	const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count,
	const uint16_t *query_bf16,
	const uint16_t *key_bf16,
	const uint16_t *value_bf16,
	const float *forget_gate,
	const float *write_gate,
	uint16_t *output_bf16,
	uint32_t key_heads,
	uint32_t value_heads_per_key,
	uint32_t sequences,
	uint32_t commit,
	const uint32_t *sequence_row_indices,
	SparkGpuStream stream)
{
	if ( sequences == 0u || key_heads == 0u )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( (uint64_t)key_heads <= 8u )
		return LmDeltaRuleChunkDispatch<REDUCE_THREADS,KEY_DIM,VALUE_DIM,State,16u>(state_pool,slot_bytes,state_index,sequence_row_begin,
			sequence_row_count,query_bf16,key_bf16,value_bf16,forget_gate,write_gate,output_bf16,key_heads,value_heads_per_key,sequences,commit,sequence_row_indices,stream);
	if ( (uint64_t)key_heads <= 12u )
		return LmDeltaRuleChunkDispatch<REDUCE_THREADS,KEY_DIM,VALUE_DIM,State,32u>(state_pool,slot_bytes,state_index,sequence_row_begin,
			sequence_row_count,query_bf16,key_bf16,value_bf16,forget_gate,write_gate,output_bf16,key_heads,value_heads_per_key,sequences,commit,sequence_row_indices,stream);
	if ( (uint64_t)key_heads <= 24u )
		return LmDeltaRuleChunkDispatch<REDUCE_THREADS,KEY_DIM,VALUE_DIM,State,64u>(state_pool,slot_bytes,state_index,sequence_row_begin,
			sequence_row_count,query_bf16,key_bf16,value_bf16,forget_gate,write_gate,output_bf16,key_heads,value_heads_per_key,sequences,commit,sequence_row_indices,stream);
	return LmDeltaRuleChunkDispatch<REDUCE_THREADS,KEY_DIM,VALUE_DIM,State,128u>(state_pool,slot_bytes,state_index,sequence_row_begin,
		sequence_row_count,query_bf16,key_bf16,value_bf16,forget_gate,write_gate,output_bf16,key_heads,value_heads_per_key,sequences,commit,sequence_row_indices,stream);
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleColumnLaunch(
	uint8_t *state_pool,
	uint32_t slot_bytes,
	const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count,
	const uint16_t *query_bf16,
	const uint16_t *key_bf16,
	const uint16_t *value_bf16,
	const float *forget_gate,
	const float *write_gate,
	uint16_t *output_bf16,
	uint32_t key_heads,
	uint32_t value_heads_per_key,
	uint32_t sequences,
	uint32_t commit,
	const uint32_t *sequence_row_indices,
	SparkGpuStream stream,
	const uint32_t *state_loads = 0,
	const uint32_t *state_saves = 0,
	float *snapshots = 0)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule column serves 128x128 fp32 state");
	(void)THREADS;
	return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_delta_rule_column_128, dim3(sequences, key_heads, VALUE_DIM / LM_WARP_LANES),
		LM_DELTA_COLUMN_THREADS, 0u, stream, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count,
		query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key,
		sequences, commit, sequence_row_indices, state_loads, state_saves, snapshots);
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleLaunch(
	uint32_t rows,
	uint8_t *state_pool,
	uint32_t slot_bytes,
	const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count,
	const uint16_t *query_bf16,
	const uint16_t *key_bf16,
	const uint16_t *value_bf16,
	const float *forget_gate,
	const float *write_gate,
	uint16_t *output_bf16,
	uint32_t key_heads,
	uint32_t value_heads_per_key,
	uint32_t sequences,
	uint32_t commit,
	const uint32_t *sequence_row_indices,
	SparkGpuStream stream,
	const uint32_t *state_loads = 0,
	const uint32_t *state_saves = 0,
	float *snapshots = 0)
{
	if ( commit != 0u && sequence_row_count == 0 && rows >= sequences * (LM_DELTA_CHUNK * 8u) && state_loads == 0 && state_saves == 0 )
		return LmDeltaRuleChunkLaunch<THREADS,KEY_DIM,VALUE_DIM,State>(state_pool,slot_bytes,state_index,sequence_row_begin,sequence_row_count,
			query_bf16,key_bf16,value_bf16,forget_gate,write_gate,output_bf16,key_heads,value_heads_per_key,sequences,commit,sequence_row_indices,stream);
	if ( rows == sequences && sequence_row_count == 0 && state_loads == 0 && state_saves == 0 && (uint64_t)sequences * key_heads >= 48u )
		return AttnSharedSkl2Launch(ATTNSHAREDSKL2_delta_rule_decode1_256_128_128_4_pdl, dim3(sequences, key_heads, VALUE_DIM / (4u * LM_WARP_LANES)),
			4u * LM_WARP_LANES, 0u, stream, state_pool, slot_bytes, state_index, sequence_row_begin, query_bf16, key_bf16, value_bf16,
			forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
	return LmDeltaRuleColumnLaunch<THREADS,KEY_DIM,VALUE_DIM,State>(state_pool,slot_bytes,state_index,sequence_row_begin,sequence_row_count,
		query_bf16,key_bf16,value_bf16,forget_gate,write_gate,output_bf16,key_heads,value_heads_per_key,sequences,commit,sequence_row_indices,
		stream,state_loads,state_saves,snapshots);
}

template<uint32_t KERNEL, uint32_t ACTIVATION, class Weight, uint32_t DILATION = 1u>
static inline SparkGpuError LmCausalConvLaunch(
	uint16_t *window,
	const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count,
	const uint16_t *input_bf16,
	const Weight *weight,
	uint16_t *output_bf16,
	uint32_t channels,
	uint32_t sequences,
	uint32_t commit,
	const uint32_t *sequence_row_indices,
	uint32_t rows,
	SparkGpuStream stream,
	const uint32_t *parent_rows = 0)
{
	if constexpr ( KERNEL == 4u && ACTIVATION == LM_CONV_SWISH && (DILATION == 1u || DILATION == 3u) )
	{
		constexpr bool kF32 = sizeof(Weight) == sizeof(float);
		const uint32_t serial_id = kF32 ? (uint32_t)ATTNSHAREDSKL2_sh_causal_conv_serial_4_swish_f32
			: (DILATION == 3u ? (uint32_t)ATTNSHAREDSKL2_sh_causal_conv_serial_4_d3_swish_bf16 : (uint32_t)ATTNSHAREDSKL2_causal_conv_serial_256_4_swish_bf16_pdl);
		const uint32_t tiled_id = kF32 ? (uint32_t)ATTNSHAREDSKL2_sh_causal_conv_tiled_4_swish_f32
			: (DILATION == 3u ? (uint32_t)ATTNSHAREDSKL2_sh_causal_conv_tiled_4_d3_swish_bf16 : (uint32_t)ATTNSHAREDSKL2_causal_conv_tiled_4_swish_bf16_pdl);
		if ( parent_rows != 0 || rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
			return AttnSharedSkl2Launch(serial_id, dim3(sequences, (channels + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS, 1u),
				LM_CAUSAL_CONV_TILE_THREADS, 0u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight,
				output_bf16, channels, sequences, commit, sequence_row_indices, parent_rows);
		return AttnSharedSkl2Launch(tiled_id, dim3(sequences, (channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u),
			LM_CAUSAL_CONV_TILE_THREADS, 0u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight,
			output_bf16, channels, sequences, commit, sequence_row_indices);
	}
	return SPARK_GPU_ERROR_INVALID_VALUE;
}

template<uint32_t KERNEL, uint32_t ACTIVATION, class Weight>
static inline SparkGpuError LmCausalConvStreamsLaunch(
	const LmCausalConvStreams<Weight> &streams,
	const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count,
	uint32_t sequences,
	uint32_t commit,
	const uint32_t *sequence_row_indices,
	uint32_t rows,
	SparkGpuStream stream,
	const uint32_t *parent_rows = 0)
{
	for (uint32_t index = 0u; index < LM_CAUSAL_CONV_STREAMS; ++index)
	{
		const SparkGpuError err = LmCausalConvLaunch<KERNEL, ACTIVATION, Weight, 1u>(
			streams.window[index], state_index, sequence_row_begin, sequence_row_count,
			streams.input_bf16[index], streams.weight[index], streams.output_bf16[index],
			streams.channels[index], sequences, commit, sequence_row_indices, rows, stream, parent_rows);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
	}
	return SPARK_GPU_SUCCESS;
}
#endif
