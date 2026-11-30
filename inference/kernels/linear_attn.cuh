#pragma once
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

typedef enum LmConvActivation
{
	LM_CONV_NONE = 0,
	LM_CONV_SWISH = 1,
	LM_CONV_SWISH_ONCE = 2
} LmConvActivation;

typedef struct LmCausalConvStreamsC
{
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const void *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
} LmCausalConvStreamsC;

static inline uint64_t LmDeltaRuleSnapshotBytes(uint32_t key_heads, uint32_t key_dimension, uint32_t value_dimension)
{
	return (uint64_t)LM_DELTA_SNAPSHOT_MAX * key_heads * key_dimension * value_dimension * sizeof(float);
}

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
#include "inference/kernels/attn_shared_skl2.h"

static inline SparkGpuError LmDeltaRuleChunkDispatchC(
	uint32_t value_dim, uint32_t col_slice,
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads,
	uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	const uint32_t v_groups = col_slice / 16u;
	const uint32_t k_split = 8u / v_groups;
	const uint32_t shared = (12432u + 2u * v_groups * (k_split - 1u) * 256u) * 4u;
	const uint32_t gz = value_dim / col_slice;
	if ( col_slice == 16u )
		return AttnSharedSkl2_sh_delta_rule_chunk_16(sequences, key_heads, gz, shared, 1u, stream, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
	if ( col_slice == 32u )
		return AttnSharedSkl2_sh_delta_rule_chunk_32(sequences, key_heads, gz, shared, 1u, stream, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
	if ( col_slice == 64u )
		return AttnSharedSkl2_sh_delta_rule_chunk_64(sequences, key_heads, gz, shared, 1u, stream, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
	return AttnSharedSkl2_sh_delta_rule_chunk_128(sequences, key_heads, gz, shared, 1u, stream, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
}

static inline SparkGpuError LmDeltaRuleChunkLaunchC(
	uint32_t value_dim, uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16,
	const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate,
	uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences,
	uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	if ( sequences == 0u || key_heads == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t slice = key_heads <= 8u ? 16u : (key_heads <= 12u ? 32u : (key_heads <= 24u ? 64u : 128u));
	return LmDeltaRuleChunkDispatchC(value_dim, slice, state_pool, slot_bytes, state_index, sequence_row_begin,
		sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16,
		key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream);
}

static inline SparkGpuError LmDeltaRuleColumnLaunchC(
	uint32_t value_dim, uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16,
	const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate,
	uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences,
	uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream,
	const uint32_t *state_loads, const uint32_t *state_saves, float *snapshots)
{
	return AttnSharedSkl2_sh_delta_rule_column_128(sequences, key_heads, value_dim / LM_WARP_LANES, 0u, 1u, stream,
		state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count,
		query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key,
		sequences, commit, sequence_row_indices, state_loads, state_saves, snapshots);
}

static inline SparkGpuError LmDeltaRuleLaunchC(
	uint32_t value_dim, uint32_t rows, uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16,
	const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate,
	uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences,
	uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream,
	const uint32_t *state_loads, const uint32_t *state_saves, float *snapshots)
{
	if ( commit != 0u && sequence_row_count == 0 && rows >= sequences * (LM_DELTA_CHUNK * 8u) && state_loads == 0 && state_saves == 0 )
		return LmDeltaRuleChunkLaunchC(value_dim, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count,
			query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream);
	if ( rows == sequences && sequence_row_count == 0 && state_loads == 0 && state_saves == 0 && (uint64_t)sequences * key_heads >= 48u )
		return AttnSharedSkl2_delta_rule_decode1_256_128_128_4_pdl(sequences, key_heads, value_dim / (4u * LM_WARP_LANES), 0u, 1u, stream,
			state_pool, slot_bytes, state_index, sequence_row_begin, query_bf16, key_bf16, value_bf16,
			forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices);
	return LmDeltaRuleColumnLaunchC(value_dim, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count,
		query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices,
		stream, state_loads, state_saves, snapshots);
}

static inline SparkGpuError LmCausalConvLaunchC(
	uint32_t kernel, uint32_t activation, uint32_t weight_is_f32, uint32_t dilation,
	uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *input_bf16, const void *weight, uint16_t *output_bf16, uint32_t channels, uint32_t sequences,
	uint32_t commit, const uint32_t *sequence_row_indices, uint32_t rows, SparkGpuStream stream, const uint32_t *parent_rows)
{
	if ( kernel != 4u || activation != LM_CONV_SWISH || (dilation != 1u && dilation != 3u) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const uint32_t gy_s = (channels + LM_CAUSAL_CONV_TILE_THREADS - 1u) / LM_CAUSAL_CONV_TILE_THREADS;
	const uint32_t gy_t = (channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	if ( parent_rows != 0 || rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
	{
		if ( weight_is_f32 != 0u )
			return AttnSharedSkl2_sh_causal_conv_serial_4_swish_f32(sequences, gy_s, 1u, 0u, 1u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices, parent_rows);
		return dilation == 3u
			? AttnSharedSkl2_sh_causal_conv_serial_4_d3_swish_bf16(sequences, gy_s, 1u, 0u, 1u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices, parent_rows)
			: AttnSharedSkl2_causal_conv_serial_256_4_swish_bf16_pdl(sequences, gy_s, 1u, 0u, 1u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices, parent_rows);
	}
	if ( weight_is_f32 != 0u )
		return AttnSharedSkl2_sh_causal_conv_tiled_4_swish_f32(sequences, gy_t, 1u, 0u, 1u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices);
	return dilation == 3u
		? AttnSharedSkl2_sh_causal_conv_tiled_4_d3_swish_bf16(sequences, gy_t, 1u, 0u, 1u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices)
		: AttnSharedSkl2_causal_conv_tiled_4_swish_bf16_pdl(sequences, gy_t, 1u, 0u, 1u, stream, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices);
}

static inline SparkGpuError LmCausalConvStreamsLaunchC(
	uint32_t kernel, uint32_t activation, uint32_t weight_is_f32, const LmCausalConvStreamsC *streams,
	const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, uint32_t rows, SparkGpuStream stream, const uint32_t *parent_rows)
{
	for ( uint32_t index = 0u; index < LM_CAUSAL_CONV_STREAMS; ++index )
	{
		const SparkGpuError err = LmCausalConvLaunchC(kernel, activation, weight_is_f32, 1u,
			streams->window[index], state_index, sequence_row_begin, sequence_row_count,
			streams->input_bf16[index], streams->weight[index], streams->output_bf16[index],
			streams->channels[index], sequences, commit, sequence_row_indices, rows, stream, parent_rows);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
	}
	return SPARK_GPU_SUCCESS;
}
#endif

#ifdef __cplusplus
template<class Weight>
struct LmCausalConvStreams
{
	uint16_t *window[LM_CAUSAL_CONV_STREAMS];
	const uint16_t *input_bf16[LM_CAUSAL_CONV_STREAMS];
	const Weight *weight[LM_CAUSAL_CONV_STREAMS];
	uint16_t *output_bf16[LM_CAUSAL_CONV_STREAMS];
	uint32_t channels[LM_CAUSAL_CONV_STREAMS];
};

#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) || defined(LM_HOST_CUDA_PRELUDE)
template<uint32_t REDUCE_THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float, uint32_t COL_SLICE = VALUE_DIM>
static inline SparkGpuError LmDeltaRuleChunkDispatch(uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule chunk serves 128x128 fp32 state");
	(void)REDUCE_THREADS;
	return LmDeltaRuleChunkDispatchC(VALUE_DIM, COL_SLICE, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream);
}

template<uint32_t REDUCE_THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleChunkLaunch(uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule chunk serves 128x128 fp32 state");
	(void)REDUCE_THREADS;
	return LmDeltaRuleChunkLaunchC(VALUE_DIM, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream);
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleColumnLaunch(uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream, const uint32_t *state_loads = 0, const uint32_t *state_saves = 0, float *snapshots = 0)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule column serves 128x128 fp32 state");
	(void)THREADS;
	return LmDeltaRuleColumnLaunchC(VALUE_DIM, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream, state_loads, state_saves, snapshots);
}

template<uint32_t THREADS, uint32_t KEY_DIM, uint32_t VALUE_DIM, class State = float>
static inline SparkGpuError LmDeltaRuleLaunch(uint32_t rows, uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16, const float *forget_gate, const float *write_gate, uint16_t *output_bf16, uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream, const uint32_t *state_loads = 0, const uint32_t *state_saves = 0, float *snapshots = 0)
{
	static_assert(KEY_DIM == 128u && VALUE_DIM == 128u && sizeof(State) == sizeof(float), "shared delta rule serves 128x128 fp32 state");
	(void)THREADS;
	return LmDeltaRuleLaunchC(VALUE_DIM, rows, state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16, forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, stream, state_loads, state_saves, snapshots);
}

template<uint32_t KERNEL, uint32_t ACTIVATION, class Weight, uint32_t DILATION = 1u>
static inline SparkGpuError LmCausalConvLaunch(uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16, uint32_t channels, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, uint32_t rows, SparkGpuStream stream, const uint32_t *parent_rows = 0)
{
	return LmCausalConvLaunchC(KERNEL, ACTIVATION, sizeof(Weight) == sizeof(float) ? 1u : 0u, DILATION, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices, rows, stream, parent_rows);
}

template<uint32_t KERNEL, uint32_t ACTIVATION, class Weight>
static inline SparkGpuError LmCausalConvStreamsLaunch(const LmCausalConvStreams<Weight> &streams, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, uint32_t rows, SparkGpuStream stream, const uint32_t *parent_rows = 0)
{
	LmCausalConvStreamsC cs;
	for ( uint32_t i = 0u; i < LM_CAUSAL_CONV_STREAMS; ++i )
	{
		cs.window[i] = streams.window[i];
		cs.input_bf16[i] = streams.input_bf16[i];
		cs.weight[i] = streams.weight[i];
		cs.output_bf16[i] = streams.output_bf16[i];
		cs.channels[i] = streams.channels[i];
	}
	return LmCausalConvStreamsLaunchC(KERNEL, ACTIVATION, sizeof(Weight) == sizeof(float) ? 1u : 0u, &cs, state_index, sequence_row_begin, sequence_row_count, sequences, commit, sequence_row_indices, rows, stream, parent_rows);
}
#endif
#endif
