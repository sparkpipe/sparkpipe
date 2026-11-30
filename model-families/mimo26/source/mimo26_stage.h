#pragma once

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/scale.h"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/kernels/weight_codec.cuh"
#include "runtime/gemm.cuh"
#include "sparkpipe/spark_mimo26_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_mimo26_embedded.h"

#define MM_THREADS 256u
#define MM_FP8_GROUP 128u
#define MM_MAX_LAYERS 72u
#define MM_MAX_ROPE_HALF 64u

typedef struct MimoConfig
{
	const char *tag;
	const char *name;
	const char *report_tag;
	const char *full_pattern;
	uint32_t tp_degree;
	uint32_t hidden;
	uint32_t layers;
	uint32_t full_layers;
	uint32_t vocab;
	uint32_t heads;
	uint32_t sliding_kv_heads;
	uint32_t full_kv_heads;
	uint32_t head_dim;
	uint32_t value_dim;
	uint32_t rope_dim;
	uint32_t window;
	float sliding_theta;
	float full_theta;
	float value_scale;
	float attention_scale;
	float epsilon;
	uint32_t dense_layers;
	uint32_t dense_inter;
	uint32_t experts;
	uint32_t local_experts;
	uint32_t top_k;
	uint32_t moe_inter;
	uint32_t page_slots;
} MimoConfig;

static inline bool MimoFullLayer(const MimoConfig *g, uint32_t layer) { return layer < g->layers && g->full_pattern[layer] == '0'; }
static inline uint32_t MimoRankHeads(const MimoConfig *g) { return g->heads / g->tp_degree; }
static inline uint32_t MimoQuery(const MimoConfig *g) { return g->heads * g->head_dim; }
static inline uint32_t MimoSlidingKey(const MimoConfig *g) { return g->sliding_kv_heads * g->head_dim; }
static inline uint32_t MimoSlidingVal(const MimoConfig *g) { return g->sliding_kv_heads * g->value_dim; }
static inline uint32_t MimoSlidingFused(const MimoConfig *g) { return MimoQuery(g) + MimoSlidingKey(g) + MimoSlidingVal(g); }
static inline uint32_t MimoFullKey(const MimoConfig *g) { return g->full_kv_heads * g->head_dim; }
static inline uint32_t MimoFullVal(const MimoConfig *g) { return g->full_kv_heads * g->value_dim; }
static inline uint32_t MimoFullFused(const MimoConfig *g) { return MimoQuery(g) + MimoFullKey(g) + MimoFullVal(g); }
static inline uint32_t MimoMaxFused(const MimoConfig *g) { return MimoSlidingFused(g) > MimoFullFused(g) ? MimoSlidingFused(g) : MimoFullFused(g); }
static inline uint32_t MimoRankWidth(const MimoConfig *g) { return MimoRankHeads(g) * g->value_dim; }
static inline uint32_t MimoSlidingLayers(const MimoConfig *g) { return g->layers - g->full_layers; }
static inline uint32_t MimoDenseRows(const MimoConfig *g) { return g->dense_inter / g->tp_degree; }
static inline uint32_t MimoSlidingSlotBytes(const MimoConfig *g) { return g->sliding_kv_heads * (g->head_dim + g->value_dim) * 2u; }
static inline uint32_t MimoFullSlotBytes(const MimoConfig *g) { return g->full_kv_heads * (g->head_dim + g->value_dim) * 2u; }

typedef struct MimoScaled
{
	const uint8_t *weight;
	const void *scale;
} MimoScaled;

typedef struct MimoLayer
{
	const uint16_t *input_norm;
	const uint16_t *post_attn_norm;
	MimoScaled qkv;
	const uint16_t *out;
	const float *sinks;
	MimoScaled ffn_gate_up;
	MimoScaled ffn_down;
	const uint16_t *router;
	const float *router_bias;
	MimoScaled moe_w1;
	MimoScaled moe_w3;
	MimoScaled moe_w2;
	uint32_t full;
	uint32_t kv_index;
} MimoLayer;

typedef struct MimoState
{
	CudaStagePackStateC pack;
	uint32_t expert_first;
	uint64_t record_stride;
	MimoLayer layers[MM_MAX_LAYERS];
	uint16_t *normed;
	uint16_t *partial;
	uint16_t *attn_local;
	uint16_t *attn_gathered;
	uint16_t *query;
	float *send;
	float *received;
	uint16_t *merged;
	uint16_t *gate_up;
	uint16_t *intermediate;
	float *sliding_inv_freq;
	float *full_inv_freq;
	float *router_logits;
	uint32_t *route_expert;
	uint32_t *route_global;
	float *route_weight;
	uint32_t *group_row_offset;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	uint16_t *expert_gate;
	uint16_t *expert_up;
	uint16_t *expert_act;
	uint16_t *expert_out;
	LmKvShardView sliding_views[MM_MAX_LAYERS];
	LmKvShardView full_views[MM_MAX_LAYERS];
} MimoState;

typedef struct MimoFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
} MimoFrame;

static inline CudaStageState *MimoBase(MimoState *s) { return (CudaStageState *)&s->pack; }
static inline const CudaStageState *MimoBaseC(const MimoState *s) { return (const CudaStageState *)&s->pack; }
static inline const MimoConfig *MimoCfg(const MimoState *s) { return (const MimoConfig *)MimoBaseC(s)->spec->cfg; }
static inline uint32_t MimoRowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline uint32_t MimoMxfp4SharedBytes(uint32_t max_m_tiles, uint32_t stages, uint32_t groups)
{
	return stages * (max_m_tiles * 16u) * 256u + stages * 128u * 64u + (groups + 1u) * (uint32_t)sizeof(uint32_t);
}

static inline int32_t MimoFp8(const MimoScaled *weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const LmScaleTensor scale = LmScaleTensorBuild(weight->scale, LM_SCALE_ENCODING_F32, 1u, output_dimension, input_dimension, 1u, MM_FP8_GROUP);
	if ( CudaStagePrefillUnified(step) || (MimoRowExact(step) == 0u && rows > 8u) )
	{
		const int32_t status = LmStreamGemmDenseC(LM_FMT_FP8, weight->weight, scale, source, destination, (float *)0, rows, input_dimension,
			output_dimension, 0u, 0u, step->multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	return LmDenseRowsC(LM_FMT_FP8, weight->weight, scale, source, destination, (float *)0, rows, input_dimension, output_dimension, MimoRowExact(step),
		step->multiprocessors, stream);
}

static inline int32_t MimoBf16(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( CudaStagePrefillUnified(step) || (MimoRowExact(step) == 0u && (rows > 16u || (destination_f32 == 0 && rows > 8u && output_dimension >= 4096u))) )
	{
		const int32_t status = LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows,
			input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	return LmDenseRowsC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
		MimoRowExact(step), step->multiprocessors, stream);
}

static inline int32_t MimoExpertProjection(const MimoConfig *g, const LmLocalExpertRoutes *routes, const MimoScaled *weight, const uint16_t *activation,
	uint16_t *output, uint32_t down, uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const LmScaleTensor scale = LmWeightCodecScaleTensorC(SPARK_WEIGHT_CODEC_MXFP4_E2M1, weight->scale, g->local_experts, output_dimension, input_dimension);
	const uint32_t row_exact = (MimoRowExact(step) != 0u || CudaStagePrefillUnified(step)) ? 1u : 0u;
	return down != 0u
		? LmLocalExpertsDownC(LM_FMT_MXFP4, routes, weight->weight, scale, activation, output, input_dimension, output_dimension, stream, row_exact)
		: LmLocalExpertsUpC(LM_FMT_MXFP4, routes, weight->weight, scale, activation, output, input_dimension, output_dimension, stream, row_exact);
}

static inline SparkStatus MimoAttention(MimoState *state, const MimoFrame *frame, const MimoLayer *layer, bool full)
{
	const MimoConfig *g = MimoCfg(state);
	const CudaStageState *base = MimoBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t kvh = full ? g->full_kv_heads : g->sliding_kv_heads;
	const uint32_t fused = full ? MimoFullFused(g) : MimoSlidingFused(g);
	const uint32_t local_v = fused / (g->tp_degree * 8u);
	const uint32_t q_v = MimoQuery(g) >> 3u;
	const uint32_t k_v = (full ? MimoFullKey(g) : MimoSlidingKey(g)) >> 3u;
	const uint32_t slot_bytes = full ? MimoFullSlotBytes(g) : MimoSlidingSlotBytes(g);
	const uint32_t page_bytes = slot_bytes * g->page_slots;
	const uint32_t warps = MM_THREADS / LM_WARP_LANES;
	const uint32_t tasks = g->heads + 2u * kvh;
	const uint32_t rows = step->rows, degree = base->tp_degree, local_rows = fused / degree;
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(g->heads, g->value_dim, degree) * sizeof(float) + g->hidden * sizeof(uint16_t) - 1u) /
		(g->hidden * sizeof(uint16_t));
	const uint64_t stride = units * g->hidden * sizeof(uint16_t) / sizeof(float);
	const LmKvShardView *view = full ? &state->full_views[layer->kv_index] : &state->sliding_views[layer->kv_index];
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > state->record_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( MimoFp8(&layer->qkv, state->normed, state->attn_local, rows, g->hidden, local_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, local_rows, state->attn_local, state->attn_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	const bool prefill_unified = CudaStagePrefillUnified(step);
	const uint32_t rank_heads = g->heads / degree;
	const uint32_t group = g->heads / kvh;
	const bool uniform_kvh = (degree == 1u) || ((g->heads % degree) == 0u && ((group % rank_heads) == 0u || (rank_heads % group) == 0u));
	const uint32_t q_first = base->tp_rank * rank_heads;
	const uint32_t kv_first = q_first / group;
	const uint32_t kv_last = (q_first + rank_heads - 1u) / group;
	const uint32_t local_kvh = kv_last - kv_first + 1u;
	const uint32_t total_ctx = step->gather_context;
	const uint32_t old_ctx = total_ctx > rows ? total_ctx - rows : 0u;
	const uint32_t window = full ? 0u : g->window;
	const uint32_t raw_win_begin = (window != 0u && old_ctx + 1u > window) ? (old_ctx + 1u - window) : 0u;
	const uint32_t win_begin = raw_win_begin & ~63u;
	const uint32_t prior_keys = old_ctx > win_begin ? old_ctx - win_begin : 0u;
	const uint32_t grain = view->shard.grain;
	const uint32_t b0 = win_begin / grain;
	const uint32_t b1 = (old_ctx + grain - 1u) / grain;
	const uint32_t max_peer_keys = prior_keys != 0u ? (((b1 - b0 + degree - 1u) / degree) * grain) : 0u;
	const uint64_t unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t);
	const uint64_t slot_elems = (uint64_t)(g->head_dim + g->value_dim);
	const uint64_t peer_bytes = (uint64_t)max_peer_keys * local_kvh * slot_elems * sizeof(uint16_t);
	const uint32_t a2a_units = (degree > 1u && prior_keys != 0u) ? (uint32_t)((peer_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
	const uint64_t prior_bytes = (uint64_t)local_kvh * prior_keys * slot_elems * sizeof(uint16_t);
	const uint64_t buf_cap_bytes = (uint64_t)degree * state->record_stride * sizeof(float);
	const uint64_t q_local_elems = (uint64_t)rows * rank_heads * g->head_dim;
	const uint64_t kv_cur_elems = (uint64_t)local_kvh * rows * slot_elems;
	const uint64_t q_cap_elems = (uint64_t)base->max_rows * MimoQuery(g);
	const bool use_local_prefill = prefill_unified && uniform_kvh && total_ctx >= rows &&
		(g->head_dim % 64u) == 0u && g->value_dim == 128u &&
		q_local_elems + kv_cur_elems <= q_cap_elems &&
		(uint64_t)degree * a2a_stride_bytes <= buf_cap_bytes && prior_bytes <= buf_cap_bytes;
	if ( use_local_prefill )
	{
		const uint32_t local_tasks = rank_heads + 2u * kvh;
		const uint32_t prep_blocks = rows >= 128u ? 2u : (local_tasks + warps - 1u) / warps;
		uint16_t *kv_cur = state->query + q_local_elems;
		uint16_t *kv_prior = (uint16_t *)state->send;
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( Mimo26Skl2_mimo_attn_prep_store_local_256(prep_blocks, rows, 1u, 0u, 1u, stream,
			state->attn_gathered, step->positions, step->positions, step->sequence_of_row,
			full ? state->full_inv_freq : state->sliding_inv_freq, view, state->query, kv_cur, rows, rank_heads, kvh,
			local_v, q_v, k_v, slot_bytes, g->value_scale, q_first, kv_first, local_kvh) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( prior_keys != 0u )
		{
			if ( degree > 1u )
			{
				const uint32_t pack_blocks = (max_peer_keys + warps - 1u) / warps;
				if ( Mimo26Skl2_mimo_prior_kv_pack_256(pack_blocks, degree, 1u, 0u, 1u, stream,
					view, step->sequence_of_row, win_begin, old_ctx, b0, max_peer_keys, k_v, slot_bytes,
					rank_heads, group, local_kvh, a2a_stride_bytes, (uint8_t *)state->send) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->send, state->received);
				if ( status != SPARK_STATUS_OK )
					return status;
				if ( Mimo26Skl2_mimo_prior_kv_unpack_256(pack_blocks, degree, 1u, 0u, 1u, stream,
					view->shard.degree, view->shard.grain, (const uint8_t *)state->received, a2a_stride_bytes, win_begin, old_ctx, b0,
					max_peer_keys, prior_keys, local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
			{
				const uint32_t direct_blocks = (prior_keys + warps - 1u) / warps;
				if ( Mimo26Skl2_mimo_prior_kv_direct_256(direct_blocks, local_kvh, 1u, 0u, 1u, stream,
					view, step->sequence_of_row, win_begin, prior_keys, k_v, slot_bytes, kv_first, local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		const uint32_t gy = (rows + 63u) / 64u;
		const SparkGpuError err = full
			? Mimo26Skl2_mimo_local_prefill_attn_128(rank_heads, gy, 1u, 0u, 1u, stream, state->query, kv_prior, kv_cur, step->positions, (const float *)0, rows, rank_heads, q_first, group, kv_first, win_begin, prior_keys, window, g->attention_scale, state->merged)
			: Mimo26Skl2_mimo_local_prefill_attn_sinks_128(rank_heads, gy, 1u, 0u, 1u, stream, state->query, kv_prior, kv_cur, step->positions, layer->sinks, rows, rank_heads, q_first, group, kv_first, win_begin, prior_keys, window, g->attention_scale, state->merged);
		if ( err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const uint32_t prep_blocks = rows >= 32u ? 2u : (rows >= 8u ? 4u : (tasks + warps - 1u) / warps);
		if ( Mimo26Skl2_mimo_attn_prep_store_256(prep_blocks, rows, 1u, 0u, 1u, stream,
			state->attn_gathered, step->positions, step->tree != 0u ? step->slots : step->positions, step->sequence_of_row,
			full ? state->full_inv_freq : state->sliding_inv_freq, view, state->query, rows, g->heads, kvh,
			local_v, q_v, k_v, slot_bytes, g->value_scale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		bool fast_gqa = false;
		if ( !full && g->head_dim == 192u && g->value_dim == 128u && (g->heads % kvh) == 0u && (g->heads % g->tp_degree) == 0u &&
			(group == 8u || group == 16u) && degree == g->tp_degree )
		{
			SparkGpuError err;
			if ( step->tree != 0u )
				err = group == 8u
					? Mimo26Skl2_mimo_gqa_decode_g8_tree_256(rows, kvh, 1u, 0u, 1u, stream, view, state->query, step->sequence_of_row, step->context_length, step->positions, g->attention_scale, state->send, stride, rows, window, kvh, g->heads, rank_heads, slot_bytes, step->fork_positions, step->slot_offsets)
					: Mimo26Skl2_mimo_gqa_decode_g16_tree_512(rows, kvh, 1u, 0u, 1u, stream, view, state->query, step->sequence_of_row, step->context_length, step->positions, g->attention_scale, state->send, stride, rows, window, kvh, g->heads, rank_heads, slot_bytes, step->fork_positions, step->slot_offsets);
			else
				err = group == 8u
					? Mimo26Skl2_mimo_gqa_decode_g8_256(rows, kvh, 1u, 0u, 1u, stream, view, state->query, step->sequence_of_row, step->context_length, step->positions, g->attention_scale, state->send, stride, rows, window, kvh, g->heads, rank_heads, slot_bytes)
					: Mimo26Skl2_mimo_gqa_decode_g16_512(rows, kvh, 1u, 0u, 1u, stream, view, state->query, step->sequence_of_row, step->context_length, step->positions, g->attention_scale, state->send, stride, rows, window, kvh, g->heads, rank_heads, slot_bytes);
			if ( err != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			fast_gqa = true;
		}
		if ( !fast_gqa &&
			LmGqaShardPartialLaunchC(g->page_slots, page_bytes, slot_bytes, kvh, g->head_dim, g->value_dim, LmKvShardToAnyView(*view),
				state->query, g->heads, step->sequence_of_row, step->context_length, step->positions, g->attention_scale, state->send, stride,
				rows, stream, (const uint32_t *)0, 0u, 1u, window, step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
				step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
		if ( status != SPARK_STATUS_OK )
			return status;
		const uint32_t rh = MimoRankHeads(g);
		if ( g->tp_degree > 1u && (g->heads % g->tp_degree) == 0u && (rh == 4u || rh == 8u) && g->value_dim == 128u )
		{
			const SparkGpuError err = rh == 4u
				? Mimo26Skl2_mimo_gqa_shard_merge_h4_128(rows, 1u, 1u, 0u, 1u, stream, state->received, stride, degree, base->tp_rank, state->merged, full ? (const float *)0 : layer->sinks)
				: Mimo26Skl2_mimo_gqa_shard_merge_h8_256(rows, 1u, 1u, 0u, 1u, stream, state->received, stride, degree, base->tp_rank, state->merged, full ? (const float *)0 : layer->sinks);
			if ( err != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmGqaShardMergeLaunchC(g->value_dim, state->received, stride, degree, g->heads, base->tp_rank, state->merged, rows, stream,
				full ? (const float *)0 : layer->sinks) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( MimoBf16(layer->out, state->merged, state->partial, (float *)0, rows, MimoRankWidth(g), g->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t MimoMxfp4Launch(const MimoConfig *g, uint32_t max_m_tiles, uint32_t stages, bool fused_gate_up,
	const uint8_t *w1, const uint8_t *s1, const uint8_t *w3, const uint8_t *s3, const uint16_t *activation, uint16_t *output,
	const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t routes, uint32_t input_dim, uint32_t output_dim,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	const uint32_t tile_m = max_m_tiles * 16u;
	const uint32_t tile_n = fused_gate_up ? 64u : 128u;
	const uint32_t shared = MimoMxfp4SharedBytes(max_m_tiles, stages, g->local_experts);
	const uint32_t sms = multiprocessors != 0u ? multiprocessors : 48u;
	uint32_t blocks = shared <= 49152u ? sms * 2u : sms;
	const uint64_t tile_bound = ((uint64_t)routes / tile_m + g->local_experts) * ((output_dim + tile_n - 1u) / tile_n);
	if ( tile_bound < blocks )
		blocks = (uint32_t)tile_bound;
	SparkGpuError err;
	if ( max_m_tiles == 1u )
		err = fused_gate_up
			? Mimo26Skl2_mimo_mxfp4_experts_m1_w13_256(blocks, 1u, 1u, shared, 1u, stream, w1, s1, w3, s3, activation, output, group_row_offset, route_source_token, g->local_experts, input_dim, output_dim)
			: Mimo26Skl2_mimo_mxfp4_experts_m1_w2_256(blocks, 1u, 1u, shared, 1u, stream, w1, s1, w3, s3, activation, output, group_row_offset, route_source_token, g->local_experts, input_dim, output_dim);
	else
		err = fused_gate_up
			? Mimo26Skl2_mimo_mxfp4_experts_m4_w13_256(blocks, 1u, 1u, shared, 1u, stream, w1, s1, w3, s3, activation, output, group_row_offset, route_source_token, g->local_experts, input_dim, output_dim)
			: Mimo26Skl2_mimo_mxfp4_experts_m4_w2_256(blocks, 1u, 1u, shared, 1u, stream, w1, s1, w3, s3, activation, output, group_row_offset, route_source_token, g->local_experts, input_dim, output_dim);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t MimoMxfp4Pair(const MimoConfig *g, const MimoState *state, const MimoLayer *layer, const uint16_t *normed,
	uint32_t max_m_tiles, uint32_t routes, uint32_t sms, SparkGpuStream stream)
{
	const int32_t st = MimoMxfp4Launch(g, max_m_tiles, 2u, true, layer->moe_w1.weight, (const uint8_t *)layer->moe_w1.scale, layer->moe_w3.weight,
		(const uint8_t *)layer->moe_w3.scale, normed, state->expert_act, state->group_row_offset, state->route_source_token, routes,
		g->hidden, g->moe_inter, sms, stream);
	return st == LM_LAUNCH_OK ? MimoMxfp4Launch(g, max_m_tiles, 2u, false, layer->moe_w2.weight, (const uint8_t *)layer->moe_w2.scale,
		(const uint8_t *)0, (const uint8_t *)0, state->expert_act, state->expert_out, state->group_row_offset, (const uint32_t *)0,
		routes, g->moe_inter, g->hidden, sms, stream) : st;
}

static inline SparkStatus MimoDense(MimoState *state, const MimoFrame *frame, const MimoLayer *layer)
{
	const MimoConfig *g = MimoCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, dense_rows = MimoDenseRows(g);
	if ( MimoFp8(&layer->ffn_gate_up, state->normed, state->gate_up, rows, g->hidden, 2u * dense_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Mimo26Skl2_mimo_dense_silu_mul_256(LmVecBlocksC(dense_rows, MM_THREADS), rows, 1u, 0u, 1u, stream,
		state->gate_up, state->intermediate, dense_rows) != SPARK_GPU_SUCCESS ||
		MimoFp8(&layer->ffn_down, state->intermediate, state->partial, rows, dense_rows, g->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoExpertRows(MimoState *state, const MimoLayer *layer, const SparkStageRunnerStep *step, uint32_t first, uint32_t rows, SparkGpuStream stream)
{
	const MimoConfig *g = MimoCfg(state);
	const uint32_t routes = rows * g->top_k, exact = MimoRowExact(step);
	const uint16_t *normed = state->normed + (uint64_t)first * g->hidden;
	uint16_t *partial_out = state->partial + (uint64_t)first * g->hidden;
	if ( MimoBf16(layer->router, normed, (uint16_t *)0, state->router_logits, rows, g->hidden, g->experts, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, g->top_k, g->local_experts + 1u);
	const uint32_t n_up = (g->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (g->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( routes <= 32u )
	{
		const SparkGpuError err = g->experts <= 256u
			? Mimo26Skl2_mimo_sigmoid_route_small_e256_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, state->expert_first, g->local_experts, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row, state->route_source_token, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down)
			: Mimo26Skl2_mimo_sigmoid_route_small_e384_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, state->expert_first, g->local_experts, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row, state->route_source_token, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down);
		if ( err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t warps = MM_THREADS / LM_WARP_LANES;
		const uint32_t gx = (rows + warps - 1u) / warps;
		const SparkGpuError terr = g->experts <= 256u
			? Mimo26Skl2_mimo_sigmoid_topk_local_e256_256(gx, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, state->expert_first, g->local_experts, step->route_fault, state->route_expert, state->route_weight)
			: Mimo26Skl2_mimo_sigmoid_topk_local_e384_256(gx, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, state->expert_first, g->local_experts, step->route_fault, state->route_expert, state->route_weight);
		if ( terr != SPARK_GPU_SUCCESS ||
			Mimo26Skl2_mimo_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, routes, g->top_k, g->local_experts,
				state->group_row_offset, state->route_packed_row, state->route_source_token, state->route_global, tile_m, n_up,
				state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const bool prefill_unified = CudaStagePrefillUnified(step);
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * g->local_experts + g->experts - 1u) / g->experts);
	if ( !prefill_unified && (exact != 0u || rows <= 64u || expected_local <= 4u * g->local_experts) )
	{
		const uint32_t sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
		const uint32_t persistent_blocks = sms * 4u;
		if ( Mimo26Skl2_mimo_moe_fast_w1w3_silu_128(persistent_blocks, 1u, 1u, 0u, 1u, stream,
			layer->moe_w1.weight, (const uint8_t *)layer->moe_w1.scale, layer->moe_w3.weight, (const uint8_t *)layer->moe_w3.scale,
			normed, state->route_source_token, state->group_row_offset, state->expert_act, rows, g->hidden, g->moe_inter, g->local_experts) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( rows == 1u )
		{
			if ( Mimo26Skl2_mimo_moe_small_w2_finalize_128((g->hidden + 15u) / 16u, 1u, 1u, 0u, 1u, stream,
				layer->moe_w2.weight, (const uint8_t *)layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert,
				state->route_weight, partial_out, g->moe_inter, g->hidden, g->local_experts, g->top_k) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( Mimo26Skl2_mimo_moe_fast_w2_128(persistent_blocks, 1u, 1u, 0u, 1u, stream,
				layer->moe_w2.weight, (const uint8_t *)layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out,
				g->moe_inter, g->hidden, g->local_experts) != SPARK_GPU_SUCCESS ||
			Mimo26Skl2_mimo_moe_weighted_finalize_256(LmVecBlocksC(g->hidden, MM_THREADS), rows, 1u, 0u, 1u, stream,
				state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, partial_out, g->top_k,
				g->local_experts, g->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	if ( (g->hidden % 512u) == 0u && (g->moe_inter % 512u) == 0u && exact == 0u && (prefill_unified || rows >= 32u) )
	{
		const uint32_t mean_rows = (expected_local + g->local_experts - 1u) / g->local_experts;
		const int32_t st_dn = MimoMxfp4Pair(g, state, layer, normed, mean_rows > 40u ? 4u : 1u, routes, step->multiprocessors, stream);
		if ( st_dn != LM_LAUNCH_OK ||
			Mimo26Skl2_mimo_moe_weighted_finalize_256(LmVecBlocksC(g->hidden, MM_THREADS), rows, 1u, 0u, 1u, stream,
				state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, partial_out, g->top_k,
				g->local_experts, g->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	const LmLocalExpertRoutes expert_routes = {
		state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down,
		rows, routes, g->top_k, g->local_experts, step->multiprocessors
	};
	if ( MimoExpertProjection(g, &expert_routes, &layer->moe_w1, normed, state->expert_gate, 0u, g->hidden, g->moe_inter, step, stream) != LM_LAUNCH_OK ||
		MimoExpertProjection(g, &expert_routes, &layer->moe_w3, normed, state->expert_up, 0u, g->hidden, g->moe_inter, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Mimo26Skl2_mimo_moe_silu_packed_256(LmVecBlocksC(g->moe_inter, MM_THREADS), routes, 1u, 0u, 1u, stream,
		state->expert_gate, state->expert_up, state->group_row_offset, g->local_experts, state->expert_act, g->moe_inter) != SPARK_GPU_SUCCESS ||
		MimoExpertProjection(g, &expert_routes, &layer->moe_w2, state->expert_act, state->expert_out, 1u, g->moe_inter, g->hidden, step, stream) != LM_LAUNCH_OK ||
		Mimo26Skl2_mimo_moe_weighted_finalize_256(LmVecBlocksC(g->hidden, MM_THREADS), rows, 1u, 0u, 1u, stream,
		state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, partial_out, g->top_k, g->local_experts, g->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoAddRmsNorm(MimoState *state, const MimoFrame *frame, const uint16_t *weight)
{
	const MimoConfig *g = MimoCfg(state);
	if ( Mimo26Skl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream,
		frame->step->hidden_bf16, state->partial, weight, frame->step->hidden_bf16, state->normed, g->hidden, g->hidden, g->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoAddResidual(MimoState *state, const MimoFrame *frame)
{
	const MimoConfig *g = MimoCfg(state);
	const uint64_t n = (uint64_t)frame->step->rows * g->hidden;
	if ( Mimo26Skl2_add_elements_pdl_exact_bf16x8(LmVecBlocksC(n, MM_THREADS), 1u, 1u, 0u, 1u, frame->stream,
		frame->step->hidden_bf16, state->partial, n) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	MimoState *state = (MimoState *)model;
	MimoFrame *frame = (MimoFrame *)frame_void;
	const CudaStageState *base = MimoBaseC(state);
	const MimoConfig *g = MimoCfg(state);
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	frame->step = step;
	frame->stream = (SparkGpuStream)queue;
	if ( Mimo26Skl2_bf16_rmsnorm_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, frame->stream,
		step->hidden_bf16, state->layers[0].input_norm, state->normed, g->hidden, g->hidden, g->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	MimoState *state = (MimoState *)model;
	const MimoFrame *frame = (const MimoFrame *)frame_void;
	const MimoConfig *g = MimoCfg(state);
	const MimoLayer *layer = &state->layers[index];
	(void)queue;
	SparkStatus status = MimoAttention(state, frame, layer, MimoFullLayer(g, index));
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(MimoBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
		status = MimoAddRmsNorm(state, frame, layer->post_attn_norm);
	if ( status == SPARK_STATUS_OK )
		status = index < g->dense_layers ? MimoDense(state, frame, layer) : MimoExpertRows(state, layer, frame->step, 0u, frame->step->rows, frame->stream);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(MimoBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
		status = index + 1u < g->layers ? MimoAddRmsNorm(state, frame, state->layers[index + 1u].input_norm) : MimoAddResidual(state, frame);
	if ( status == SPARK_STATUS_OK )
		CudaStageLayerDone(MimoBaseC(state), index);
	return status;
}

static inline SparkStatus MimoStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	(void)model; (void)frame_void; (void)queue;
	return status;
}

static inline SparkStatus MimoStep(void *model, const SparkStageRunnerStep *step, void *stream)
{
	const MimoConfig *g = MimoCfg((const MimoState *)model);
	MimoFrame frame;
	SparkStatus status = MimoStepBegin(model, step, &frame, stream);
	for ( uint32_t index = 0u; index < g->layers && status == SPARK_STATUS_OK; ++index )
		status = MimoStepLayer(model, &frame, index, stream);
	return status;
}

static inline SparkStatus MimoKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	MimoState *state = (MimoState *)model;
	const CudaStageState *base = MimoBaseC(state);
	const MimoConfig *g = MimoCfg(state);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const SparkStatus status = CudaStageKeepRowsCheck(base, step, kept);
	if ( status != SPARK_STATUS_OK || step->tree == 0u )
		return status;
	const uint32_t s_slot = MimoSlidingSlotBytes(g), f_slot = MimoFullSlotBytes(g);
	CudaStageKeepMoveViewsC(g->page_slots, s_slot * g->page_slots, s_slot, base, state->sliding_views, MimoSlidingLayers(g),
		MimoSlidingKey(g) + MimoSlidingVal(g), step->rows, step, kept, stream, true);
	CudaStageKeepMoveViewsC(g->page_slots, f_slot * g->page_slots, f_slot, base, state->full_views, g->full_layers,
		MimoFullKey(g) + MimoFullVal(g), step->rows, step, kept, stream, true);
	return CudaStageLaunched();
}

static inline uint64_t MimoPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	MimoState *state = (MimoState *)model;
	CudaStageState *st = MimoBase(state);
	const MimoConfig *g = MimoCfg(state);
	const uint64_t rows = st->max_rows, width = rows * g->hidden * sizeof(uint16_t), routes = rows * g->top_k;
	const uint64_t groups = g->local_experts + 2u, dense_rows = MimoDenseRows(g);
	const CudaStageSlice plan[] =
	{
		{ (void **)&state->normed, width },
		{ (void **)&state->partial, width },
		{ (void **)&state->attn_local, rows * (MimoMaxFused(g) / st->tp_degree) * sizeof(uint16_t) },
		{ (void **)&state->attn_gathered, rows * MimoMaxFused(g) * sizeof(uint16_t) },
		{ (void **)&state->query, rows * MimoQuery(g) * sizeof(uint16_t) },
		{ (void **)&state->send, (uint64_t)st->tp_degree * state->record_stride * sizeof(float) },
		{ (void **)&state->received, (uint64_t)st->tp_degree * state->record_stride * sizeof(float) },
		{ (void **)&state->merged, rows * MimoRankWidth(g) * sizeof(uint16_t) },
		{ (void **)&state->gate_up, rows * 2u * dense_rows * sizeof(uint16_t) },
		{ (void **)&state->intermediate, rows * dense_rows * sizeof(uint16_t) },
		{ (void **)&state->sliding_inv_freq, lane == 0u ? (g->rope_dim / 2u) * sizeof(float) : 0u },
		{ (void **)&state->full_inv_freq, lane == 0u ? (g->rope_dim / 2u) * sizeof(float) : 0u },
		{ (void **)&state->router_logits, rows * g->experts * sizeof(float) },
		{ (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) },
		{ (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&state->expert_gate, routes * g->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_up, routes * g->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_act, routes * g->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_out, routes * g->hidden * sizeof(uint16_t) },
		{ (void **)&st->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus MimoShapeFn(void *model)
{
	MimoState *state = (MimoState *)model;
	const CudaStageState *st = MimoBaseC(state);
	const MimoConfig *g = MimoCfg(state);
	state->record_stride = CudaStageRecordStride(st->max_rows, LmGqaShardRecordFloats(g->heads, g->value_dim, st->tp_degree), g->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t MimoAccepts(const SparkStageRunnerConfiguration *configuration)
{
	return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus MimoPrepare(void *model, const SparkStageRunnerConfiguration *configuration)
{
	const MimoConfig *g = MimoCfg((const MimoState *)model);
	uint32_t pattern_full = 0u;
	(void)configuration;
	for ( uint32_t index = 0u; index < g->layers; ++index )
		pattern_full += MimoFullLayer(g, index) ? 1u : 0u;
	if ( pattern_full != g->full_layers || !MimoFullLayer(g, 0u) )
	{
		fprintf(stderr, "%s: the layer pattern has %u full layers, the geometry declares %u\n", g->tag, pattern_full, g->full_layers);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoConfigCheck(void *model, const SparkStageRunnerConfiguration *configuration)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	const uint32_t expected_first = configuration->tp_rank * g->local_experts;
	const CudaStagePackCheck checks[] =
	{
		{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", g->hidden }, { "layers", g->layers },
		{ "full_layers", g->full_layers }, { "vocab_rows", g->vocab / configuration->tp_degree }, { "ffn_rows", MimoDenseRows(g) },
		{ "sliding_window", g->window }, { "experts", g->experts }, { "local_experts", g->local_experts }, { "expert_first", expected_first },
		{ "top_k", g->top_k }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(g->tag, &state->pack.pack, checks);
	if ( status == SPARK_STATUS_OK )
		state->expert_first = expected_first;
	return status;
}

static inline SparkStatus MimoHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	geometry->tree_verify = 1u;
	return CudaStageHeadCheckC(g->tag, &state->pack.pack, MimoBaseC(state)->tp_degree, g->vocab, g->hidden, geometry, false, false, true);
}

static inline void MimoAddExperts(const MimoConfig *g, CudaStageTensors *tensors, const char *name, MimoScaled *field, uint32_t rows, uint32_t columns)
{
	CudaStageTensorsAdd(tensors, name, "mxfp4_e2m1", SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, (uint64_t)g->local_experts * rows, columns),
		(const void **)&field->weight, g->local_experts);
	CudaStageTensorsAddScaled(tensors, name, ".scale", "e8m0", SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, g->local_experts, rows, columns),
		(const void **)&field->scale, g->local_experts);
}

static inline SparkStatus MimoLayerTensors(void *model, uint32_t index, CudaStageTensors *tensors)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	MimoLayer *layer = &state->layers[index];
	const uint32_t full = MimoFullLayer(g, index) ? 1u : 0u;
	const uint32_t qkv_rows = (full != 0u ? MimoFullFused(g) : MimoSlidingFused(g)) / g->tp_degree;
	const uint32_t dense_rows = MimoDenseRows(g);
	CudaStageTensorsAdd(tensors, "input_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->input_norm, 0u);
	CudaStageTensorsAdd(tensors, "post_attn_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->post_attn_norm, 0u);
	CudaStageTensorsAddFp8Block(tensors, "attn_qkv", qkv_rows, g->hidden, MM_FP8_GROUP, (const void **)&layer->qkv.weight, (const void **)&layer->qkv.scale, qkv_rows);
	CudaStageTensorsAdd(tensors, "attn_out", "bf16", (uint64_t)g->hidden * MimoRankWidth(g) * sizeof(uint16_t), (const void **)&layer->out, g->hidden);
	if ( full == 0u )
		CudaStageTensorsAdd(tensors, "sinks", "f32", (uint64_t)g->heads * sizeof(float), (const void **)&layer->sinks, g->heads);
	else
	{
		char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry entry;
		snprintf(key, sizeof(key), "layers.%u.sinks", index);
		if ( SparkNamedPackEntryLoad(&state->pack.pack, key, &entry) == SPARK_STATUS_OK )
		{
			fprintf(stderr, "%s: layer %u is a full-attention layer in the model but the pack gives it sinks\n", g->tag, index);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
	}
	if ( index < g->dense_layers )
	{
		CudaStageTensorsAddFp8Block(tensors, "ffn_gate_up", 2u * dense_rows, g->hidden, MM_FP8_GROUP, (const void **)&layer->ffn_gate_up.weight, (const void **)&layer->ffn_gate_up.scale, 2u * dense_rows);
		CudaStageTensorsAddFp8Block(tensors, "ffn_down", g->hidden, dense_rows, MM_FP8_GROUP, (const void **)&layer->ffn_down.weight, (const void **)&layer->ffn_down.scale, g->hidden);
	}
	else
	{
		CudaStageTensorsAdd(tensors, "router", "bf16", (uint64_t)g->experts * g->hidden * sizeof(uint16_t), (const void **)&layer->router, g->experts);
		CudaStageTensorsAdd(tensors, "router_bias", "f32", (uint64_t)g->experts * sizeof(float), (const void **)&layer->router_bias, g->experts);
		MimoAddExperts(g, tensors, "moe_w1", &layer->moe_w1, g->moe_inter, g->hidden);
		MimoAddExperts(g, tensors, "moe_w3", &layer->moe_w3, g->moe_inter, g->hidden);
		MimoAddExperts(g, tensors, "moe_w2", &layer->moe_w2, g->hidden, g->moe_inter);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoBindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus MimoArrange(void *model)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t index = 0u; index < g->layers; ++index )
	{
		MimoLayer *layer = &state->layers[index];
		layer->full = MimoFullLayer(g, index) ? 1u : 0u;
		layer->kv_index = layer->full != 0u ? full++ : sliding++;
	}
	if ( full != g->full_layers || sliding != MimoSlidingLayers(g) )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoUpload(void *model)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	const uint32_t half = g->rope_dim / 2u;
	float inv_freq[2][MM_MAX_ROPE_HALF];
	if ( half > MM_MAX_ROPE_HALF )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t pair = 0u; pair < half; ++pair )
	{
		const float exponent = (float)(2u * pair) / (float)g->rope_dim;
		inv_freq[0][pair] = 1.0f / (float)pow((double)g->sliding_theta, (double)exponent);
		inv_freq[1][pair] = 1.0f / (float)pow((double)g->full_theta, (double)exponent);
	}
	if ( SparkGpuMemcpy(state->sliding_inv_freq, inv_freq[0], (size_t)half * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->full_inv_freq, inv_freq[1], (size_t)half * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t MimoReportFields(const void *model, CudaStageReportField *fields)
{
	const MimoState *state = (const MimoState *)model;
	const CudaStageState *st = MimoBaseC(state);
	const CudaStageReportField report[] =
	{
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows }, { "expert_first", state->expert_first },
		{ "record_stride", state->record_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void MimoLaneSharedCopy(void *to_void, const void *from_void)
{
	MimoState *to = (MimoState *)to_void;
	const MimoState *from = (const MimoState *)from_void;
	to->sliding_inv_freq = from->sliding_inv_freq;
	to->full_inv_freq = from->full_inv_freq;
	MimoBase(to)->kv_error = MimoBaseC(from)->kv_error;
}

static inline void MimoInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const MimoConfig *cfg)
{
	const uint32_t s_slot = MimoSlidingSlotBytes(cfg), f_slot = MimoFullSlotBytes(cfg);
	kv[0] = (CudaStageKvViewDesc){ 0u, MimoSlidingLayers(cfg), 0u, cfg->page_slots, s_slot * cfg->page_slots, s_slot, 0u, offsetof(MimoState, sliding_views), 0 };
	kv[1] = (CudaStageKvViewDesc){ 1u, cfg->full_layers, 0u, cfg->page_slots, f_slot * cfg->page_slots, f_slot, 0u, offsetof(MimoState, full_views), 0 };
	*spec = (SparkGpuStageSpec){
		cfg->tag, cfg->report_tag, cfg, cfg->tp_degree, cfg->hidden, cfg->vocab, cfg->layers, cfg->epsilon,
		MM_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(MimoState), SPARK_STATUS_UNSUPPORTED, kv, 2u,
		MimoAccepts, MimoPrepare, MimoConfigCheck, MimoShapeFn, MimoPlan, MimoHead, 0, MimoLayerTensors, 0, MimoBindRefusal,
		MimoArrange, MimoUpload, 0, 0, MimoReportFields, 0, 0, MimoLaneSharedCopy, 0, 0
	};
}

#define MIMO_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, OPEN_FN) \
	static SparkStatus OPEN_FN(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom) { \
		static CudaStageKvViewDesc kv[2]; \
		static SparkGpuStageSpec spec; \
		MimoInitSpec(kv, &spec, &(CFG)); \
		return SparkGpuStageOpen(&spec, req, model, geom); \
	} \
	static const SparkStageRunnerModelInterface PREFIX##_iface = { \
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, TAG_STR, NAME_STR, "official", OPEN_FN, SparkGpuStageDenseManifest, \
		SparkGpuStageBind, SparkGpuStageClose, MimoStep, SparkGpuStageUnsupportedSideband, SparkGpuStageAttachKv, \
		SparkGpuStageRecurrentCopy, SparkGpuStageResetSlot, SparkGpuStageProbeBuffers, SparkGpuStageReport, \
		0, SparkGpuStageLane, MimoKeepRows, 0, 0, 0, 0, MimoStepBegin, 0, MimoStepLayer, 0, MimoStepEnd, (uint32_t)sizeof(MimoFrame), 0u, 0 \
	}
