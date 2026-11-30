#pragma once

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/gemm.cuh"
#include "runtime/launch.h"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/hc.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/project_chain.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_motif_family.h"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_motif_embedded.h"

#define MO_HIDDEN SPARK_MOTIF_MODEL_HIDDEN_DIMENSION
#define MO_LAYERS SPARK_MOTIF_MODEL_LAYER_COUNT
#define MO_VOCAB SPARK_MOTIF_MODEL_VOCABULARY_SIZE
#define MO_EPS SPARK_MOTIF_MODEL_RMS_NORM_EPSILON
#define MO_GROUPS SPARK_MOTIF_MODEL_NOISE_HEAD_COUNT
#define MO_GROUP SPARK_MOTIF_MODEL_HEAD_GROUP_SIZE
#define MO_SIGNAL (MO_GROUP - 1u)
#define MO_HEAD SPARK_MOTIF_MODEL_HEAD_DIMENSION
#define MO_ROPE SPARK_MOTIF_MODEL_ROPE_DIMENSION
#define MO_NOPE SPARK_MOTIF_MODEL_NOPE_DIMENSION
#define MO_VALUE SPARK_MOTIF_MODEL_VALUE_DIMENSION
#define MO_QA SPARK_MOTIF_MODEL_QUERY_LORA_RANK
#define MO_LATENT SPARK_MOTIF_MODEL_KV_LORA_RANK
#define MO_SLOT SPARK_MOTIF_MODEL_LATENT_ROW_DIMENSION
#define MO_WINDOW SPARK_MOTIF_MODEL_WINDOW_TOKENS
#define MO_EXPERTS SPARK_MOTIF_MODEL_MOE_EXPERT_COUNT
#define MO_TOP_K SPARK_MOTIF_MODEL_MOE_TOP_K
#define MO_EXPERT_INTER SPARK_MOTIF_MODEL_MOE_EXPERT_INTERMEDIATE
#define MO_DENSE_INTER SPARK_MOTIF_MODEL_DENSE_INTERMEDIATE
#define MO_THREADS 256u
#define MO_RECORD LM_LATENT_SHARD_RECORD_FLOATS(MO_LATENT)
#define MO_PREFILL_Q_TILE 16u
#define MO_PREFILL_KV_TILE 32u
#define MO_KV_SLOT_BYTES SPARK_MOTIF_MODEL_LATENT_ROW_BYTES
#define MO_KV_PAGE_SLOTS SPARK_MOTIF_MODEL_KV_PAGE_SLOTS
#define MO_KV_PAGE_BYTES (MO_KV_SLOT_BYTES * MO_KV_PAGE_SLOTS)
#define MO_TP_DEGREE 16u
#define MO_LOCAL_GROUPS (MO_GROUPS / MO_TP_DEGREE)
#define MO_LOCAL_HEADS (MO_LOCAL_GROUPS * MO_GROUP)
#define MO_LOCAL_SIGNAL (MO_LOCAL_GROUPS * MO_SIGNAL)
#define MO_LOCAL_EXPERTS (MO_EXPERTS / MO_TP_DEGREE)
#define MO_TAG "sparkpipe_motif3"
#define MO_REPORT_TAG "MOTIF3-STATE"

static inline uint32_t MotifLocalPrefillSharedBytes(void)
{
	return 2u * MO_PREFILL_KV_TILE * MO_SLOT * 2u
		+ 2u * MO_PREFILL_Q_TILE * (MO_PREFILL_KV_TILE + 8u) * 4u
		+ MO_PREFILL_Q_TILE * (MO_PREFILL_KV_TILE + 8u) * 2u
		+ 2u * MO_PREFILL_Q_TILE * 4u;
}

static inline SparkGpuError MotifLaunchPriorKvDirect(LmKvShardView kv_view, const uint32_t *sequence_of_row, uint32_t win_begin,
	uint32_t prior_keys, uint16_t *kv_prior, SparkGpuStream stream)
{
	return MotifSkl2_motif_prior_kv_direct_128(prior_keys, 1u, 1u, 0u, 1u, stream, &kv_view, sequence_of_row, win_begin, prior_keys, kv_prior);
}

static inline SparkGpuError MotifLaunchPriorKvPack(LmKvShardView kv_view, const uint32_t *sequence_of_row, uint32_t win_begin,
	uint32_t old_ctx, uint32_t b0, uint32_t max_peer_keys, uint16_t *send_slots, SparkGpuStream stream)
{
	return MotifSkl2_motif_prior_kv_pack_128(max_peer_keys, 1u, 1u, 0u, 1u, stream, &kv_view, sequence_of_row, win_begin, old_ctx, b0, max_peer_keys, send_slots);
}

static inline SparkGpuError MotifLaunchPriorKvUnpack(SparkKvShard shard, const uint8_t *gathered_bytes, uint64_t ag_stride_bytes,
	uint32_t win_begin, uint32_t old_ctx, uint32_t b0, uint32_t max_peer_keys, uint16_t *kv_prior, SparkGpuStream stream)
{
	return MotifSkl2_motif_prior_kv_unpack_128(max_peer_keys, shard.degree, 1u, 0u, 1u, stream,
		shard.degree, shard.grain, gathered_bytes, ag_stride_bytes, win_begin, old_ctx, b0, max_peer_keys, kv_prior);
}

typedef struct MotifLayer
{
	const float *attn_norm, *ffn_norm;
	const float *hc_attn_fn, *hc_attn_scale, *hc_attn_base, *hc_ffn_fn, *hc_ffn_scale, *hc_ffn_base;
	const uint16_t *q_a, *kv_a, *lambda, *q_b, *gate, *out, *uk, *uv;
	const float *q_norm, *kv_norm;
	const uint16_t *ffn_gate_up, *ffn_down, *router, *moe_w13, *moe_w2, *shared_gate_up, *shared_down;
	const float *ffn_poly, *expert_bias, *moe_poly, *shared_poly;
	uint32_t window, owner;
} MotifLayer;

typedef struct MotifState
{
	CudaStagePackStateC pack;
	uint32_t expert_first, collective_capacity;
	uint64_t steps, prefill_rows;
	MotifLayer layers[MO_LAYERS];
	uint16_t *streams, *snapshot, *collapsed, *normed, *q_c, *q, *q_latent, *query, *gathered, *slot, *merged, *values, *lambda, *gate, *diff, *partial;
	float *hc_mixes, *hc_pre, *hc_post, *hc_comb, *partials, *received, *router_logits, *route_weight, *full_inv_freq;
	uint32_t *windows, *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	uint32_t *param_of_row;
	uint16_t *expert_gate_up, *expert_act, *expert_out, *mlp_gate_up, *mlp_act, *shared_out;
	LmKvShardView views[MO_LAYERS];
} MotifState;

typedef struct MotifFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const MotifLayer *layer;
	uint32_t index;
} MotifFrame;

static inline CudaStageState *MotifBase(MotifState *s) { return (CudaStageState *)&s->pack; }
static inline const CudaStageState *MotifBaseC(const MotifState *s) { return (const CudaStageState *)&s->pack; }
static inline uint32_t MotifQuerySequences(uint32_t rows) { return (uint32_t)(((uint64_t)rows * MO_LOCAL_HEADS * MO_SLOT + MO_HIDDEN - 1u) / MO_HIDDEN); }
static inline uint32_t MotifRecordSequences(uint32_t rows) { return (uint32_t)(((uint64_t)rows * MO_LOCAL_HEADS * MO_RECORD * 2u + MO_HIDDEN - 1u) / MO_HIDDEN); }

static inline SparkStatus MotifCheck(int32_t status, const char *site, uint32_t layer)
{
	if ( status == LM_LAUNCH_OK && SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS )
		return SPARK_STATUS_OK;
	fprintf(stderr, "%s: %s failed at layer %u status=%d cuda=%s\n", MO_TAG, site, layer, (int)status, SparkGpuGetErrorString(SparkGpuPeekAtLastError()));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static inline int32_t MotifLinearOut(const uint16_t *weight, const uint16_t *source, uint16_t *dst_bf16, float *dst_f32, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( CudaStagePrefillUnified(step) )
		return LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, dst_bf16, dst_f32, rows, input_dimension, output_dimension,
			0u, 0u, step->multiprocessors, stream);
	return LmDenseRowsC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, dst_bf16, dst_f32, rows, input_dimension, output_dimension,
		step->commit == 0u ? 1u : 0u, step->multiprocessors, stream);
}

static inline int32_t MotifLinear(const uint16_t *weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	return MotifLinearOut(weight, source, destination, (float *)0, rows, input_dimension, output_dimension, step, stream);
}

static inline int32_t MotifLinearFloat(const uint16_t *weight, const uint16_t *source, float *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	return MotifLinearOut(weight, source, (uint16_t *)0, destination, rows, input_dimension, output_dimension, step, stream);
}

static inline SparkStatus MotifBegin(MotifState *state, const SparkStageRunnerStep *step, void *stream, MotifFrame *frame)
{
	const CudaStageState *base = MotifBaseC(state);
	if ( base->kv_attached == 0u || step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
	{
		fprintf(stderr, "%s: step refused rows=%u sequences=%u kv_attached=%u\n", MO_TAG, step->rows, step->sequences, base->kv_attached);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK )
		return status;
	frame->step = step;
	frame->stream = (SparkGpuStream)stream;
	frame->layer = 0;
	frame->index = 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifHyperBegin(MotifState *state, MotifFrame *frame)
{
	if ( MotifSkl2_hc_expand_streams_256(((MO_HIDDEN >> 3u) + MO_THREADS - 1u) / MO_THREADS, frame->step->rows, 1u, 0u, 1u, frame->stream,
		frame->step->hidden_bf16, state->streams, (uint32_t)SPARK_MOTIF_MODEL_HC_STREAMS, (uint32_t)MO_HIDDEN, frame->step->rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MotifHyperNorm(MotifState *state, MotifFrame *frame, uint32_t layer, uint32_t part)
{
	const MotifLayer *w = frame->layer;
	const uint32_t rows = frame->step->rows;
	const bool attention = part == MOTIF_ATTENTION_PART;
	const float *fn = attention ? w->hc_attn_fn : w->hc_ffn_fn;
	const float *scale = attention ? w->hc_attn_scale : w->hc_ffn_scale;
	const float *base = attention ? w->hc_attn_base : w->hc_ffn_base;
	const float *nw = attention ? w->attn_norm : w->ffn_norm;
	float *partials = (float *)state->snapshot;
	const uint32_t row_tiles = rows >= 16u ? 6u : (rows >= 8u ? 4u : (rows >= 4u ? 2u : rows));
	if ( MotifSkl2_g5n_hc_multi_dot24_plain(8u, row_tiles, 1u, 0u, 1u, frame->stream,
		state->streams, (const uint16_t *)0, (const float *)0, (const float *)0, (uint16_t *)0, fn, partials, rows) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "hc dot", layer);
	if ( MotifSkl2_motif_hc_finish_norm_256(rows, 1u, 1u, 0u, 1u, frame->stream,
		partials, state->streams, scale, base, state->hc_post, state->hc_comb, nw, state->normed, rows) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "hc finish norm", layer);
	return MotifCheck(LM_LAUNCH_OK, "hc finish norm", layer);
}

static inline SparkGpuError MotifAttend(MotifState *state, const SparkStageRunnerStep *step, uint32_t layer, bool window, uint64_t query_stride,
	uint64_t record_stride, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, degree = MotifBaseC(state)->tp_degree, total_heads = degree * MO_LOCAL_HEADS;
	const float scale = window ? SPARK_MOTIF_MODEL_WINDOW_SOFTMAX_SCALE : SPARK_MOTIF_MODEL_FULL_SOFTMAX_SCALE;
	const uint32_t *selected = window ? state->windows : (const uint32_t *)0;
	const uint32_t selected_count = window ? MO_WINDOW : 0u;
	const LmKvAnyView any_view = LmKvShardToAnyView(state->views[layer]);
	if ( rows > LM_SKINNY_ROWS_WIDE && step->commit != 0u )
	{
		if ( !window && step->sequences == 1u && (total_heads % (LM_LATENT_SHARD_QUERIES / 2u)) == 0u )
			return LmLatentShardPrefillRowsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE, 2u,
				any_view, state->gathered, query_stride, MO_LOCAL_HEADS, total_heads, step->sequence_of_row, step->context_length,
				step->positions, scale, state->partials, record_stride, rows, 1u, 0u, stream, LmLatentShardDenseC(MO_LOCAL_HEADS, 0, 0));
		if ( (total_heads % LM_LATENT_SHARD_QUERIES) == 0u || total_heads < LM_LATENT_SHARD_QUERIES )
			return LmLatentShardAttendHeadsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE,
				any_view, state->gathered, query_stride, MO_LOCAL_HEADS, total_heads, step->sequence_of_row, step->context_length,
				step->positions, selected, selected_count, selected_count, scale, state->partials, record_stride, MO_LOCAL_HEADS, 1u, rows,
				stream, 0, 0, 4u, 0, 0);
		const uint32_t max_ranks = (LM_LATENT_SHARD_QUERIES - 1u) / MO_LOCAL_HEADS;
		if ( max_ranks != 0u )
		{
			for ( uint32_t rank_first = 0u; rank_first < degree; rank_first += max_ranks )
			{
				const uint32_t chunk = degree - rank_first < max_ranks ? degree - rank_first : max_ranks;
				const SparkGpuError error = LmLatentShardAttendHeadsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE,
					any_view, state->gathered + (uint64_t)rank_first * query_stride, query_stride, MO_LOCAL_HEADS, chunk * MO_LOCAL_HEADS,
					step->sequence_of_row, step->context_length, step->positions, selected, selected_count, selected_count, scale,
					state->partials + (uint64_t)rank_first * record_stride, record_stride, MO_LOCAL_HEADS, 1u, rows, stream, 0, 0, 4u, 0, 0);
				if ( error != SPARK_GPU_SUCCESS )
					return error;
			}
			return SPARK_GPU_SUCCESS;
		}
	}
	return LmLatentShardPartialHeadsLaunchC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, MO_LATENT, MO_ROPE,
		any_view, state->gathered, query_stride, MO_LOCAL_HEADS, MO_LOCAL_HEADS * state->views[layer].shard.degree,
		step->sequence_of_row, step->context_length, step->positions, selected, selected_count, selected_count, scale,
		state->partials, record_stride, MO_LOCAL_HEADS, 1u, rows, stream, 0, 0, 4u,
		step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
		step->tree != 0u ? step->slot_offsets : (const uint32_t *)0);
}

static inline SparkStatus MotifAttention(MotifState *state, MotifFrame *frame, uint32_t layer, bool window)
{
	const MotifLayer *w = frame->layer;
	const SparkStageRunnerStep *step = frame->step;
	const CudaStageState *base = MotifBaseC(state);
	const uint32_t rows = step->rows, degree = base->tp_degree;
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_unified = CudaStagePrefillUnified(step);
	SparkGpuStream stream = frame->stream;
	const float *inv_freq = window ? (const float *)0 : state->full_inv_freq;
	const float theta = window ? SPARK_MOTIF_MODEL_WINDOW_ROPE_THETA : SPARK_MOTIF_MODEL_ROPE_THETA;
	const uint64_t query_stride = (uint64_t)MotifQuerySequences(rows) * MO_HIDDEN;
	const uint64_t record_stride = (uint64_t)MotifRecordSequences(rows) * MO_HIDDEN / 2u;
	SparkStatus status = SPARK_STATUS_OK;
	CudaStageRowState(base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	bool fused_in = false;
	if ( !prefill_unified && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		const LmSkinnyDenseTarget targets[3] =
		{
			{ w->q_a, state->q_c, (float *)0, MO_QA, MO_QA, 0u, LmScaleTensorNone() },
			{ w->lambda, state->lambda, (float *)0, MO_GROUPS * MO_SIGNAL, MO_GROUPS * MO_SIGNAL, 0u, LmScaleTensorNone() },
			{ w->kv_a, state->slot, (float *)0, MO_SLOT, MO_SLOT, 0u, LmScaleTensorNone() }
		};
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, targets, 3u, state->normed, rows, MO_HIDDEN, stream, exact, 0u, 0u, 0, 0, 0, 0u) == LM_LAUNCH_OK )
			fused_in = true;
	}
	if ( !fused_in )
	{
		status = MotifCheck(MotifLinear(w->q_a, state->normed, state->q_c, rows, MO_HIDDEN, MO_QA, step, stream), "q_a", layer);
		if ( status == SPARK_STATUS_OK )
			status = MotifCheck(MotifLinear(w->lambda, state->normed, state->lambda, rows, MO_HIDDEN, MO_GROUPS * MO_SIGNAL, step, stream), "lambda", layer);
		if ( status == SPARK_STATUS_OK )
			status = MotifCheck(MotifLinear(w->kv_a, state->normed, state->slot, rows, MO_HIDDEN, MO_SLOT, step, stream), "kv_a", layer);
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( MotifSkl2_motif_rms_norm_vec_128(rows, 1u, 1u, 0u, 1u, stream, state->q_c, w->q_norm, rows, (uint32_t)MO_QA, (float)MO_EPS) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "q norm", layer);
	status = MotifCheck(LM_LAUNCH_OK, "q norm", layer);
	if ( status != SPARK_STATUS_OK )
		return status;
	bool fused_q = false;
	if ( !prefill_unified && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		const LmSkinnyDenseTarget targets[2] =
		{
			{ w->q_b, state->q, (float *)0, MO_LOCAL_HEADS * MO_HEAD, MO_LOCAL_HEADS * MO_HEAD, 0u, LmScaleTensorNone() },
			{ w->gate, state->gate, (float *)0, MO_LOCAL_SIGNAL * MO_VALUE, MO_LOCAL_SIGNAL * MO_VALUE, 0u, LmScaleTensorNone() }
		};
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, targets, 2u, state->q_c, rows, MO_QA, stream, exact, 0u, 0u, 0, 0, 0, 0u) == LM_LAUNCH_OK )
			fused_q = true;
	}
	if ( !fused_q )
	{
		status = MotifCheck(MotifLinear(w->q_b, state->q_c, state->q, rows, MO_QA, MO_LOCAL_HEADS * MO_HEAD, step, stream), "q_b", layer);
		if ( status == SPARK_STATUS_OK )
			status = MotifCheck(MotifLinear(w->gate, state->q_c, state->gate, rows, MO_QA, MO_LOCAL_SIGNAL * MO_VALUE, step, stream), "gate", layer);
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	const float log2_theta = log2f(theta);
	if ( MotifSkl2_motif_kv_norm_rope_store_128(rows, 1u, 1u, 0u, 1u, stream, state->slot, w->kv_norm, step->positions,
		step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, inv_freq, log2_theta, &state->views[layer], rows) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "kv store", layer);
	if ( LmPerHeadProjectChainLaunchC(MO_NOPE, MO_LATENT, MO_HEAD, 0u, MO_SLOT, state->q, w->uk, state->query, MO_LOCAL_HEADS, rows, stream,
			exact, prefill_unified ? 1u : 0u) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "query absorb", layer);
	if ( MotifSkl2_motif_query_rope_store_32(rows, MO_LOCAL_HEADS, 1u, 0u, 1u, stream, state->q, step->positions, inv_freq, log2_theta,
		state->query, (uint32_t)MO_LOCAL_HEADS, rows) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "query rope", layer);
	status = MotifCheck(LM_LAUNCH_OK, "kv store", layer);
	CudaStageRowState(base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t total_ctx = step->gather_context;
	const uint32_t old_ctx = total_ctx > rows ? total_ctx - rows : 0u;
	const uint32_t win_len = window ? MO_WINDOW : 0u;
	const uint32_t raw_win_begin = (win_len != 0u && old_ctx + 1u > win_len) ? (old_ctx + 1u - win_len) : 0u;
	const uint32_t win_begin = raw_win_begin & ~(MO_PREFILL_KV_TILE - 1u);
	const uint32_t prior_keys = old_ctx > win_begin ? old_ctx - win_begin : 0u;
	const uint32_t grain = state->views[layer].shard.grain;
	const uint32_t b0 = win_begin / grain;
	const uint32_t b1 = (old_ctx + grain - 1u) / grain;
	const uint32_t max_peer_keys = prior_keys != 0u ? (((b1 - b0 + degree - 1u) / degree) * grain) : 0u;
	const uint64_t slot_bytes = (uint64_t)MO_SLOT * sizeof(uint16_t);
	const uint64_t unit_bytes = (uint64_t)MO_HIDDEN * sizeof(uint16_t);
	const uint32_t ag_units = (degree > 1u && prior_keys != 0u) ? (uint32_t)(((uint64_t)max_peer_keys * slot_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t ag_stride_bytes = (uint64_t)ag_units * unit_bytes;
	const uint64_t prior_bytes = (uint64_t)prior_keys * slot_bytes;
	const uint64_t buf_cap_bytes = (uint64_t)degree * MotifRecordSequences(base->max_rows) * unit_bytes;
	const bool use_local_prefill = prefill_unified && total_ctx >= rows &&
		(state->collective_capacity == 0u || ag_units <= state->collective_capacity) &&
		(uint64_t)degree * ag_stride_bytes <= buf_cap_bytes && prior_bytes <= buf_cap_bytes;
	if ( use_local_prefill )
	{
		uint16_t *kv_prior = (uint16_t *)state->partials;
		if ( prior_keys != 0u )
		{
			if ( degree > 1u )
			{
				if ( MotifLaunchPriorKvPack(state->views[layer], step->sequence_of_row, win_begin, old_ctx, b0, max_peer_keys, kv_prior, stream) != SPARK_GPU_SUCCESS )
					return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "prior kv pack", layer);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, ag_units, 0u, state->partials, state->received);
				if ( status != SPARK_STATUS_OK )
					return status;
				if ( MotifLaunchPriorKvUnpack(state->views[layer].shard, (const uint8_t *)state->received, ag_stride_bytes, win_begin, old_ctx, b0, max_peer_keys, kv_prior, stream) != SPARK_GPU_SUCCESS )
					return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "prior kv unpack", layer);
			}
			else if ( MotifLaunchPriorKvDirect(state->views[layer], step->sequence_of_row, win_begin, prior_keys, kv_prior, stream) != SPARK_GPU_SUCCESS )
				return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "prior kv direct", layer);
		}
		const float scale = window ? SPARK_MOTIF_MODEL_WINDOW_SOFTMAX_SCALE : SPARK_MOTIF_MODEL_FULL_SOFTMAX_SCALE;
		if ( MotifSkl2_motif_mla_local_prefill_256(MO_LOCAL_HEADS, (rows + MO_PREFILL_Q_TILE - 1u) / MO_PREFILL_Q_TILE, 1u,
			MotifLocalPrefillSharedBytes(), 1u, stream, state->query, kv_prior, state->slot, step->positions, rows, (uint32_t)MO_LOCAL_HEADS, win_begin, prior_keys,
			win_len, scale, state->merged) != SPARK_GPU_SUCCESS )
			return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "local prefill attn", layer);
	}
	else
	{
		if ( window && MotifSkl2_motif_window_list_256(rows, 1u, 1u, 0u, 1u, stream, step->positions, state->windows, rows) != SPARK_GPU_SUCCESS )
			return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "window list", layer);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, MotifQuerySequences(rows), 0u, state->query, state->gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( MotifAttend(state, step, layer, window, query_stride, record_stride, stream) != SPARK_GPU_SUCCESS )
			return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "attention partial", layer);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, MotifRecordSequences(rows), 0u, state->partials, state->received);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( LmLatentShardMergeLaunchC(MO_LATENT, state->received, record_stride, degree, MO_LOCAL_HEADS, state->merged, rows, stream, 0) != SPARK_GPU_SUCCESS )
			return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "attention merge", layer);
	}
	if ( LmPerHeadProjectChainLaunchC(MO_LATENT, MO_VALUE, MO_LATENT, 0u, MO_VALUE, state->merged, w->uv, state->values, MO_LOCAL_HEADS, rows, stream,
			exact, prefill_unified ? 1u : 0u) != SPARK_GPU_SUCCESS ||
		MotifSkl2_motif_diff_gate_64((MO_LOCAL_GROUPS * MO_SIGNAL * (MO_VALUE >> 3u) + 63u) / 64u, rows, 1u, 0u, 1u, stream,
			state->values, state->lambda + (uint64_t)base->tp_rank * MO_LOCAL_SIGNAL, (uint32_t)(MO_GROUPS * MO_SIGNAL), state->gate, state->diff,
			rows, (uint32_t)MO_LOCAL_GROUPS, (uint32_t)MO_SIGNAL, (uint32_t)MO_VALUE) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "attention out prep", layer);
	return MotifCheck(MotifLinear(w->out, state->diff, state->partial, rows, MO_LOCAL_SIGNAL * MO_VALUE, MO_HIDDEN, step, stream), "attention out", layer);
}

static inline SparkStatus MotifHyperPost(MotifState *state, MotifFrame *frame, uint32_t layer)
{
	if ( MotifSkl2_motif_hc_post_inplace_256(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream,
		state->partial, state->hc_post, state->hc_comb, state->streams, frame->step->rows) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "hc post", layer);
	return MotifCheck(LM_LAUNCH_OK, "hc post", layer);
}

static inline SparkStatus MotifOwnedMlp(MotifState *state, MotifFrame *frame, uint32_t layer, const uint16_t *gate_up, const uint16_t *down, const float *poly,
	uint32_t inter, uint16_t *output)
{
	const SparkStageRunnerStep *step = frame->step;
	const uint32_t rows = step->rows;
	SparkStatus status = MotifCheck(MotifLinear(gate_up, state->normed, state->mlp_gate_up, rows, MO_HIDDEN, 2u * inter, step, frame->stream), "mlp gate_up", layer);
	if ( status == SPARK_STATUS_OK && MotifSkl2_motif_polynorm_dense_256(rows, 1u, 1u, 0u, 1u, frame->stream,
			state->mlp_gate_up, poly, (const uint32_t *)0, (const uint32_t *)0, rows, state->mlp_act, inter,
			(float)SPARK_MOTIF_MODEL_HIDDEN_CLAMP, (float)SPARK_MOTIF_MODEL_POLYNORM_ROUTED_BIAS_CLAMP,
			(float)SPARK_MOTIF_MODEL_POLYNORM_OUTPUT_SCALE, (float)SPARK_MOTIF_MODEL_POLYNORM_EPSILON) != SPARK_GPU_SUCCESS )
		status = MotifCheck(LM_LAUNCH_ERR_LAUNCH, "mlp polynorm", layer);
	if ( status == SPARK_STATUS_OK )
		status = MotifCheck(MotifLinear(down, state->mlp_act, output, rows, inter, MO_HIDDEN, step, frame->stream), "mlp down", layer);
	return status;
}

static inline SparkStatus MotifDenseMlp(MotifState *state, MotifFrame *frame, uint32_t layer)
{
	const MotifLayer *w = frame->layer;
	SparkStatus status = SPARK_STATUS_OK;
	if ( w->owner != 0u )
		status = MotifOwnedMlp(state, frame, layer, w->ffn_gate_up, w->ffn_down, w->ffn_poly, MO_DENSE_INTER, state->partial);
	else if ( SparkGpuMemsetAsync(state->partial, 0, (uint64_t)frame->step->rows * MO_HIDDEN * sizeof(uint16_t), frame->stream) != SPARK_GPU_SUCCESS )
		status = MotifCheck(LM_LAUNCH_ERR_LAUNCH, "dense mlp clear", layer);
	CudaStageLayerDone(MotifBaseC(state), layer);
	return status;
}

static inline SparkStatus MotifRoutedMlp(MotifState *state, MotifFrame *frame, uint32_t layer)
{
	const MotifLayer *w = frame->layer;
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, sms = step->multiprocessors, routes = rows * MO_TOP_K;
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_unified = CudaStagePrefillUnified(step);
	SparkStatus status = MotifCheck(MotifLinearFloat(w->router, state->normed, state->router_logits, rows, MO_HIDDEN, MO_EXPERTS, step, stream), "router", layer);
	if ( status == SPARK_STATUS_OK && LmTopkGroupLimitedLaunchC(rows, MO_EXPERTS, 1u, 1u, MO_TOP_K, state->router_logits, w->expert_bias,
			state->route_expert, state->route_weight, SPARK_MOTIF_MODEL_MOE_ROUTED_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS )
		status = MotifCheck(LM_LAUNCH_ERR_LAUNCH, "router top-k", layer);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, MO_TOP_K, MO_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (2u * MO_EXPERT_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (MO_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( MotifSkl2_motif_route_prepare_256(1u, 1u, 1u, 0u, 1u, stream,
		state->route_expert, state->route_weight, state->route_global, routes, (uint32_t)MO_TOP_K, state->expert_first, (uint32_t)MO_LOCAL_EXPERTS,
		state->group_row_offset, state->route_packed_row, state->route_source_token, state->param_of_row,
		tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
		return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "route prepare", layer);
	const LmLocalExpertRoutes expert_routes = {
		state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down,
		rows, routes, MO_TOP_K, MO_LOCAL_EXPERTS, sms
	};
	if ( prefill_unified )
		status = MotifCheck(LmStreamGemmGroupedC(LM_FMT_BF16, w->moe_w13, LmScaleTensorNone(), state->normed, state->expert_gate_up,
			state->group_row_offset, state->route_source_token, MO_LOCAL_EXPERTS, routes, MO_HIDDEN, 2u * MO_EXPERT_INTER, sms, stream), "experts up", layer);
	else
		status = MotifCheck(LmLocalExpertsUpC(LM_FMT_BF16, &expert_routes, w->moe_w13, LmScaleTensorNone(), state->normed, state->expert_gate_up, MO_HIDDEN,
			2u * MO_EXPERT_INTER, stream, exact), "experts up", layer);
	if ( status == SPARK_STATUS_OK )
	{
		if ( MotifSkl2_motif_polynorm_active_256(routes, 1u, 1u, 0u, 1u, stream,
			state->expert_gate_up, w->moe_poly, state->param_of_row, state->group_row_offset, (uint32_t)MO_LOCAL_EXPERTS, state->expert_act,
			(uint32_t)MO_EXPERT_INTER, (float)SPARK_MOTIF_MODEL_HIDDEN_CLAMP, (float)SPARK_MOTIF_MODEL_POLYNORM_ROUTED_BIAS_CLAMP,
			(float)SPARK_MOTIF_MODEL_POLYNORM_OUTPUT_SCALE, (float)SPARK_MOTIF_MODEL_POLYNORM_EPSILON) != SPARK_GPU_SUCCESS )
			return MotifCheck(LM_LAUNCH_ERR_LAUNCH, "experts polynorm", layer);
		status = MotifCheck(LM_LAUNCH_OK, "experts polynorm", layer);
	}
	if ( status == SPARK_STATUS_OK )
	{
		if ( prefill_unified )
			status = MotifCheck(LmStreamGemmGroupedC(LM_FMT_BF16, w->moe_w2, LmScaleTensorNone(), state->expert_act, state->expert_out,
				state->group_row_offset, (const uint32_t *)0, MO_LOCAL_EXPERTS, routes, MO_EXPERT_INTER, MO_HIDDEN, sms, stream), "experts down", layer);
		else
			status = MotifCheck(LmLocalExpertsDownC(LM_FMT_BF16, &expert_routes, w->moe_w2, LmScaleTensorNone(), state->expert_act, state->expert_out,
				MO_EXPERT_INTER, MO_HIDDEN, stream, exact), "experts down", layer);
	}
	if ( status == SPARK_STATUS_OK && w->owner != 0u )
		status = MotifOwnedMlp(state, frame, layer, w->shared_gate_up, w->shared_down, w->shared_poly, MO_EXPERT_INTER, state->shared_out);
	if ( status == SPARK_STATUS_OK )
	{
		(void)LmMoeLocalWeightedFinalizeLaunch(state->expert_out, state->route_packed_row, state->route_expert, state->route_weight,
			w->owner != 0u ? state->shared_out : (const uint16_t *)0, state->partial, rows, MO_TOP_K, MO_LOCAL_EXPERTS, MO_HIDDEN, stream);
		status = MotifCheck(LM_LAUNCH_OK, "experts finalize", layer);
	}
	CudaStageLayerDone(MotifBaseC(state), layer);
	return status;
}

static inline SparkStatus MotifHyperEnd(MotifState *state, MotifFrame *frame)
{
	const uint32_t rows = frame->step->rows;
	if ( MotifSkl2_hc_streams_mean_256(rows, 1u, 1u, 0u, 1u, frame->stream, state->streams, frame->step->hidden_bf16, (uint32_t)MO_HIDDEN, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	state->steps++;
	if ( rows > frame->step->sequences )
		state->prefill_rows += rows;
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifRunLayer(MotifState *state, MotifFrame *frame, uint32_t layer)
{
	frame->layer = &state->layers[layer];
	frame->index = layer;
	SparkStatus status = MotifHyperNorm(state, frame, layer, MOTIF_ATTENTION_PART);
	if ( status == SPARK_STATUS_OK )
		status = MotifAttention(state, frame, layer, MOTIF_LAYER_IS_WINDOW(layer));
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(MotifBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
		status = MotifHyperPost(state, frame, layer);
	if ( status == SPARK_STATUS_OK )
		status = MotifHyperNorm(state, frame, layer, MOTIF_FFN_PART);
	if ( status == SPARK_STATUS_OK )
		status = MOTIF_LAYER_IS_ROUTED(layer) ? MotifRoutedMlp(state, frame, layer) : MotifDenseMlp(state, frame, layer);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(MotifBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
		status = MotifHyperPost(state, frame, layer);
	return status;
}

static inline SparkStatus MotifStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	MotifState *state = (MotifState *)model;
	MotifFrame *frame = (MotifFrame *)frame_void;
	SparkStatus status = MotifBegin(state, step, queue, frame);
	if ( status == SPARK_STATUS_OK )
		status = MotifHyperBegin(state, frame);
	return status;
}

static inline SparkStatus MotifStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	(void)queue;
	return MotifRunLayer((MotifState *)model, (MotifFrame *)frame_void, index);
}

static inline SparkStatus MotifStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	(void)queue;
	return status == SPARK_STATUS_OK ? MotifHyperEnd((MotifState *)model, (MotifFrame *)frame_void) : status;
}

static inline SparkStatus MotifStep(void *model, const SparkStageRunnerStep *step, void *stream)
{
	MotifFrame frame;
	SparkStatus status = MotifStepBegin(model, step, &frame, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( uint32_t index = 0u; index < MO_LAYERS && status == SPARK_STATUS_OK; ++index )
		status = MotifRunLayer((MotifState *)model, &frame, index);
	return MotifStepEnd(model, &frame, status, stream);
}

static inline SparkStatus MotifKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	MotifState *state = (MotifState *)model;
	const SparkStatus status = CudaStageKeepRowsCheck(MotifBaseC(state), step, kept);
	if ( status != SPARK_STATUS_OK || step->tree == 0u )
		return status;
	CudaStageKeepMoveViewsC(MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES,
		MotifBaseC(state), state->views, MO_LAYERS, MO_SLOT, step->rows, step, kept, (SparkGpuStream)stream_void, true);
	return CudaStageLaunched();
}

static inline uint64_t MotifPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	MotifState *state = (MotifState *)model;
	CudaStageState *st = MotifBase(state);
	const uint64_t rows = st->max_rows, routes = rows * MO_TOP_K, groups = MO_LOCAL_EXPERTS + 2u, degree = st->tp_degree, b = sizeof(uint16_t);
	const CudaStageSlice plan[] =
	{
		{ (void **)&state->streams, rows * SPARK_MOTIF_MODEL_HC_STREAMS * MO_HIDDEN * b },
		{ (void **)&state->snapshot, rows * SPARK_MOTIF_MODEL_HC_STREAMS * MO_HIDDEN * b },
		{ (void **)&state->collapsed, rows * MO_HIDDEN * b },
		{ (void **)&state->normed, rows * MO_HIDDEN * b },
		{ (void **)&state->hc_mixes, rows * SPARK_MOTIF_MODEL_HC_MIX_DIMENSION * sizeof(float) },
		{ (void **)&state->hc_pre, rows * SPARK_MOTIF_MODEL_HC_STREAMS * sizeof(float) },
		{ (void **)&state->hc_post, rows * SPARK_MOTIF_MODEL_HC_STREAMS * sizeof(float) },
		{ (void **)&state->hc_comb, rows * SPARK_MOTIF_MODEL_HC_STREAMS * SPARK_MOTIF_MODEL_HC_STREAMS * sizeof(float) },
		{ (void **)&state->q_c, rows * MO_QA * b },
		{ (void **)&state->q, rows * MO_LOCAL_HEADS * MO_HEAD * b },
		{ (void **)&state->q_latent, rows * MO_LOCAL_HEADS * MO_LATENT * b },
		{ (void **)&state->query, (uint64_t)MotifQuerySequences(st->max_rows) * MO_HIDDEN * b },
		{ (void **)&state->gathered, degree * MotifQuerySequences(st->max_rows) * MO_HIDDEN * b },
		{ (void **)&state->slot, rows * MO_SLOT * b },
		{ (void **)&state->windows, rows * MO_WINDOW * sizeof(uint32_t) },
		{ (void **)&state->partials, degree * MotifRecordSequences(st->max_rows) * MO_HIDDEN * b },
		{ (void **)&state->received, degree * MotifRecordSequences(st->max_rows) * MO_HIDDEN * b },
		{ (void **)&state->merged, rows * MO_LOCAL_HEADS * MO_LATENT * b },
		{ (void **)&state->values, rows * MO_LOCAL_HEADS * MO_VALUE * b },
		{ (void **)&state->lambda, rows * MO_GROUPS * MO_SIGNAL * b },
		{ (void **)&state->gate, rows * MO_LOCAL_SIGNAL * MO_VALUE * b },
		{ (void **)&state->diff, rows * MO_LOCAL_SIGNAL * MO_VALUE * b },
		{ (void **)&state->partial, rows * MO_HIDDEN * b },
		{ (void **)&state->router_logits, rows * MO_EXPERTS * sizeof(float) },
		{ (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) },
		{ (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&state->param_of_row, routes * sizeof(uint32_t) },
		{ (void **)&state->expert_gate_up, routes * 2u * MO_EXPERT_INTER * b },
		{ (void **)&state->expert_act, routes * MO_EXPERT_INTER * b },
		{ (void **)&state->expert_out, routes * MO_HIDDEN * b },
		{ (void **)&state->mlp_gate_up, rows * 2u * MO_DENSE_INTER * b },
		{ (void **)&state->mlp_act, rows * MO_DENSE_INTER * b },
		{ (void **)&state->shared_out, rows * MO_HIDDEN * b },
		{ (void **)&state->full_inv_freq, lane == 0u ? (MO_ROPE / 2u) * sizeof(float) : 0u },
		{ (void **)&st->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline uint32_t MotifAccepts(const SparkStageRunnerConfiguration *configuration)
{
	return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus MotifConfig(void *model, const SparkStageRunnerConfiguration *configuration)
{
	MotifState *state = (MotifState *)model;
	const CudaStageState *st = MotifBaseC(state);
	const uint32_t expected_first = configuration->tp_rank * MO_LOCAL_EXPERTS;
	const CudaStagePackCheck checks[] =
	{
		{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", MO_HIDDEN }, { "layers", MO_LAYERS },
		{ "vocab_rows", MO_VOCAB / configuration->tp_degree }, { "head_groups", MO_LOCAL_GROUPS }, { "head_group_first", configuration->tp_rank * MO_LOCAL_GROUPS },
		{ "experts", MO_EXPERTS }, { "local_experts", MO_LOCAL_EXPERTS }, { "expert_first", expected_first }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(MO_TAG, &state->pack.pack, checks);
	if ( status != SPARK_STATUS_OK )
		return status;
	state->expert_first = expected_first;
	state->collective_capacity = configuration->device_collective != 0 ? configuration->device_collective->max_active_sequence_count : 0u;
	if ( st->max_rows > state->collective_capacity || MotifQuerySequences(st->max_rows) > state->collective_capacity ||
		MotifRecordSequences(st->max_rows) > state->collective_capacity )
	{
		fprintf(stderr, "%s: %u rows need collectives of %u query and %u record sequences; the collective carries %u\n", MO_TAG, st->max_rows,
			MotifQuerySequences(st->max_rows), MotifRecordSequences(st->max_rows), state->collective_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	MotifState *state = (MotifState *)model;
	geometry->tree_verify = 1u;
	geometry->head_norm_round_first = 1u;
	return CudaStageHeadCheckC(MO_TAG, &state->pack.pack, MotifBaseC(state)->tp_degree, MO_VOCAB, MO_HIDDEN, geometry, false, false, false);
}

static inline SparkStatus MotifLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	MotifState *state = (MotifState *)model;
	const CudaStageState *st = MotifBaseC(state);
	const uint64_t h = MO_HIDDEN, b = sizeof(uint16_t), f = sizeof(float), mix = SPARK_MOTIF_MODEL_HC_MIX_DIMENSION * SPARK_MOTIF_MODEL_HC_STREAMS * h;
	MotifLayer *w = &state->layers[index];
	w->window = MOTIF_LAYER_IS_WINDOW(index) ? 1u : 0u;
	w->owner = index % st->tp_degree == st->tp_rank ? 1u : 0u;
	CudaStageTensorsAdd(t, "attn_norm", "f32", h * f, (const void **)&w->attn_norm, 0u);
	CudaStageTensorsAdd(t, "ffn_norm", "f32", h * f, (const void **)&w->ffn_norm, 0u);
	CudaStageTensorsAdd(t, "hc_attn_fn", "f32", mix * f, (const void **)&w->hc_attn_fn, 0u);
	CudaStageTensorsAdd(t, "hc_attn_scale", "f32", 3u * f, (const void **)&w->hc_attn_scale, 0u);
	CudaStageTensorsAdd(t, "hc_attn_base", "f32", SPARK_MOTIF_MODEL_HC_MIX_DIMENSION * f, (const void **)&w->hc_attn_base, 0u);
	CudaStageTensorsAdd(t, "hc_ffn_fn", "f32", mix * f, (const void **)&w->hc_ffn_fn, 0u);
	CudaStageTensorsAdd(t, "hc_ffn_scale", "f32", 3u * f, (const void **)&w->hc_ffn_scale, 0u);
	CudaStageTensorsAdd(t, "hc_ffn_base", "f32", SPARK_MOTIF_MODEL_HC_MIX_DIMENSION * f, (const void **)&w->hc_ffn_base, 0u);
	CudaStageTensorsAdd(t, "attn_q_a", "bf16", (uint64_t)MO_QA * h * b, (const void **)&w->q_a, 0u);
	CudaStageTensorsAdd(t, "attn_q_norm", "f32", (uint64_t)MO_QA * f, (const void **)&w->q_norm, 0u);
	CudaStageTensorsAdd(t, "attn_kv_a", "bf16", (uint64_t)MO_SLOT * h * b, (const void **)&w->kv_a, 0u);
	CudaStageTensorsAdd(t, "attn_kv_norm", "f32", (uint64_t)MO_LATENT * f, (const void **)&w->kv_norm, 0u);
	CudaStageTensorsAdd(t, "attn_lambda", "bf16", (uint64_t)MO_GROUPS * MO_SIGNAL * h * b, (const void **)&w->lambda, 0u);
	CudaStageTensorsAdd(t, "attn_q_b", "bf16", (uint64_t)MO_LOCAL_HEADS * MO_HEAD * MO_QA * b, (const void **)&w->q_b, 0u);
	CudaStageTensorsAdd(t, "attn_gate", "bf16", (uint64_t)MO_LOCAL_SIGNAL * MO_VALUE * MO_QA * b, (const void **)&w->gate, 0u);
	CudaStageTensorsAdd(t, "attn_out", "bf16", h * MO_LOCAL_SIGNAL * MO_VALUE * b, (const void **)&w->out, 0u);
	CudaStageTensorsAdd(t, "attn_uk", "bf16", (uint64_t)MO_LOCAL_HEADS * MO_LATENT * MO_NOPE * b, (const void **)&w->uk, 0u);
	CudaStageTensorsAdd(t, "attn_uv", "bf16", (uint64_t)MO_LOCAL_HEADS * MO_VALUE * MO_LATENT * b, (const void **)&w->uv, 0u);
	if ( !MOTIF_LAYER_IS_ROUTED(index) && w->owner != 0u )
	{
		CudaStageTensorsAdd(t, "ffn_gate_up", "bf16", 2ull * MO_DENSE_INTER * h * b, (const void **)&w->ffn_gate_up, 0u);
		CudaStageTensorsAdd(t, "ffn_down", "bf16", h * MO_DENSE_INTER * b, (const void **)&w->ffn_down, 0u);
		CudaStageTensorsAdd(t, "ffn_poly", "f32", 4u * f, (const void **)&w->ffn_poly, 0u);
	}
	if ( MOTIF_LAYER_IS_ROUTED(index) )
	{
		CudaStageTensorsAdd(t, "router_proj", "bf16", (uint64_t)MO_EXPERTS * h * b, (const void **)&w->router, 0u);
		CudaStageTensorsAdd(t, "expert_bias", "f32", (uint64_t)MO_EXPERTS * f, (const void **)&w->expert_bias, 0u);
		CudaStageTensorsAdd(t, "moe_w13", "bf16", (uint64_t)MO_LOCAL_EXPERTS * 2u * MO_EXPERT_INTER * h * b, (const void **)&w->moe_w13, 0u);
		CudaStageTensorsAdd(t, "moe_w2", "bf16", (uint64_t)MO_LOCAL_EXPERTS * h * MO_EXPERT_INTER * b, (const void **)&w->moe_w2, 0u);
		CudaStageTensorsAdd(t, "moe_poly", "f32", (uint64_t)MO_LOCAL_EXPERTS * 4u * f, (const void **)&w->moe_poly, 0u);
		if ( w->owner != 0u )
		{
			CudaStageTensorsAdd(t, "shared_gate_up", "bf16", 2ull * MO_EXPERT_INTER * h * b, (const void **)&w->shared_gate_up, 0u);
			CudaStageTensorsAdd(t, "shared_down", "bf16", h * MO_EXPERT_INTER * b, (const void **)&w->shared_down, 0u);
			CudaStageTensorsAdd(t, "shared_poly", "f32", 4u * f, (const void **)&w->shared_poly, 0u);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MotifUpload(void *model)
{
	MotifState *state = (MotifState *)model;
	float inv_freq[MO_ROPE / 2u];
	SparkRopeYarnRampTable(inv_freq, MO_ROPE, SPARK_MOTIF_MODEL_ROPE_THETA, SPARK_MOTIF_MODEL_YARN_FACTOR, SPARK_MOTIF_MODEL_YARN_BETA_FAST,
		SPARK_MOTIF_MODEL_YARN_BETA_SLOW, SPARK_MOTIF_MODEL_YARN_ORIGINAL_CONTEXT);
	if ( SparkGpuMemcpy(state->full_inv_freq, inv_freq, sizeof(inv_freq), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t MotifReportFields(const void *model, CudaStageReportField *fields)
{
	const MotifState *state = (const MotifState *)model;
	const CudaStageState *st = MotifBaseC(state);
	const CudaStageReportField report[] =
	{
		{ "arena_bytes", st->arena_bytes }, { "lane_bytes", st->lane_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "expert_first", state->expert_first }, { "steps", state->steps }, { "prefill_rows", state->prefill_rows }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void MotifLaneSharedCopy(void *to_void, const void *from_void)
{
	MotifState *to = (MotifState *)to_void;
	const MotifState *from = (const MotifState *)from_void;
	to->full_inv_freq = from->full_inv_freq;
	MotifBase(to)->kv_error = MotifBaseC(from)->kv_error;
}

static const CudaStageKvViewDesc kMotifKv[] =
{
	{ 0u, MO_LAYERS, 0u, MO_KV_PAGE_SLOTS, MO_KV_PAGE_BYTES, MO_KV_SLOT_BYTES, 0u, offsetof(MotifState, views), 0 }
};

static const SparkGpuStageSpec kMotifSpec =
{
	MO_TAG, MO_REPORT_TAG, 0, MO_TP_DEGREE, MO_HIDDEN, MO_VOCAB, MO_LAYERS, MO_EPS, 128u, 1u, 1u, (uint32_t)sizeof(MotifState),
	SPARK_STATUS_UNSUPPORTED, kMotifKv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kMotifKv),
	MotifAccepts, 0, MotifConfig, 0, MotifPlan, MotifHead, 0, MotifLayerTensors, 0, 0, 0, MotifUpload, 0, 0, MotifReportFields,
	0, 0, MotifLaneSharedCopy, 0, 0
};

static inline SparkStatus MotifOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kMotifSpec, request, model, geometry);
}
