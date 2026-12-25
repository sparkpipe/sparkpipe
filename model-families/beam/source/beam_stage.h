#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_beam_model.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/gqa_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_beam_embedded.h"

#define BEAM_TP BEAM_TP_DEGREE
#define BEAM_HIDDEN SPARK_BEAM_MODEL_HIDDEN
#define BEAM_LAYERS SPARK_BEAM_MODEL_LAYERS
#define BEAM_FULL_LAYERS SPARK_BEAM_MODEL_FULL_LAYERS
#define BEAM_SLIDING_LAYERS SPARK_BEAM_MODEL_SLIDING_LAYERS
#define BEAM_DENSE_LAYERS SPARK_BEAM_MODEL_DENSE_LAYERS
#define BEAM_VOCAB SPARK_BEAM_MODEL_VOCAB
#define BEAM_HEADS SPARK_BEAM_MODEL_HEADS
#define BEAM_KV_HEADS SPARK_BEAM_MODEL_KV_HEADS
#define BEAM_HEAD_DIM SPARK_BEAM_MODEL_HEAD_DIM
#define BEAM_Q_WIDTH SPARK_BEAM_MODEL_Q_WIDTH
#define BEAM_FUSED_QKV SPARK_BEAM_MODEL_FUSED_QKV
#define BEAM_WINDOW SPARK_BEAM_MODEL_WINDOW
#define BEAM_DENSE_INTER SPARK_BEAM_MODEL_DENSE_INTER
#define BEAM_MOE_INTER SPARK_BEAM_MODEL_MOE_INTER
#define BEAM_EXPERTS SPARK_BEAM_MODEL_EXPERTS
#define BEAM_TOP_K SPARK_BEAM_MODEL_TOP_K
#define BEAM_N_GROUP SPARK_BEAM_MODEL_N_GROUP
#define BEAM_TOPK_GROUP SPARK_BEAM_MODEL_TOPK_GROUP
#define BEAM_PAGE_SLOTS SPARK_BEAM_MODEL_PAGE_SLOTS
#define BEAM_KV_SLOT_BYTES SPARK_BEAM_MODEL_KV_SLOT_BYTES
#define BEAM_KV_PAGE_BYTES (BEAM_KV_SLOT_BYTES * BEAM_PAGE_SLOTS)
#define BEAM_FP8_BLOCK 128u
#define BEAM_PREFILL_MAX_SEQS 64u
#define BEAM_THREADS 256u
#define BEAM_PACK_ALIGNMENT SPARK_NAMED_PACK_ALIGNMENT
#define BEAM_EPS SPARK_BEAM_MODEL_RMS_EPS
#define BEAM_ROPE_THETA SPARK_BEAM_MODEL_ROPE_THETA
#define BEAM_ATTN_SCALE SPARK_BEAM_MODEL_ATTN_SCALE
#define BEAM_ROUTED_SCALE SPARK_BEAM_MODEL_ROUTED_SCALE
#define BEAM_LOGIT_SOFTCAP SPARK_BEAM_MODEL_LOGIT_SOFTCAP
#define BEAM_TAG "sparkpipe_beam"
#define BEAM_NAME "beam"
#define BEAM_REPORT_TAG "BEAM-STATE"

typedef struct BeamWeight { const void *weight, *scale; } BeamWeight;

typedef struct BeamLayer
{
	const float *input_norm, *post_attn_norm, *pre_ffn_norm, *post_ffn_norm;
	const float *q_norm, *k_norm, *gate_bias, *router, *router_bias;
	BeamWeight qkv, gate, out, ffn_gate_up, ffn_down, moe_w1, moe_w3, moe_w2;
	float h_scale_attn, r_scale_attn, h_scale_mlp, r_scale_mlp;
	uint32_t full, kv_index;
} BeamLayer;

typedef struct BeamPrefillPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[BEAM_PREFILL_MAX_SEQS], row_begin[BEAM_PREFILL_MAX_SEQS], row_len[BEAM_PREFILL_MAX_SEQS], old_ctx[BEAM_PREFILL_MAX_SEQS];
	uint32_t win_begin[BEAM_PREFILL_MAX_SEQS], b0[BEAM_PREFILL_MAX_SEQS], prior_off[BEAM_PREFILL_MAX_SEQS], prior_keys[BEAM_PREFILL_MAX_SEQS];
	uint32_t peer_off[BEAM_PREFILL_MAX_SEQS], peer_keys[BEAM_PREFILL_MAX_SEQS];
} BeamPrefillPlan;

typedef struct BeamScanAcc
{
	BeamPrefillPlan *plan;
	uint32_t window, grain, degree, max_rows, max_prior, max_peer;
} BeamScanAcc;

typedef struct BeamState
{
	CudaStagePackStateC pack;
	uint32_t is_fp8, local_heads, rank_width, local_qkv_rows, dense_rows, local_experts, expert_first, rope_uploaded;
	uint64_t record_stride, tap_stride;
	const float *head_norm;
	float rope_host[BEAM_HEAD_DIM];
	BeamLayer layers[BEAM_LAYERS];
	int16_t tap_output[BEAM_LAYERS];
	float *rope_turns, *send, *received, *router_logits, *route_weight, *packed_weight;
	uint16_t *normed, *partial, *attn_local, *attn_gathered, *gate_buf, *query, *kv_cur, *merged;
	uint16_t *dense_gate_up, *dense_inter, *expert_gate, *expert_up, *expert_act, *expert_out, *tap_slab;
	uint32_t *route_expert, *packed_expert, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView sliding_views[BEAM_SLIDING_LAYERS], full_views[BEAM_FULL_LAYERS];
} BeamState;

typedef struct BeamFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } BeamFrame;

static inline CudaStageState *BeamBase(BeamState *s) { return &s->pack.base; }
static inline const CudaStageState *BeamBaseC(const BeamState *s) { return &s->pack.base; }
static inline uint32_t BeamExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline int32_t BeamLinear(const BeamWeight *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = BeamExact(step);
	const bool fp8 = w->scale != 0;
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= 2048u)));
	const LmScaleTensor sc = fp8 ? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_dim, in_dim, 1u, BEAM_FP8_BLOCK) : LmScaleTensorNone();
	return LmLinearDispatchC(fp8 ? LM_FMT_FP8 : LM_FMT_BF16, w->weight, sc, src, dst, 0, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline void BeamRecordRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	BeamScanAcc *x = (BeamScanAcc *)vctx;
	BeamPrefillPlan *p = x->plan;
	const uint32_t raw_w = (x->window != 0u && old_ctx + 1u > x->window) ? (old_ctx + 1u - x->window) : 0u;
	const uint32_t wb = raw_w & ~63u;
	const uint32_t pk = old_ctx > wb ? old_ctx - wb : 0u;
	const uint32_t b0 = wb / x->grain, b1 = (old_ctx + x->grain - 1u) / x->grain;
	const uint32_t peerk = pk != 0u ? (((b1 - b0 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[s] = seq_id; p->row_begin[s] = r0; p->row_len[s] = len; p->old_ctx[s] = old_ctx;
	p->win_begin[s] = wb; p->b0[s] = b0; p->prior_off[s] = p->total_prior; p->prior_keys[s] = pk;
	p->peer_off[s] = p->total_peer; p->peer_keys[s] = peerk;
	p->total_prior += pk; p->total_peer += peerk;
	if ( len > x->max_rows ) x->max_rows = len;
	if ( pk > x->max_prior ) x->max_prior = pk;
	if ( peerk > x->max_peer ) x->max_peer = peerk;
}

static inline SparkStatus BeamPrefillLocalAttn(const BeamState *s, const SparkStageRunnerStep *step, SparkGpuStream stream,
	const uint16_t *kv_prior, const BeamPrefillPlan *plan, uint32_t max_seq_rows, uint32_t q_first, uint32_t kv_first, uint32_t window, uint64_t buf_cap)
{
	const uint32_t kv_chunk = 512u, kv_tile = 64u, group = BEAM_HEADS / BEAM_KV_HEADS;
	uint32_t max_chunks = 1u;
	for ( uint32_t i = 0u; i < plan->count; ++i )
	{
		const uint32_t c0 = plan->win_begin[i] / kv_chunk;
		const uint32_t c1 = (plan->old_ctx[i] + plan->row_len[i] - 1u) / kv_chunk + 1u;
		if ( c1 > c0 && c1 - c0 > max_chunks ) max_chunks = c1 - c0;
	}
	const bool split_k = max_chunks > 1u && (uint64_t)max_chunks * BeamBaseC(s)->max_rows * s->local_heads * (BEAM_HEAD_DIM + 2u) * sizeof(float) <= buf_cap;
	const uint32_t z_mult = plan->count * (split_k ? max_chunks : 1u);
	const uint32_t q_warps = (s->local_heads * ((max_seq_rows + 63u) / 64u) * z_mult < step->multiprocessors) ? 2u : 4u;
	const uint32_t sh = 2u * kv_tile * BEAM_HEAD_DIM * (uint32_t)sizeof(uint16_t);
	const uint32_t q_blocks = (max_seq_rows + q_warps * 16u - 1u) / (q_warps * 16u);
	const uint32_t kid = q_warps == 2u
		? (split_k ? (uint32_t)BEAMSKL2_g4_local_prefill_attn_128_q2_c : (uint32_t)BEAMSKL2_g4_local_prefill_attn_128_q2)
		: (split_k ? (uint32_t)BEAMSKL2_g4_local_prefill_attn_128_q4_c : (uint32_t)BEAMSKL2_g4_local_prefill_attn_128_q4);
	const SparkGpuArg a[19] = {
		SparkGpuArgP(s->query), SparkGpuArgP(kv_prior), SparkGpuArgP(s->kv_cur), SparkGpuArgP(step->positions),
		SparkGpuArgBuf(plan, (uint32_t)sizeof(*plan), 4u), SparkGpuArgU32(step->rows), SparkGpuArgU32(s->local_heads), SparkGpuArgU32(q_first),
		SparkGpuArgU32(group), SparkGpuArgU32(kv_first), SparkGpuArgU32(window), SparkGpuArgF32(BEAM_ATTN_SCALE),
		SparkGpuArgP(0), SparkGpuArgU32(0u), SparkGpuArgU32(0u), SparkGpuArgP(split_k ? 0 : s->merged),
		SparkGpuArgU32(split_k ? kv_chunk / kv_tile : 0u), SparkGpuArgU32(split_k ? max_chunks : 1u), SparkGpuArgP(split_k ? s->received : 0)
	};
	if ( BeamSkl2LaunchArgs(kid, s->local_heads, q_blocks, z_mult, q_warps * 32u, 1u, sh, stream, a, 19u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( split_k )
	{
		const SparkGpuArg m[13] = {
			SparkGpuArgP(s->received), SparkGpuArgP(step->positions), SparkGpuArgBuf(plan, (uint32_t)sizeof(*plan), 4u), SparkGpuArgP(0),
			SparkGpuArgU32(step->rows), SparkGpuArgU32(s->local_heads), SparkGpuArgU32(window), SparkGpuArgU32(kv_chunk), SparkGpuArgU32(max_chunks),
			SparkGpuArgF32(BEAM_ATTN_SCALE), SparkGpuArgU32(0u), SparkGpuArgU32(0u), SparkGpuArgP(s->merged)
		};
		if ( BeamSkl2LaunchArgs((uint32_t)BEAMSKL2_g4_local_prefill_merge_128, s->local_heads, max_seq_rows, plan->count, BEAM_HEAD_DIM / 2u, 1u, 0u, stream, m, 13u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamAttnSharded(BeamState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, const BeamLayer *L,
	const LmKvShardView *view, bool full, uint32_t local_hpr, uint64_t units, uint64_t stride)
{
	const CudaStageState *base = BeamBaseC(s);
	const uint32_t rows = step->rows, degree = base->tp_degree, window = full ? 0u : BEAM_WINDOW;
	const uint32_t gx = (BEAM_HEADS + 2u * BEAM_KV_HEADS + 7u) / 8u;
	const float *t_hi = s->rope_turns, *t_lo = s->rope_turns + (BEAM_HEAD_DIM / 2u);
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	SparkStatus status;
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = full
		? BeamSkl2_beam_attn_prep_store_nope(gx, rows, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, rows, BEAM_HEADS, BEAM_KV_HEADS, degree, local_hpr, BEAM_EPS)
		: BeamSkl2_beam_attn_prep_store_rope(gx, rows, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, rows, BEAM_HEADS, BEAM_KV_HEADS, degree, local_hpr, BEAM_EPS);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmGqaShardPartialLaunchC(BEAM_PAGE_SLOTS, BEAM_KV_PAGE_BYTES, BEAM_KV_SLOT_BYTES, BEAM_KV_HEADS, BEAM_HEAD_DIM, BEAM_HEAD_DIM,
			LmKvShardToAnyView(*view), s->query, BEAM_HEADS, step->sequence_of_row, step->context_length, step->positions, BEAM_ATTN_SCALE,
			s->send, stride, rows, stream, 0, 0u, 1u, window, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, s->send, s->received)) != SPARK_STATUS_OK )
		return status;
	if ( LmGqaShardMergeLaunchC(BEAM_HEAD_DIM, s->received, stride, degree, BEAM_HEADS, base->tp_rank, s->merged, rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamAttention(BeamState *s, const BeamFrame *frame, const BeamLayer *L)
{
	const CudaStageState *base = BeamBaseC(s);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const bool full = L->full != 0u;
	const uint32_t rows = step->rows, degree = base->tp_degree, local_hpr = s->local_qkv_rows / BEAM_HEAD_DIM;
	const uint64_t unit_bytes = (uint64_t)BEAM_HIDDEN * sizeof(uint16_t);
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(BEAM_HEADS, BEAM_HEAD_DIM, degree) * sizeof(float) + unit_bytes - 1u) / unit_bytes;
	const uint64_t stride = units * unit_bytes / sizeof(float);
	const LmKvShardView *view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > s->record_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( BeamLinear(&L->qkv, s->normed, s->attn_local, rows, BEAM_HIDDEN, s->local_qkv_rows, step, stream) != LM_LAUNCH_OK ||
		BeamLinear(&L->gate, s->normed, s->gate_buf, rows, BEAM_HIDDEN, s->rank_width, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, s->local_qkv_rows, s->attn_local, s->attn_gathered)) != SPARK_STATUS_OK )
		return status;
	const uint32_t group = BEAM_HEADS / BEAM_KV_HEADS, q_first = base->tp_rank * s->local_heads;
	const uint32_t kv_first = q_first / group, local_kvh = (q_first + s->local_heads - 1u) / group - kv_first + 1u, window = full ? 0u : BEAM_WINDOW;
	BeamPrefillPlan plan;
	memset(&plan, 0, sizeof(plan));
	BeamScanAcc acc = { &plan, window, view->shard.grain, degree, 0u, 0u, 0u };
	const bool plan_ok = CudaStagePrefillWave(step) && CudaStageScanPrefillRunsC(step, BEAM_PREFILL_MAX_SEQS, &plan.count, BeamRecordRun, &acc);
	const uint64_t buf_cap = (uint64_t)degree * s->record_stride * sizeof(float);
	const uint32_t a2a_units = (degree > 1u && plan.total_prior != 0u) ? (uint32_t)(((uint64_t)plan.total_peer * local_kvh * (2u * BEAM_HEAD_DIM) * sizeof(uint16_t) + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride = (uint64_t)a2a_units * unit_bytes, prior_bytes = (uint64_t)local_kvh * plan.total_prior * (2u * BEAM_HEAD_DIM) * sizeof(uint16_t);
	if ( plan_ok && local_kvh == 1u && (uint64_t)degree * a2a_stride <= buf_cap && prior_bytes <= buf_cap )
	{
		uint16_t *kv_prior = (uint16_t *)s->send;
		const float *t_hi = s->rope_turns, *t_lo = s->rope_turns + (BEAM_HEAD_DIM / 2u);
		CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuError pe = full
			? BeamSkl2_beam_attn_prep_store_local_nope(rows, 1u, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, rows, BEAM_HEADS, BEAM_KV_HEADS, degree, local_hpr, q_first, s->local_heads, kv_first, local_kvh, BEAM_EPS)
			: BeamSkl2_beam_attn_prep_store_local_rope(rows, 1u, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, rows, BEAM_HEADS, BEAM_KV_HEADS, degree, local_hpr, q_first, s->local_heads, kv_first, local_kvh, BEAM_EPS);
		CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				if ( BeamSkl2_g4_prior_kv_pack_256((acc.max_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, s->local_heads, group, local_kvh, BEAM_KV_HEADS, BEAM_HEAD_DIM >> 3u, a2a_stride, s->send) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, s->send, s->received)) != SPARK_STATUS_OK )
					return status;
				if ( BeamSkl2_g4_prior_kv_unpack_256((acc.max_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream, view->shard.degree, view->shard.grain, s->received, a2a_stride, &plan, local_kvh, BEAM_HEAD_DIM >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( BeamSkl2_g4_prior_kv_direct_256((acc.max_prior + 7u) / 8u, local_kvh, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, kv_first, local_kvh, BEAM_KV_HEADS, BEAM_HEAD_DIM >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( (status = BeamPrefillLocalAttn(s, step, stream, kv_prior, &plan, acc.max_rows, q_first, kv_first, window, buf_cap)) != SPARK_STATUS_OK )
			return status;
	}
	else if ( (status = BeamAttnSharded(s, step, stream, L, view, full, local_hpr, units, stride)) != SPARK_STATUS_OK )
		return status;
	if ( BeamSkl2_beam_attn_gate_bias_128(rows, 1u, 1u, 0u, 1u, stream, s->merged, s->gate_buf, L->gate_bias, rows, s->local_heads) != SPARK_GPU_SUCCESS ||
		BeamLinear(&L->out, s->merged, s->partial, rows, s->rank_width, BEAM_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t BeamExpertProj(const BeamState *s, const LmLocalExpertRoutes *routes, const BeamWeight *w, const uint16_t *src, uint16_t *dst,
	uint32_t is_down, uint32_t in_dim, uint32_t out_dim, uint32_t exact, SparkGpuStream stream, bool force_stream)
{
	const LmWeightFormat fmt = w->scale != 0 ? LM_FMT_FP8 : LM_FMT_BF16;
	const LmScaleTensor sc = w->scale != 0 ? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, s->local_experts, out_dim, in_dim, 1u, BEAM_FP8_BLOCK) : LmScaleTensorNone();
	if ( exact == 0u && (force_stream || routes->rows >= 32u) )
	{
		const uint32_t exp_loc = (uint32_t)(((uint64_t)routes->routes * s->local_experts + BEAM_EXPERTS - 1u) / BEAM_EXPERTS);
		const int32_t st = LmStreamGemmGroupedC(fmt, w->weight, sc, src, dst, routes->group_row_offset,
			is_down != 0u ? 0 : routes->route_source_token, routes->local_experts, exp_loc > 0u ? exp_loc : 1u, in_dim, out_dim, routes->multiprocessors, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return is_down != 0u ? LmLocalExpertsDownC(fmt, routes, w->weight, sc, src, dst, in_dim, out_dim, stream, exact)
		: LmLocalExpertsUpC(fmt, routes, w->weight, sc, src, dst, in_dim, out_dim, stream, exact);
}

static inline SparkStatus BeamDenseFfn(BeamState *s, const BeamFrame *frame, const BeamLayer *L)
{
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	if ( BeamLinear(&L->ffn_gate_up, s->normed, s->dense_gate_up, step->rows, BEAM_HIDDEN, 2u * s->dense_rows, step, stream) != LM_LAUNCH_OK ||
		BeamSkl2_swiglu_pdl_exact_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, s->dense_gate_up, s->dense_inter, s->dense_rows) != SPARK_GPU_SUCCESS ||
		BeamLinear(&L->ffn_down, s->dense_inter, s->partial, step->rows, s->dense_rows, BEAM_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamMoeFfn(BeamState *s, const BeamFrame *frame, const BeamLayer *L)
{
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, routes_n = rows * BEAM_TOP_K, exact = BeamExact(step);
	const bool pw = CudaStagePrefillWave(step);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, BEAM_TOP_K, s->local_experts + 1u);
	const uint32_t n_up = (BEAM_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (BEAM_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const LmLocalExpertRoutes routes = {
		s->group_row_offset, s->route_source_token, s->tile_prefix_up, s->tile_prefix_down,
		rows, routes_n, BEAM_TOP_K, s->local_experts, step->multiprocessors != 0u ? step->multiprocessors : 48u
	};
	if ( BeamSkl2_raon1_router_f32_256((BEAM_EXPERTS + 7u) / 8u, rows, 1u, 0u, 1u, stream, L->router, s->normed, s->router_logits, rows, BEAM_HIDDEN, BEAM_EXPERTS) != SPARK_GPU_SUCCESS ||
		BeamSkl2_ling_group_topk_256((rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream, s->router_logits, L->router_bias, rows, BEAM_EXPERTS, BEAM_N_GROUP, BEAM_TOPK_GROUP, s->expert_first, s->local_experts, BEAM_ROUTED_SCALE, step->route_fault, s->route_expert, s->route_weight) != SPARK_GPU_SUCCESS ||
		BeamSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, s->route_weight, routes_n, BEAM_TOP_K, s->local_experts + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS ||
		BeamExpertProj(s, &routes, &L->moe_w1, s->normed, s->expert_gate, 0u, BEAM_HIDDEN, BEAM_MOE_INTER, exact, stream, pw) != LM_LAUNCH_OK ||
		BeamExpertProj(s, &routes, &L->moe_w3, s->normed, s->expert_up, 0u, BEAM_HIDDEN, BEAM_MOE_INTER, exact, stream, pw) != LM_LAUNCH_OK ||
		BeamSkl2_ling_silu_clamp_packed_256(LmVecBlocksC(BEAM_MOE_INTER, BEAM_THREADS), routes_n, 1u, 0u, 1u, stream, s->expert_gate, s->expert_up, s->packed_weight, s->group_row_offset, s->local_experts, s->expert_act, BEAM_MOE_INTER, 0u, 3.4e38f) != SPARK_GPU_SUCCESS ||
		BeamExpertProj(s, &routes, &L->moe_w2, s->expert_act, s->expert_out, 1u, BEAM_MOE_INTER, BEAM_HIDDEN, exact, stream, pw) != LM_LAUNCH_OK ||
		BeamSkl2_route_moe_finalize_256(LmVecBlocksC(BEAM_HIDDEN, BEAM_THREADS), rows, 1u, 0u, 1u, stream, s->expert_out, s->route_packed_row, s->route_expert, s->route_weight, 0, s->partial, BEAM_TOP_K, s->local_experts, BEAM_HIDDEN, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	BeamState *s = (BeamState *)model;
	BeamFrame *f = (BeamFrame *)frame_void;
	const CudaStageState *base = BeamBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)queue;
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( s->rope_uploaded == 0u )
	{
		if ( SparkGpuMemcpyAsync(s->rope_turns, s->rope_host, sizeof(s->rope_host), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->rope_uploaded = 1u;
	}
	f->step = step; f->stream = stream;
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	BeamState *s = (BeamState *)model;
	const BeamFrame *f = (const BeamFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const BeamLayer *L = &s->layers[index];
	SparkStatus status;
	(void)queue;
	if ( index >= BEAM_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( BeamSkl2_rmsnorm_pdl_exact_5120_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, 0, L->input_norm, s->normed, BEAM_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = BeamAttention(s, f, L)) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(BeamBaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( BeamSkl2_beam_post_norm_depth_add_256(step->rows, 1u, 1u, 0u, 1u, stream, s->partial, L->post_attn_norm, step->hidden_bf16, step->rows, BEAM_HIDDEN, BEAM_EPS, L->h_scale_attn, L->r_scale_attn) != SPARK_GPU_SUCCESS ||
		BeamSkl2_rmsnorm_pdl_exact_5120_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, 0, L->pre_ffn_norm, s->normed, BEAM_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = (SparkBeamIsDenseMlp(index) != 0u ? BeamDenseFfn(s, f, L) : BeamMoeFfn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(BeamBaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( BeamSkl2_beam_post_norm_depth_add_256(step->rows, 1u, 1u, 0u, 1u, stream, s->partial, L->post_ffn_norm, step->hidden_bf16, step->rows, BEAM_HIDDEN, BEAM_EPS, L->h_scale_mlp, L->r_scale_mlp) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * BEAM_HIDDEN;
		if ( BeamSkl2_m4_tap_copy_bf16_256(((BEAM_HIDDEN >> 3u) + BEAM_THREADS - 1u) / BEAM_THREADS, step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, dst, step->rows, BEAM_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(BeamBaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus BeamStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	if ( status != SPARK_STATUS_OK ) return status;
	BeamState *s = (BeamState *)model;
	const BeamFrame *f = (const BeamFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	(void)queue;
	if ( BeamSkl2_rmsnorm_pdl_exact_5120_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, 0, s->head_norm, s->normed, BEAM_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(step->hidden_bf16, s->normed, (uint64_t)step->rows * BEAM_HIDDEN * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(BeamStep, BeamStepBegin, BeamStepLayer, BeamStepEnd, BeamFrame, BEAM_LAYERS)

static inline SparkStatus BeamKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	BeamState *s = (BeamState *)model;
	const uint32_t kv_elems = 2u * BEAM_KV_HEADS * BEAM_HEAD_DIM;
	return CudaStageKeepMoveTwoViewsC(BEAM_PAGE_SLOTS, BEAM_KV_SLOT_BYTES, s->sliding_views, BEAM_SLIDING_LAYERS, kv_elems,
		BEAM_KV_SLOT_BYTES, s->full_views, BEAM_FULL_LAYERS, kv_elems, BeamBaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus BeamTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	BeamState *s = (BeamState *)model;
	return CudaStageTapPlanApplyC(BEAM_TAG, "a layer output is its bf16 residual after post_ffn depth-scaled add", plan, s->tap_output, BEAM_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t BeamAccepts(const SparkStageRunnerConfiguration *cfg)
{
	return (cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 || cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) ? 1u : 0u;
}

static inline SparkStatus BeamPrepare(void *model, const SparkStageRunnerConfiguration *cfg)
{
	BeamState *s = (BeamState *)model;
	s->is_fp8 = cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	BeamState *s = (BeamState *)model;
	const uint32_t tp = cfg->tp_degree;
	if ( tp == 0u || (BEAM_HEADS % tp) != 0u || (BEAM_FUSED_QKV % tp) != 0u || ((BEAM_FUSED_QKV / tp) % BEAM_HEAD_DIM) != 0u ||
		(BEAM_DENSE_INTER % tp) != 0u || (BEAM_EXPERTS % tp) != 0u || (BEAM_VOCAB % tp) != 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	const uint32_t le = BEAM_EXPERTS / tp, ef = cfg->tp_rank * le, dr = BEAM_DENSE_INTER / tp;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", tp }, { "tp_rank", cfg->tp_rank }, { "hidden", BEAM_HIDDEN }, { "layers", BEAM_LAYERS },
		{ "full_layers", BEAM_FULL_LAYERS }, { "dense_layers", BEAM_DENSE_LAYERS }, { "vocab_rows", BEAM_VOCAB / tp },
		{ "dense_rows", dr }, { "sliding_window", BEAM_WINDOW }, { "experts", BEAM_EXPERTS },
		{ "local_experts", le }, { "expert_first", ef }, { "top_k", BEAM_TOP_K },
		{ "moe_intermediate", BEAM_MOE_INTER }, { "is_fp8", s->is_fp8 }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(BEAM_TAG, &s->pack.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	s->local_heads = BEAM_HEADS / tp;
	s->rank_width = s->local_heads * BEAM_HEAD_DIM;
	s->local_qkv_rows = BEAM_FUSED_QKV / tp;
	s->dense_rows = dr;
	s->local_experts = le;
	s->expert_first = ef;
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamShapeFn(void *model)
{
	BeamState *s = (BeamState *)model;
	const CudaStageState *st = BeamBaseC(s);
	s->record_stride = CudaStageRecordStride(st->max_rows, LmGqaShardRecordFloats(BEAM_HEADS, BEAM_HEAD_DIM, st->tp_degree), BEAM_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t BeamPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	BeamState *s = (BeamState *)model;
	const CudaStageState *st = BeamBaseC(s);
	const uint64_t rows = st->max_rows, b2 = sizeof(uint16_t), width = rows * BEAM_HIDDEN * b2, routes = rows * BEAM_TOP_K;
	const uint64_t groups = (uint64_t)s->local_experts + 2u, comm = (uint64_t)st->tp_degree * s->record_stride * sizeof(float);
	const CudaStageSlice plan[] = {
		{ (void **)&s->normed, width }, { (void **)&s->partial, width },
		{ (void **)&s->attn_local, rows * s->local_qkv_rows * b2 }, { (void **)&s->attn_gathered, rows * BEAM_FUSED_QKV * b2 },
		{ (void **)&s->gate_buf, rows * s->rank_width * b2 }, { (void **)&s->query, rows * BEAM_Q_WIDTH * b2 },
		{ (void **)&s->kv_cur, rows * 2u * BEAM_HEAD_DIM * b2 }, { (void **)&s->send, comm }, { (void **)&s->received, comm },
		{ (void **)&s->merged, rows * s->rank_width * b2 },
		{ (void **)&s->dense_gate_up, rows * 2u * s->dense_rows * b2 }, { (void **)&s->dense_inter, rows * s->dense_rows * b2 },
		{ (void **)&s->rope_turns, lane == 0u ? (uint64_t)BEAM_HEAD_DIM * sizeof(float) : 0u },
		{ (void **)&s->router_logits, rows * BEAM_EXPERTS * sizeof(float) },
		{ (void **)&s->route_expert, routes * sizeof(uint32_t) }, { (void **)&s->packed_expert, routes * sizeof(uint32_t) },
		{ (void **)&s->route_weight, routes * sizeof(float) }, { (void **)&s->packed_weight, routes * sizeof(float) },
		{ (void **)&s->group_row_offset, groups * sizeof(uint32_t) }, { (void **)&s->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&s->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, groups * sizeof(uint32_t) }, { (void **)&s->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&s->expert_gate, routes * BEAM_MOE_INTER * b2 }, { (void **)&s->expert_up, routes * BEAM_MOE_INTER * b2 },
		{ (void **)&s->expert_act, routes * BEAM_MOE_INTER * b2 }, { (void **)&s->expert_out, routes * BEAM_HIDDEN * b2 },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus BeamHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	BeamState *s = (BeamState *)model;
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_softcap = BEAM_LOGIT_SOFTCAP;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(BEAM_TAG, &s->pack.pack, BeamBaseC(s)->tp_degree, BEAM_VOCAB, BEAM_HIDDEN, geometry, false, true, true);
}

static inline void BeamAddLinear(const BeamState *s, CudaStageTensors *t, const char *name, uint64_t rows, uint32_t cols, BeamWeight *w, uint32_t check_rows)
{
	if ( s->is_fp8 != 0u )
		CudaStageTensorsAddFp8Block(t, name, rows, cols, BEAM_FP8_BLOCK, &w->weight, &w->scale, check_rows);
	else
	{
		w->scale = 0;
		CudaStageTensorsAdd(t, name, "bf16", rows * cols * sizeof(uint16_t), &w->weight, check_rows);
	}
}

static inline SparkStatus BeamGlobalTensors(void *model, CudaStageTensors *t)
{
	BeamState *s = (BeamState *)model;
	CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)BEAM_HIDDEN * sizeof(float), (const void **)&s->head_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	BeamState *s = (BeamState *)model;
	BeamLayer *L = &s->layers[index];
	const uint64_t H = BEAM_HIDDEN, hb = H * sizeof(float);
	CudaStageTensorsAdd(t, "input_norm", "f32", hb, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_attn_norm", "f32", hb, (const void **)&L->post_attn_norm, 0u);
	CudaStageTensorsAdd(t, "pre_ffn_norm", "f32", hb, (const void **)&L->pre_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_norm", "f32", hb, (const void **)&L->post_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "q_norm", "f32", (uint64_t)BEAM_HEAD_DIM * sizeof(float), (const void **)&L->q_norm, 0u);
	CudaStageTensorsAdd(t, "k_norm", "f32", (uint64_t)BEAM_HEAD_DIM * sizeof(float), (const void **)&L->k_norm, 0u);
	CudaStageTensorsAdd(t, "attn_gate_bias", "f32", (uint64_t)s->local_heads * sizeof(float), (const void **)&L->gate_bias, s->local_heads);
	BeamAddLinear(s, t, "attn_qkv", s->local_qkv_rows, BEAM_HIDDEN, &L->qkv, s->local_qkv_rows);
	BeamAddLinear(s, t, "attn_gate", s->rank_width, BEAM_HIDDEN, &L->gate, s->rank_width);
	BeamAddLinear(s, t, "attn_out", BEAM_HIDDEN, s->rank_width, &L->out, BEAM_HIDDEN);
	if ( SparkBeamIsDenseMlp(index) != 0u )
	{
		BeamAddLinear(s, t, "ffn_gate_up", 2u * (uint64_t)s->dense_rows, BEAM_HIDDEN, &L->ffn_gate_up, 2u * s->dense_rows);
		BeamAddLinear(s, t, "ffn_down", BEAM_HIDDEN, s->dense_rows, &L->ffn_down, BEAM_HIDDEN);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "f32", (uint64_t)BEAM_EXPERTS * H * sizeof(float), (const void **)&L->router, BEAM_EXPERTS);
		CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)BEAM_EXPERTS * sizeof(float), (const void **)&L->router_bias, BEAM_EXPERTS);
		BeamAddLinear(s, t, "moe_w1", (uint64_t)s->local_experts * BEAM_MOE_INTER, BEAM_HIDDEN, &L->moe_w1, 0u);
		BeamAddLinear(s, t, "moe_w3", (uint64_t)s->local_experts * BEAM_MOE_INTER, BEAM_HIDDEN, &L->moe_w3, 0u);
		BeamAddLinear(s, t, "moe_w2", (uint64_t)s->local_experts * BEAM_HIDDEN, BEAM_MOE_INTER, &L->moe_w2, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamBindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus BeamArrange(void *model)
{
	BeamState *s = (BeamState *)model;
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t i = 0u; i < BEAM_LAYERS; ++i )
	{
		BeamLayer *L = &s->layers[i];
		const double a_idx = (double)(2u * (i + 1u));
		const double m_idx = a_idx + 1.0;
		L->full = SparkBeamIsFullAttn(i);
		L->kv_index = L->full != 0u ? full++ : sliding++;
		L->h_scale_attn = (float)(1.0 / sqrt(a_idx));
		L->r_scale_attn = (float)sqrt((a_idx - 1.0) / a_idx);
		L->h_scale_mlp = (float)(1.0 / sqrt(m_idx));
		L->r_scale_mlp = (float)sqrt((m_idx - 1.0) / m_idx);
		s->tap_output[i] = -1;
	}
	for ( uint32_t p = 0u; p < BEAM_HEAD_DIM / 2u; ++p )
	{
		const float inv_f = 1.0f / powf(BEAM_ROPE_THETA, (float)(2u * p) / (float)BEAM_HEAD_DIM);
		const double turns = (double)inv_f / 6.283185307179586476925286766559;
		const float hi = (float)turns;
		s->rope_host[p] = hi;
		s->rope_host[BEAM_HEAD_DIM / 2u + p] = (float)(turns - (double)hi);
	}
	s->rope_uploaded = 0u;
	if ( full != BEAM_FULL_LAYERS || sliding != BEAM_SLIDING_LAYERS ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamUpload(void *model)
{
	BeamState *s = (BeamState *)model;
	if ( SparkGpuMemcpy(s->rope_turns, s->rope_host, sizeof(s->rope_host), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->rope_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t BeamReportFields(const void *model, CudaStageReportField *fields)
{
	const BeamState *s = (const BeamState *)model;
	const CudaStageState *st = BeamBaseC(s);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "is_fp8", s->is_fp8 }, { "expert_first", s->expert_first }, { "record_stride", s->record_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void BeamLaneSharedCopy(void *to_void, const void *from_void)
{
	BeamState *to = (BeamState *)to_void;
	const BeamState *from = (const BeamState *)from_void;
	to->rope_turns = from->rope_turns;
	to->rope_uploaded = from->rope_uploaded;
	memcpy(to->rope_host, from->rope_host, sizeof(to->rope_host));
	to->tap_slab = from->tap_slab;
	to->tap_stride = from->tap_stride;
	memcpy(to->tap_output, from->tap_output, sizeof(to->tap_output));
	BeamBase(to)->kv_error = BeamBaseC(from)->kv_error;
}

static const CudaStageKvViewDesc kBeamKv[2] = {
	{ 0u, BEAM_SLIDING_LAYERS, 0u, BEAM_PAGE_SLOTS, BEAM_KV_PAGE_BYTES, BEAM_KV_SLOT_BYTES, 0u, offsetof(BeamState, sliding_views), 0 },
	{ 1u, BEAM_FULL_LAYERS, 0u, BEAM_PAGE_SLOTS, BEAM_KV_PAGE_BYTES, BEAM_KV_SLOT_BYTES, 0u, offsetof(BeamState, full_views), 0 }
};

static const SparkGpuStageSpec kBeamSpec = {
	BEAM_TAG, BEAM_REPORT_TAG, 0, BEAM_TP, BEAM_HIDDEN, BEAM_VOCAB, BEAM_LAYERS, BEAM_EPS,
	BEAM_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(BeamState), SPARK_STATUS_UNSUPPORTED, kBeamKv, 2u,
	BeamAccepts, BeamPrepare, BeamConfigCheck, BeamShapeFn, BeamPlan, BeamHead, BeamGlobalTensors, BeamLayerTensors, 0, BeamBindRefusal,
	BeamArrange, BeamUpload, 0, 0, BeamReportFields, 0, 0, BeamLaneSharedCopy, 0, 0
};

static inline SparkStatus BeamOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kBeamSpec, request, model, geometry);
}
