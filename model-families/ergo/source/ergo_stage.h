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
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/gqa_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/route.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_ergo_embedded.h"

#define ERGO_TP SPARK_ERGO_TP16_STAGE_TP_DEGREE
#define ERGO_HIDDEN SPARK_ERGO_TP16_STAGE_HIDDEN
#define ERGO_LAYERS SPARK_ERGO_TP16_STAGE_LAYERS
#define ERGO_FULL_LAYERS SPARK_ERGO_TP16_STAGE_FULL_LAYERS
#define ERGO_SLIDING_LAYERS SPARK_ERGO_TP16_STAGE_SLIDING_LAYERS
#define ERGO_VOCAB SPARK_ERGO_TP16_STAGE_VOCAB
#define ERGO_HEADS SPARK_ERGO_TP16_STAGE_HEADS
#define ERGO_KV_HEADS SPARK_ERGO_TP16_STAGE_KV_HEADS
#define ERGO_HEAD_DIM SPARK_ERGO_TP16_STAGE_HEAD_DIM
#define ERGO_FUSED_QKV SPARK_ERGO_TP16_STAGE_FUSED_QKV
#define ERGO_WINDOW SPARK_ERGO_TP16_STAGE_WINDOW
#define ERGO_DENSE_INTER SPARK_ERGO_TP16_STAGE_DENSE_INTER
#define ERGO_SHARED_INTER SPARK_ERGO_TP16_STAGE_SHARED_INTER
#define ERGO_MOE_INTER SPARK_ERGO_TP16_STAGE_MOE_INTER
#define ERGO_EXPERTS SPARK_ERGO_TP16_STAGE_EXPERTS
#define ERGO_LOCAL_EXPERTS (ERGO_EXPERTS / ERGO_TP)
#define ERGO_TOP_K SPARK_ERGO_TP16_STAGE_TOP_K
#define ERGO_PAGE_SLOTS SPARK_ERGO_TP16_STAGE_PAGE_SLOTS
#define ERGO_KV_SLOT_BYTES SPARK_ERGO_TP16_STAGE_SLOT_BYTES
#define ERGO_KV_PAGE_BYTES (ERGO_KV_SLOT_BYTES * ERGO_PAGE_SLOTS)
#define ERGO_RANK_HEADS (ERGO_HEADS / ERGO_TP)
#define ERGO_RANK_WIDTH (ERGO_RANK_HEADS * ERGO_HEAD_DIM)
#define ERGO_QKV_LOCAL_ROWS (ERGO_FUSED_QKV / ERGO_TP)
#define ERGO_DENSE_ROWS (ERGO_DENSE_INTER / ERGO_TP)
#define ERGO_SHARED_ROWS (ERGO_SHARED_INTER / ERGO_TP)
#define ERGO_PREFILL_MAX_SEQS 64u
#define ERGO_THREADS 256u
#define ERGO_PACK_ALIGNMENT SPARK_NAMED_PACK_ALIGNMENT
#define ERGO_EPSILON 1.0e-12f
#define ERGO_ROPE_THETA 1000000.0f
#define ERGO_ATTN_SCALE 0.08838834764831845f
#define ERGO_ROUTED_SCALE 2.8284271247461903f
#define ERGO_TAG "sparkpipe_ergo"
#define ERGO_NAME "ergo"
#define ERGO_REPORT_TAG "ERGO-STATE"

static inline bool ErgoIsFull(uint32_t layer) { return ((layer + 1u) % 4u) == 0u; }

typedef struct ErgoScaled { const uint8_t *weight; const uint8_t *scale; } ErgoScaled;

typedef struct ErgoLayer
{
	const float *input_norm, *post_attn_norm, *post_attn_res_scale, *ffn_norm, *post_ffn_norm, *post_ffn_res_scale;
	const float *q_norm, *k_norm, *router_bias, *expert_output_norm, *shared_output_norm;
	const uint16_t *qkv, *out, *ffn_up, *ffn_down, *router, *shared_up, *shared_down;
	ErgoScaled moe_up, moe_down;
	uint32_t full, kv_index;
} ErgoLayer;

typedef struct ErgoPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[ERGO_PREFILL_MAX_SEQS], row_begin[ERGO_PREFILL_MAX_SEQS], row_len[ERGO_PREFILL_MAX_SEQS], old_ctx[ERGO_PREFILL_MAX_SEQS];
	uint32_t win_begin[ERGO_PREFILL_MAX_SEQS], b0[ERGO_PREFILL_MAX_SEQS], prior_off[ERGO_PREFILL_MAX_SEQS], prior_keys[ERGO_PREFILL_MAX_SEQS];
	uint32_t peer_off[ERGO_PREFILL_MAX_SEQS], peer_keys[ERGO_PREFILL_MAX_SEQS];
} ErgoPrefillSeqPlan;

typedef struct ErgoPrefillScanCtx
{
	ErgoPrefillSeqPlan *plan;
	uint32_t window, kv_tile_align, grain, degree, max_seq_rows, max_seq_prior, max_seq_peer;
} ErgoPrefillScanCtx;

typedef struct ErgoState
{
	CudaStagePackStateC pack;
	uint32_t expert_first, rope_uploaded;
	uint64_t record_stride, tap_stride;
	const float *head_norm;
	float rope_host[ERGO_HEAD_DIM];
	ErgoLayer layers[ERGO_LAYERS];
	int16_t tap_output[ERGO_LAYERS];
	float *residual_f32, *rope_turns, *send, *received, *router_logits, *route_weight;
	uint16_t *normed, *partial, *moe_ar_buf, *attn_local, *attn_gathered, *query, *kv_cur, *merged;
	uint16_t *dense_inter, *shared_inter, *expert_act, *expert_out, *tap_slab;
	uint32_t *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView sliding_views[ERGO_SLIDING_LAYERS], full_views[ERGO_FULL_LAYERS];
} ErgoState;

typedef struct ErgoFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } ErgoFrame;

static inline CudaStageState *ErgoBase(ErgoState *s) { return &s->pack.base; }
static inline const CudaStageState *ErgoBaseC(const ErgoState *s) { return &s->pack.base; }
static inline uint32_t ErgoRowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline int32_t ErgoBf16(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_dim, out_dim,
		CudaStagePrefillUnified(step) || (ErgoRowExact(step) == 0u && (rows > 16u || (dst_f32 == 0 && rows > 8u && out_dim >= 4096u))),
		ErgoRowExact(step), step->multiprocessors, stream);
}

static inline void ErgoOnPrefillRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	ErgoPrefillScanCtx *x = (ErgoPrefillScanCtx *)vctx;
	ErgoPrefillSeqPlan *p = x->plan;
	const uint32_t raw_win = (x->window != 0u && old_ctx + 1u > x->window) ? (old_ctx + 1u - x->window) : 0u;
	const uint32_t wb = raw_win & ~(x->kv_tile_align - 1u), pk = old_ctx > wb ? old_ctx - wb : 0u;
	const uint32_t b0 = wb / x->grain, b1 = (old_ctx + x->grain - 1u) / x->grain;
	const uint32_t peerk = pk != 0u ? (((b1 - b0 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[s] = seq_id; p->row_begin[s] = r0; p->row_len[s] = len; p->old_ctx[s] = old_ctx; p->win_begin[s] = wb; p->b0[s] = b0;
	p->prior_off[s] = p->total_prior; p->prior_keys[s] = pk; p->peer_off[s] = p->total_peer; p->peer_keys[s] = peerk;
	p->total_prior += pk; p->total_peer += peerk;
	if ( len > x->max_seq_rows ) x->max_seq_rows = len;
	if ( pk > x->max_seq_prior ) x->max_seq_prior = pk;
	if ( peerk > x->max_seq_peer ) x->max_seq_peer = peerk;
}

static inline SparkStatus ErgoLaunchLocalPrefill(const ErgoState *s, const SparkStageRunnerStep *step, SparkGpuStream stream,
	const uint16_t *kv_prior, const ErgoPrefillSeqPlan *plan, uint32_t max_seq_rows, uint32_t q_first, uint32_t kv_first, uint32_t window, uint64_t buf_cap_bytes)
{
	const uint32_t kv_chunk = 512u, kv_tile = 64u, group = ERGO_HEADS / ERGO_KV_HEADS;
	uint32_t max_chunks = 1u;
	for ( uint32_t i = 0u; i < plan->count; ++i )
	{
		const uint32_t c0 = plan->win_begin[i] / kv_chunk, c1 = (plan->old_ctx[i] + plan->row_len[i] - 1u) / kv_chunk + 1u;
		if ( c1 > c0 && c1 - c0 > max_chunks ) max_chunks = c1 - c0;
	}
	const bool split_k = max_chunks > 1u && (uint64_t)max_chunks * ErgoBaseC(s)->max_rows * ERGO_RANK_HEADS * (ERGO_HEAD_DIM + 2u) * sizeof(float) <= buf_cap_bytes;
	const uint32_t z_mult = plan->count * (split_k ? max_chunks : 1u);
	const uint32_t q_warps = (ERGO_RANK_HEADS * ((max_seq_rows + 63u) / 64u) * z_mult < step->multiprocessors) ? 2u : 4u;
	const uint32_t sh = 2u * kv_tile * ERGO_HEAD_DIM * 2u;
	const uint32_t q_blocks = (max_seq_rows + q_warps * 16u - 1u) / (q_warps * 16u);
	const uint32_t kid = q_warps == 2u
		? (split_k ? (uint32_t)ERGOSKL2_g4_local_prefill_attn_128_q2_c : (uint32_t)ERGOSKL2_g4_local_prefill_attn_128_q2)
		: (split_k ? (uint32_t)ERGOSKL2_g4_local_prefill_attn_128_q4_c : (uint32_t)ERGOSKL2_g4_local_prefill_attn_128_q4);
	const SparkGpuArg a[19] = {
		SparkGpuArgP(s->query), SparkGpuArgP(kv_prior), SparkGpuArgP(s->kv_cur), SparkGpuArgP(step->positions),
		SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgU32(step->rows), SparkGpuArgU32(ERGO_RANK_HEADS), SparkGpuArgU32(q_first),
		SparkGpuArgU32(group), SparkGpuArgU32(kv_first), SparkGpuArgU32(window), SparkGpuArgF32(ERGO_ATTN_SCALE),
		SparkGpuArgP(0), SparkGpuArgU32(0u), SparkGpuArgU32(0u), SparkGpuArgP(split_k ? 0 : s->merged),
		SparkGpuArgU32(split_k ? kv_chunk / kv_tile : 0u), SparkGpuArgU32(split_k ? max_chunks : 1u), SparkGpuArgP(split_k ? s->received : 0)
	};
	if ( ErgoSkl2LaunchArgs(kid, ERGO_RANK_HEADS, q_blocks, z_mult, q_warps * 32u, 1u, sh, stream, a, 19u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( split_k )
	{
		const SparkGpuArg m[13] = { SparkGpuArgP(s->received), SparkGpuArgP(step->positions), SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgP(0),
			SparkGpuArgU32(step->rows), SparkGpuArgU32(ERGO_RANK_HEADS), SparkGpuArgU32(window), SparkGpuArgU32(kv_chunk), SparkGpuArgU32(max_chunks),
			SparkGpuArgF32(ERGO_ATTN_SCALE), SparkGpuArgU32(0u), SparkGpuArgU32(0u), SparkGpuArgP(s->merged) };
		if ( ErgoSkl2LaunchArgs(ERGOSKL2_g4_local_prefill_merge_128, ERGO_RANK_HEADS, max_seq_rows, plan->count, ERGO_HEAD_DIM / 2u, 1u, 0u, stream, m, 13u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoAttentionDecode(ErgoState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, const ErgoLayer *L,
	const LmKvShardView *view, bool full, uint32_t local_v4, uint64_t units, uint64_t stride)
{
	const CudaStageState *base = ErgoBaseC(s);
	const uint32_t rows = step->rows, degree = base->tp_degree, window = full ? 0u : ERGO_WINDOW;
	const uint32_t gx = (ERGO_HEADS + 2u * ERGO_KV_HEADS + 7u) / 8u;
	const float *t_hi = s->rope_turns, *t_lo = s->rope_turns + (ERGO_HEAD_DIM / 2u);
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	SparkStatus status;
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = full
		? ErgoSkl2_ergo_attn_prep_store_nope(gx, rows, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, rows, ERGO_HEADS, ERGO_KV_HEADS, degree, local_v4, ERGO_EPSILON)
		: ErgoSkl2_ergo_attn_prep_store_rope(gx, rows, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, rows, ERGO_HEADS, ERGO_KV_HEADS, degree, local_v4, ERGO_EPSILON);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmGqaShardPartialLaunchC(ERGO_PAGE_SLOTS, ERGO_KV_PAGE_BYTES, ERGO_KV_SLOT_BYTES, ERGO_KV_HEADS, ERGO_HEAD_DIM, ERGO_HEAD_DIM,
			LmKvShardToAnyView(*view), s->query, ERGO_HEADS, step->sequence_of_row, step->context_length, step->positions, ERGO_ATTN_SCALE,
			s->send, stride, rows, stream, 0, 0u, 1u, window, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, s->send, s->received)) != SPARK_STATUS_OK )
		return status;
	if ( ERGO_HEADS / degree == 4u )
	{
		if ( ErgoSkl2_mimo_gqa_shard_merge_h4_128(rows, 1u, 1u, 0u, 1u, stream, s->received, stride, degree, base->tp_rank, s->merged, (const float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmGqaShardMergeLaunchC(ERGO_HEAD_DIM, s->received, stride, degree, ERGO_HEADS, base->tp_rank, s->merged, rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoAttention(ErgoState *s, const ErgoFrame *frame, const ErgoLayer *L, bool full)
{
	const CudaStageState *base = ErgoBaseC(s);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree, local_rows = ERGO_FUSED_QKV / degree, local_v4 = local_rows >> 2u;
	const uint64_t unit_bytes = (uint64_t)ERGO_HIDDEN * sizeof(uint16_t);
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(ERGO_HEADS, ERGO_HEAD_DIM, degree) * sizeof(float) + unit_bytes - 1u) / unit_bytes;
	const uint64_t stride = units * unit_bytes / sizeof(float);
	const LmKvShardView *view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > s->record_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( ErgoBf16(L->qkv, s->normed, s->attn_local, 0, rows, ERGO_HIDDEN, local_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, local_rows, s->attn_local, s->attn_gathered)) != SPARK_STATUS_OK )
		return status;
	const uint32_t group = ERGO_HEADS / ERGO_KV_HEADS, q_first = base->tp_rank * ERGO_RANK_HEADS;
	const uint32_t kv_first = q_first / group, local_kvh = (q_first + ERGO_RANK_HEADS - 1u) / group - kv_first + 1u, window = full ? 0u : ERGO_WINDOW;
	ErgoPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	ErgoPrefillScanCtx scan = { &plan, window, 64u, view->shard.grain, degree, 0u, 0u, 0u };
	const bool plan_ok = CudaStagePrefillWave(step) && CudaStageScanPrefillRunsC(step, ERGO_PREFILL_MAX_SEQS, &plan.count, ErgoOnPrefillRun, &scan);
	const uint64_t buf_cap_bytes = (uint64_t)degree * s->record_stride * sizeof(float);
	const uint32_t a2a_units = (degree > 1u && plan.total_prior != 0u) ? (uint32_t)(((uint64_t)plan.total_peer * local_kvh * (2u * ERGO_HEAD_DIM) * sizeof(uint16_t) + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride = (uint64_t)a2a_units * unit_bytes, prior_bytes = (uint64_t)local_kvh * plan.total_prior * (2u * ERGO_HEAD_DIM) * sizeof(uint16_t);
	if ( plan_ok && local_kvh == 1u && (uint64_t)degree * a2a_stride <= buf_cap_bytes && prior_bytes <= buf_cap_bytes )
	{
		uint16_t *kv_prior = (uint16_t *)s->send;
		const float *t_hi = s->rope_turns, *t_lo = s->rope_turns + (ERGO_HEAD_DIM / 2u);
		CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuError pe = full
			? ErgoSkl2_ergo_attn_prep_store_local_nope(rows, 1u, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, rows, ERGO_HEADS, ERGO_KV_HEADS, degree, local_v4, q_first, ERGO_RANK_HEADS, kv_first, local_kvh, ERGO_EPSILON)
			: ErgoSkl2_ergo_attn_prep_store_local_rope(rows, 1u, 1u, 0u, 1u, stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions, step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, rows, ERGO_HEADS, ERGO_KV_HEADS, degree, local_v4, q_first, ERGO_RANK_HEADS, kv_first, local_kvh, ERGO_EPSILON);
		CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				if ( ErgoSkl2_g4_prior_kv_pack_256((scan.max_seq_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, ERGO_RANK_HEADS, group, local_kvh, ERGO_KV_HEADS, ERGO_HEAD_DIM >> 3u, a2a_stride, s->send) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, s->send, s->received)) != SPARK_STATUS_OK )
					return status;
				if ( ErgoSkl2_g4_prior_kv_unpack_256((scan.max_seq_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream, view->shard.degree, view->shard.grain, s->received, a2a_stride, &plan, local_kvh, ERGO_HEAD_DIM >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( ErgoSkl2_g4_prior_kv_direct_256((scan.max_seq_prior + 7u) / 8u, local_kvh, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, kv_first, local_kvh, ERGO_KV_HEADS, ERGO_HEAD_DIM >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( (status = ErgoLaunchLocalPrefill(s, step, stream, kv_prior, &plan, scan.max_seq_rows, q_first, kv_first, window, buf_cap_bytes)) != SPARK_STATUS_OK )
			return status;
	}
	else if ( (status = ErgoAttentionDecode(s, step, stream, L, view, full, local_v4, units, stride)) != SPARK_STATUS_OK )
		return status;
	if ( ErgoBf16(L->out, s->merged, s->partial, 0, rows, ERGO_RANK_WIDTH, ERGO_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t ErgoMxfp4MmaLaunch(uint32_t max_m_tiles, bool is_up, const ErgoScaled *w, const uint16_t *act, uint16_t *out,
	const uint32_t *gro, const uint32_t *rst, uint32_t routes, uint32_t in_dim, uint32_t out_dim, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t tile_m = max_m_tiles * 16u, tile_n = 128u;
	const uint32_t shared = 2u * tile_m * 256u + 2u * 128u * 64u + (ERGO_LOCAL_EXPERTS + 1u) * (uint32_t)sizeof(uint32_t);
	uint32_t blocks = CudaStagePersistentBlocks(sms != 0u ? sms : 48u, shared);
	const uint64_t tile_bound = ((uint64_t)routes / tile_m + ERGO_LOCAL_EXPERTS) * ((out_dim + tile_n - 1u) / tile_n);
	if ( tile_bound < blocks ) blocks = (uint32_t)tile_bound;
	const SparkGpuError err = max_m_tiles == 1u
		? (is_up ? ErgoSkl2_ergo_mxfp4_experts_m1_up_relu2_256(blocks, 1u, 1u, shared, 1u, stream, w->weight, w->scale, 0, 0, act, out, gro, rst, ERGO_LOCAL_EXPERTS, in_dim, out_dim)
			: ErgoSkl2_mimo_mxfp4_experts_m1_w2_256(blocks, 1u, 1u, shared, 1u, stream, w->weight, w->scale, 0, 0, act, out, gro, 0, ERGO_LOCAL_EXPERTS, in_dim, out_dim))
		: (is_up ? ErgoSkl2_ergo_mxfp4_experts_m4_up_relu2_256(blocks, 1u, 1u, shared, 1u, stream, w->weight, w->scale, 0, 0, act, out, gro, rst, ERGO_LOCAL_EXPERTS, in_dim, out_dim)
			: ErgoSkl2_mimo_mxfp4_experts_m4_w2_256(blocks, 1u, 1u, shared, 1u, stream, w->weight, w->scale, 0, 0, act, out, gro, 0, ERGO_LOCAL_EXPERTS, in_dim, out_dim));
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline SparkStatus ErgoDenseFfn(ErgoState *s, const ErgoFrame *frame, const ErgoLayer *L)
{
	const uint32_t rows = frame->step->rows; const uint64_t count = (uint64_t)rows * ERGO_DENSE_ROWS;
	if ( ErgoBf16(L->ffn_up, s->normed, s->dense_inter, 0, rows, ERGO_HIDDEN, ERGO_DENSE_ROWS, frame->step, frame->stream) != LM_LAUNCH_OK ||
		ErgoSkl2_ergo_relu2_bf16(LmVecBlocksC(count, ERGO_THREADS), 1u, 1u, 0u, 1u, frame->stream, s->dense_inter, s->dense_inter, count) != SPARK_GPU_SUCCESS ||
		ErgoBf16(L->ffn_down, s->dense_inter, s->partial, 0, rows, ERGO_DENSE_ROWS, ERGO_HIDDEN, frame->step, frame->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageAllReduceSum(ErgoBaseC(s), frame->stream, s->partial, rows);
}

static inline SparkStatus ErgoMoeFfn(ErgoState *s, const ErgoFrame *frame, const ErgoLayer *L)
{
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, routes = rows * ERGO_TOP_K, exact = ErgoRowExact(step);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, ERGO_TOP_K, ERGO_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (ERGO_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (ERGO_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	uint16_t *routed_partial = s->moe_ar_buf, *shared_partial = s->moe_ar_buf + (uint64_t)rows * ERGO_HIDDEN;
	SparkStatus status;
	if ( ErgoBf16(L->router, s->normed, 0, s->router_logits, rows, ERGO_HIDDEN, ERGO_EXPERTS, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routes <= 32u )
	{
		if ( ErgoSkl2_mimo_sigmoid_route_small_e256_256(1u, 1u, 1u, 0u, 1u, stream, s->router_logits, L->router_bias, rows, ERGO_EXPERTS, s->expert_first, ERGO_LOCAL_EXPERTS, step->route_fault, s->route_expert, s->route_weight, s->route_global, s->group_row_offset, s->route_packed_row, s->route_source_token, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( ErgoSkl2_mimo_sigmoid_topk_local_e256_256((rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream, s->router_logits, L->router_bias, rows, ERGO_EXPERTS, s->expert_first, ERGO_LOCAL_EXPERTS, step->route_fault, s->route_expert, s->route_weight) != SPARK_GPU_SUCCESS ||
		ErgoSkl2_mimo_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, routes, ERGO_TOP_K, ERGO_LOCAL_EXPERTS, s->group_row_offset, s->route_packed_row, s->route_source_token, s->route_global, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const bool prefill_unified = CudaStagePrefillUnified(step);
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * ERGO_LOCAL_EXPERTS + ERGO_EXPERTS - 1u) / ERGO_EXPERTS);
	if ( !prefill_unified && (exact != 0u || rows <= 64u || expected_local <= 4u * ERGO_LOCAL_EXPERTS) )
	{
		const uint32_t persistent_blocks = (step->multiprocessors != 0u ? step->multiprocessors : 48u) * 4u;
		if ( ErgoSkl2_ergo_moe_fast_up_relu2_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, L->moe_up.weight, L->moe_up.scale, s->normed, s->route_source_token, s->group_row_offset, s->expert_act, rows, ERGO_HIDDEN, ERGO_MOE_INTER, ERGO_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
			ErgoSkl2_mimo_moe_fast_w2_128(persistent_blocks, 1u, 1u, 0u, 1u, stream, L->moe_down.weight, L->moe_down.scale, s->expert_act, s->group_row_offset, s->expert_out, ERGO_MOE_INTER, ERGO_HIDDEN, ERGO_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t max_m = ((expected_local + ERGO_LOCAL_EXPERTS - 1u) / ERGO_LOCAL_EXPERTS) > 40u ? 4u : 1u;
		if ( ErgoMxfp4MmaLaunch(max_m, true, &L->moe_up, s->normed, s->expert_act, s->group_row_offset, s->route_source_token, routes, ERGO_HIDDEN, ERGO_MOE_INTER, step->multiprocessors, stream) != LM_LAUNCH_OK ||
			ErgoMxfp4MmaLaunch(max_m, false, &L->moe_down, s->expert_act, s->expert_out, s->group_row_offset, 0, routes, ERGO_MOE_INTER, ERGO_HIDDEN, step->multiprocessors, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint64_t sh_count = (uint64_t)rows * ERGO_SHARED_ROWS;
	if ( ErgoSkl2_ergo_expert_rmsnorm_packed_256(routes, 1u, 1u, 0u, 1u, stream, s->expert_out, L->expert_output_norm, s->route_global, s->group_row_offset, ERGO_LOCAL_EXPERTS, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS ||
		ErgoSkl2_ergo_moe_weighted_finalize_256(LmVecBlocksC(ERGO_HIDDEN, ERGO_THREADS), rows, 1u, 0u, 1u, stream, s->expert_out, s->route_packed_row, s->route_expert, s->route_weight, routed_partial, ERGO_TOP_K, ERGO_LOCAL_EXPERTS, ERGO_HIDDEN, ERGO_ROUTED_SCALE) != SPARK_GPU_SUCCESS ||
		ErgoBf16(L->shared_up, s->normed, s->shared_inter, 0, rows, ERGO_HIDDEN, ERGO_SHARED_ROWS, step, stream) != LM_LAUNCH_OK ||
		ErgoSkl2_ergo_relu2_bf16(LmVecBlocksC(sh_count, ERGO_THREADS), 1u, 1u, 0u, 1u, stream, s->shared_inter, s->shared_inter, sh_count) != SPARK_GPU_SUCCESS ||
		ErgoBf16(L->shared_down, s->shared_inter, shared_partial, 0, rows, ERGO_SHARED_ROWS, ERGO_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageAllReduceSum(ErgoBaseC(s), stream, s->moe_ar_buf, 2u * rows)) != SPARK_STATUS_OK )
		return status;
	if ( ErgoSkl2_ergo_shared_norm_add_bf16(rows, 1u, 1u, 0u, 1u, stream, shared_partial, L->shared_output_norm, routed_partial, s->partial, rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	ErgoState *s = (ErgoState *)model;
	ErgoFrame *f = (ErgoFrame *)frame_void;
	const CudaStageState *base = ErgoBaseC(s);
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
	const uint64_t count = (uint64_t)step->rows * ERGO_HIDDEN;
	if ( ErgoSkl2_ergo_bf16_to_f32((uint32_t)((((count + 3u) >> 2u) + 255u) / 256u), 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->residual_f32, count) != SPARK_GPU_SUCCESS ||
		ErgoSkl2_ergo_rmsnorm_f32_to_bf16(step->rows, 1u, 1u, 0u, 1u, stream, s->residual_f32, s->layers[0].input_norm, s->normed, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus ErgoStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	ErgoState *s = (ErgoState *)model;
	const ErgoFrame *f = (const ErgoFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const ErgoLayer *L = &s->layers[index];
	SparkStatus status;
	(void)queue;
	if ( index >= ERGO_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = ErgoAttention(s, f, L, L->full != 0u)) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(ErgoBaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( ErgoSkl2_ergo_post_norm_res_gate_f32(step->rows, 1u, 1u, 0u, 1u, stream, s->partial, L->post_attn_norm, L->post_attn_res_scale, s->residual_f32, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS ||
		ErgoSkl2_ergo_rmsnorm_f32_to_bf16(step->rows, 1u, 1u, 0u, 1u, stream, s->residual_f32, L->ffn_norm, s->normed, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = (index == 0u ? ErgoDenseFfn(s, f, L) : ErgoMoeFfn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( ErgoSkl2_ergo_post_norm_res_gate_f32(step->rows, 1u, 1u, 0u, 1u, stream, s->partial, L->post_ffn_norm, L->post_ffn_res_scale, s->residual_f32, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * ERGO_HIDDEN;
		if ( ErgoSkl2_ergo_f32_to_bf16_strided(((ERGO_HIDDEN >> 2u) + 255u) / 256u, step->rows, 1u, 0u, 1u, stream, s->residual_f32, dst, step->rows, ERGO_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( index + 1u < ERGO_LAYERS &&
		ErgoSkl2_ergo_rmsnorm_f32_to_bf16(step->rows, 1u, 1u, 0u, 1u, stream, s->residual_f32, s->layers[index + 1u].input_norm, s->normed, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageLayerDone(ErgoBaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus ErgoStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	if ( status != SPARK_STATUS_OK ) return status;
	ErgoState *s = (ErgoState *)model;
	const ErgoFrame *f = (const ErgoFrame *)frame_void;
	(void)queue;
	if ( ErgoSkl2_ergo_rmsnorm_f32_to_bf16(f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->residual_f32, s->head_norm, f->step->hidden_bf16, f->step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(ErgoStep, ErgoStepBegin, ErgoStepLayer, ErgoStepEnd, ErgoFrame, ERGO_LAYERS)

static inline SparkStatus ErgoKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	ErgoState *s = (ErgoState *)model;
	const uint32_t kv_elems = 2u * ERGO_KV_HEADS * ERGO_HEAD_DIM;
	return CudaStageKeepMoveTwoViewsC(ERGO_PAGE_SLOTS, ERGO_KV_SLOT_BYTES, s->sliding_views, ERGO_SLIDING_LAYERS, kv_elems,
		ERGO_KV_SLOT_BYTES, s->full_views, ERGO_FULL_LAYERS, kv_elems, ErgoBaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus ErgoTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	ErgoState *s = (ErgoState *)model;
	return CudaStageTapPlanApplyC(ERGO_TAG, "a layer output is its fp32 residual cast to bf16 after post_ffn_residual", plan, s->tap_output, ERGO_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t ErgoAccepts(const SparkStageRunnerConfiguration *cfg) { return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u; }

static inline SparkStatus ErgoConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	ErgoState *s = (ErgoState *)model;
	if ( !s || !cfg || cfg->tp_degree == 0u || cfg->tp_rank >= cfg->tp_degree || (ERGO_VOCAB % cfg->tp_degree) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = cfg->tp_rank * ERGO_LOCAL_EXPERTS;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", ERGO_HIDDEN }, { "layers", ERGO_LAYERS },
		{ "full_layers", ERGO_FULL_LAYERS }, { "vocab_rows", ERGO_VOCAB / cfg->tp_degree }, { "dense_rows", ERGO_DENSE_ROWS },
		{ "shared_rows", ERGO_SHARED_ROWS }, { "sliding_window", ERGO_WINDOW }, { "experts", ERGO_EXPERTS },
		{ "local_experts", ERGO_LOCAL_EXPERTS }, { "expert_first", expected_first }, { "top_k", ERGO_TOP_K }, { "moe_intermediate", ERGO_MOE_INTER }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(ERGO_TAG, &s->pack.pack, checks);
	if ( status == SPARK_STATUS_OK ) s->expert_first = expected_first;
	return status;
}

static inline SparkStatus ErgoShapeFn(void *model)
{
	ErgoState *s = (ErgoState *)model;
	const CudaStageState *st = ErgoBaseC(s);
	s->record_stride = CudaStageRecordStride(st->max_rows, LmGqaShardRecordFloats(ERGO_HEADS, ERGO_HEAD_DIM, st->tp_degree), ERGO_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t ErgoPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	ErgoState *s = (ErgoState *)model;
	const CudaStageState *st = ErgoBaseC(s);
	const uint64_t rows = st->max_rows, b2 = sizeof(uint16_t), width = rows * ERGO_HIDDEN * b2, routes = rows * ERGO_TOP_K;
	const uint64_t groups = ERGO_LOCAL_EXPERTS + 2u, comm = (uint64_t)st->tp_degree * s->record_stride * sizeof(float);
	const CudaStageSlice plan[] = {
		{ (void **)&s->residual_f32, rows * ERGO_HIDDEN * sizeof(float) },
		{ (void **)&s->normed, width }, { (void **)&s->partial, width }, { (void **)&s->moe_ar_buf, 2u * width },
		{ (void **)&s->attn_local, rows * ERGO_QKV_LOCAL_ROWS * b2 }, { (void **)&s->attn_gathered, rows * ERGO_FUSED_QKV * b2 },
		{ (void **)&s->query, rows * ERGO_HEADS * ERGO_HEAD_DIM * b2 }, { (void **)&s->kv_cur, rows * 2u * ERGO_HEAD_DIM * b2 },
		{ (void **)&s->send, comm }, { (void **)&s->received, comm }, { (void **)&s->merged, rows * ERGO_RANK_WIDTH * b2 },
		{ (void **)&s->dense_inter, rows * ERGO_DENSE_ROWS * b2 }, { (void **)&s->shared_inter, rows * ERGO_SHARED_ROWS * b2 },
		{ (void **)&s->rope_turns, lane == 0u ? (uint64_t)ERGO_HEAD_DIM * sizeof(float) : 0u },
		{ (void **)&s->router_logits, rows * ERGO_EXPERTS * sizeof(float) },
		{ (void **)&s->route_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_global, routes * sizeof(uint32_t) },
		{ (void **)&s->route_weight, routes * sizeof(float) }, { (void **)&s->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&s->route_packed_row, routes * sizeof(uint32_t) }, { (void **)&s->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, groups * sizeof(uint32_t) }, { (void **)&s->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&s->expert_act, routes * ERGO_MOE_INTER * b2 }, { (void **)&s->expert_out, routes * ERGO_HIDDEN * b2 },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus ErgoHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	ErgoState *s = (ErgoState *)model;
	geometry->tree_verify = 1u; geometry->head_prenormed = 1u; geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(ERGO_TAG, &s->pack.pack, ErgoBaseC(s)->tp_degree, ERGO_VOCAB, ERGO_HIDDEN, geometry, false, true, true);
}

static inline SparkStatus ErgoGlobalTensors(void *model, CudaStageTensors *t)
{ CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)ERGO_HIDDEN * sizeof(float), (const void **)&((ErgoState *)model)->head_norm, 0u); return SPARK_STATUS_OK; }

static inline void ErgoAddMxfp4(CudaStageTensors *t, const char *name, ErgoScaled *field, uint32_t rows, uint32_t cols)
{
	CudaStageTensorsAdd(t, name, "mxfp4_e2m1", SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, (uint64_t)ERGO_LOCAL_EXPERTS * rows, cols), (const void **)&field->weight, ERGO_LOCAL_EXPERTS);
	CudaStageTensorsAddScaled(t, name, ".scale", "e8m0", SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, ERGO_LOCAL_EXPERTS, rows, cols), (const void **)&field->scale, ERGO_LOCAL_EXPERTS);
}

static inline SparkStatus ErgoLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	ErgoState *s = (ErgoState *)model;
	ErgoLayer *L = &s->layers[index];
	const uint64_t H = ERGO_HIDDEN, hb = H * sizeof(float), b2 = sizeof(uint16_t);
	CudaStageTensorsAdd(t, "input_norm", "f32", hb, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_attn_norm", "f32", hb, (const void **)&L->post_attn_norm, 0u);
	CudaStageTensorsAdd(t, "post_attn_res_scale", "f32", hb, (const void **)&L->post_attn_res_scale, 0u);
	CudaStageTensorsAdd(t, "ffn_norm", "f32", hb, (const void **)&L->ffn_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_norm", "f32", hb, (const void **)&L->post_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_res_scale", "f32", hb, (const void **)&L->post_ffn_res_scale, 0u);
	CudaStageTensorsAdd(t, "q_norm", "f32", (uint64_t)ERGO_HEAD_DIM * sizeof(float), (const void **)&L->q_norm, 0u);
	CudaStageTensorsAdd(t, "k_norm", "f32", (uint64_t)ERGO_HEAD_DIM * sizeof(float), (const void **)&L->k_norm, 0u);
	CudaStageTensorsAdd(t, "attn_qkv", "bf16", (uint64_t)ERGO_QKV_LOCAL_ROWS * H * b2, (const void **)&L->qkv, ERGO_QKV_LOCAL_ROWS);
	CudaStageTensorsAdd(t, "attn_out", "bf16", H * ERGO_RANK_WIDTH * b2, (const void **)&L->out, ERGO_HIDDEN);
	if ( index == 0u )
	{
		CudaStageTensorsAdd(t, "ffn_up", "bf16", (uint64_t)ERGO_DENSE_ROWS * H * b2, (const void **)&L->ffn_up, ERGO_DENSE_ROWS);
		CudaStageTensorsAdd(t, "ffn_down", "bf16", H * ERGO_DENSE_ROWS * b2, (const void **)&L->ffn_down, ERGO_HIDDEN);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)ERGO_EXPERTS * H * b2, (const void **)&L->router, ERGO_EXPERTS);
		CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)ERGO_EXPERTS * sizeof(float), (const void **)&L->router_bias, ERGO_EXPERTS);
		ErgoAddMxfp4(t, "moe_up", &L->moe_up, ERGO_MOE_INTER, ERGO_HIDDEN);
		ErgoAddMxfp4(t, "moe_down", &L->moe_down, ERGO_HIDDEN, ERGO_MOE_INTER);
		CudaStageTensorsAdd(t, "expert_output_norm", "f32", (uint64_t)ERGO_LOCAL_EXPERTS * hb, (const void **)&L->expert_output_norm, ERGO_LOCAL_EXPERTS);
		CudaStageTensorsAdd(t, "shared_up", "bf16", (uint64_t)ERGO_SHARED_ROWS * H * b2, (const void **)&L->shared_up, ERGO_SHARED_ROWS);
		CudaStageTensorsAdd(t, "shared_down", "bf16", H * ERGO_SHARED_ROWS * b2, (const void **)&L->shared_down, ERGO_HIDDEN);
		CudaStageTensorsAdd(t, "shared_output_norm", "f32", hb, (const void **)&L->shared_output_norm, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoBindRefusal(SparkStatus status) { SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR); }

static inline SparkStatus ErgoArrange(void *model)
{
	ErgoState *s = (ErgoState *)model;
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t i = 0u; i < ERGO_LAYERS; ++i )
	{
		s->layers[i].full = ErgoIsFull(i) ? 1u : 0u;
		s->layers[i].kv_index = s->layers[i].full != 0u ? full++ : sliding++;
		s->tap_output[i] = -1;
	}
	for ( uint32_t p = 0u; p < ERGO_HEAD_DIM / 2u; ++p )
	{
		const float inv_f = 1.0f / powf(ERGO_ROPE_THETA, (float)(2u * p) / (float)ERGO_HEAD_DIM);
		const double turns = (double)inv_f / 6.283185307179586476925286766559;
		const float hi = (float)turns, lo = (float)(turns - (double)hi);
		s->rope_host[p] = hi; s->rope_host[ERGO_HEAD_DIM / 2u + p] = lo;
	}
	s->rope_uploaded = 0u;
	if ( full != ERGO_FULL_LAYERS || sliding != ERGO_SLIDING_LAYERS ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoUpload(void *model)
{
	ErgoState *s = (ErgoState *)model;
	if ( SparkGpuMemcpy(s->rope_turns, s->rope_host, sizeof(s->rope_host), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->rope_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t ErgoReportFields(const void *model, CudaStageReportField *fields)
{
	const ErgoState *s = (const ErgoState *)model;
	const CudaStageState *st = ErgoBaseC(s);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "expert_first", s->expert_first }, { "record_stride", s->record_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void ErgoLaneSharedCopy(void *to_void, const void *from_void)
{
	ErgoState *to = (ErgoState *)to_void;
	const ErgoState *from = (const ErgoState *)from_void;
	to->rope_turns = from->rope_turns; to->rope_uploaded = from->rope_uploaded;
	memcpy(to->rope_host, from->rope_host, sizeof(to->rope_host));
	to->tap_slab = from->tap_slab; to->tap_stride = from->tap_stride;
	memcpy(to->tap_output, from->tap_output, sizeof(to->tap_output));
	ErgoBase(to)->kv_error = ErgoBaseC(from)->kv_error;
}

static const CudaStageKvViewDesc kErgoKv[2] = {
	{ 0u, ERGO_SLIDING_LAYERS, 0u, ERGO_PAGE_SLOTS, ERGO_KV_PAGE_BYTES, ERGO_KV_SLOT_BYTES, 0u, offsetof(ErgoState, sliding_views), 0 },
	{ 1u, ERGO_FULL_LAYERS, 0u, ERGO_PAGE_SLOTS, ERGO_KV_PAGE_BYTES, ERGO_KV_SLOT_BYTES, 0u, offsetof(ErgoState, full_views), 0 }
};

static const SparkGpuStageSpec kErgoSpec = {
	ERGO_TAG, ERGO_REPORT_TAG, 0, ERGO_TP, ERGO_HIDDEN, ERGO_VOCAB, ERGO_LAYERS, ERGO_EPSILON,
	ERGO_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(ErgoState), SPARK_STATUS_UNSUPPORTED, kErgoKv, 2u,
	ErgoAccepts, 0, ErgoConfigCheck, ErgoShapeFn, ErgoPlan, ErgoHead, ErgoGlobalTensors, ErgoLayerTensors, 0, ErgoBindRefusal,
	ErgoArrange, ErgoUpload, 0, 0, ErgoReportFields, 0, 0, ErgoLaneSharedCopy, 0, 0
};

static inline SparkStatus ErgoOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{ return SparkGpuStageOpen(&kErgoSpec, request, model, geometry); }
