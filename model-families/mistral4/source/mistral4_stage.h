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
#include "sparkpipe/spark_mistral4_model.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_mistral4_embedded.h"

#define M4_TP MISTRAL4_1T_TP_DEGREE
#define M4_HIDDEN SPARK_MISTRAL4_MODEL_HIDDEN
#define M4_LAYERS SPARK_MISTRAL4_MODEL_LAYERS
#define M4_UNIQUE_KV SPARK_MISTRAL4_MODEL_UNIQUE_KV_LAYERS
#define M4_INDEX_LAYERS SPARK_MISTRAL4_MODEL_INDEX_LAYERS
#define M4_VOCAB SPARK_MISTRAL4_MODEL_VOCAB
#define M4_HEADS SPARK_MISTRAL4_MODEL_HEADS
#define M4_LOCAL_HEADS (M4_HEADS / M4_TP)
#define M4_HEAD_DIM SPARK_MISTRAL4_MODEL_HEAD_DIM
#define M4_LATENT SPARK_MISTRAL4_MODEL_LATENT
#define M4_QK_NOPE_ROPE SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE
#define M4_QK_NOPE_NOPE SPARK_MISTRAL4_MODEL_QK_NOPE_NOPE
#define M4_QK_ROPE SPARK_MISTRAL4_MODEL_QK_ROPE
#define M4_V_DIM SPARK_MISTRAL4_MODEL_V_HEAD_DIM
#define M4_SLOT SPARK_MISTRAL4_MODEL_SLOT
#define M4_DENSE_INTER SPARK_MISTRAL4_MODEL_DENSE_INTER
#define M4_MOE_INTER SPARK_MISTRAL4_MODEL_MOE_INTER
#define M4_SHARED_INTER SPARK_MISTRAL4_MODEL_SHARED_INTER
#define M4_EXPERTS SPARK_MISTRAL4_MODEL_EXPERTS
#define M4_LOCAL_EXPERTS (M4_EXPERTS / M4_TP)
#define M4_TOP_K SPARK_MISTRAL4_MODEL_TOP_K
#define M4_INDEX_HEADS SPARK_MISTRAL4_MODEL_INDEX_HEADS
#define M4_INDEX_DIM SPARK_MISTRAL4_MODEL_INDEX_DIM
#define M4_INDEX_WIDTH (M4_INDEX_HEADS * M4_INDEX_DIM)
#define M4_INDEX_TOPK SPARK_MISTRAL4_MODEL_INDEX_TOPK
#define M4_PAGE_SLOTS SPARK_MISTRAL4_MODEL_PAGE_SLOTS
#define M4_KV_SLOT_BYTES SPARK_MISTRAL4_MODEL_KV_SLOT_BYTES
#define M4_KV_PAGE_BYTES (M4_KV_SLOT_BYTES * M4_PAGE_SLOTS)
#define M4_INDEX_SLOT_BYTES SPARK_MISTRAL4_MODEL_INDEX_SLOT_BYTES
#define M4_INDEX_PAGE_BYTES (M4_INDEX_SLOT_BYTES * M4_PAGE_SLOTS)
#define M4_FP8_BLOCK 128u
#define M4_SELECT_CHUNK 256u
#define M4_THREADS 256u
#define M4_EPS SPARK_MISTRAL4_MODEL_RMS_EPS
#define M4_INDEX_EPS SPARK_MISTRAL4_MODEL_INDEX_EPS
#define M4_QK_SCALE 0.08838834764831845f
#define M4_IDX_WSCALE 0.015625f
#define M4_TAG "sparkpipe_mistral4"
#define M4_REPORT_TAG "MISTRAL4-STATE"

typedef struct M4Fp8 { const void *weight, *scale; } M4Fp8;
typedef struct M4Exp { const uint8_t *weight, *scale; } M4Exp;

typedef struct M4Layer
{
	const uint16_t *input_norm, *post_norm, *kv_a, *kv_norm, *uk, *uv;
	const uint16_t *idx_q_norm, *idx_q_bias, *idx_k, *idx_weights, *router;
	const float *ss_s, *ss_b, *idx_k_norm, *idx_k_bias, *idx_ss_s, *idx_ss_b;
	M4Fp8 q, out, idx_q, ffn_gate_up, ffn_down, shared_gate_up, shared_down;
	M4Exp moe_w1, moe_w3, moe_w2;
	uint32_t is_nope, kv_shared, kv_slot, has_idx, idx_slot;
} M4Layer;

typedef struct M4State
{
	CudaStagePackStateC pack;
	uint32_t expert_codec, dense_rows, shared_rows, expert_first, context_capacity, local_capacity, bitmap_words, indexing_units_max, collective_capacity;
	uint64_t partial_stride, tap_stride;
	const float *inv_freq;
	M4Layer layers[M4_LAYERS];
	int16_t tap_output[M4_LAYERS];
	uint16_t *tap_slab, *normed, *partial, *q, *query, *kv, *gathered, *latent, *value;
	uint16_t *idx_q_in, *idx_q, *idx_k, *gate_up, *inter, *router_logits, *expert_act, *expert_out, *shared_gu, *shared_act, *shared_out;
	float *send, *received, *idx_weights, *idx_scores, *route_weight, *packed_weight;
	uint32_t *idx_bitmaps, *selected, *split_positions, *split_offsets, *gather_seq, *gather_offset, *gather_context;
	uint32_t *route_expert, *route_global, *packed_expert, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView kv_views[M4_UNIQUE_KV], idx_views[M4_INDEX_LAYERS];
} M4State;

typedef struct M4Frame { const SparkStageRunnerStep *step; SparkGpuStream stream; } M4Frame;

static inline CudaStageState *M4Base(M4State *s) { return &s->pack.base; }
static inline const CudaStageState *M4BaseC(const M4State *s) { return &s->pack.base; }
static inline uint32_t M4RowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline int32_t M4Fp8Linear(const M4Fp8 *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = M4RowExact(step);
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= 2048u)));
	const LmScaleTensor sc = LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_dim, in_dim, 1u, M4_FP8_BLOCK);
	return LmLinearDispatchC(LM_FMT_FP8, w->weight, sc, src, dst, 0, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline int32_t M4Bf16Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = M4RowExact(step);
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (dst_f32 == 0 && rows > 8u && out_dim >= 4096u)));
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline SparkStatus M4MergeChunked(M4State *s, SparkKvShard shard, const void *cands, uint64_t rank_stride, uint32_t keep,
	const SparkStageRunnerStep *step, uint32_t row_off, uint32_t row_cnt, uint32_t *dst_sel, SparkGpuStream stream)
{
	for ( uint32_t first = 0u; first < row_cnt; first += M4_SELECT_CHUNK )
	{
		const uint32_t count = row_cnt - first < M4_SELECT_CHUNK ? row_cnt - first : M4_SELECT_CHUNK;
		if ( LmIndexSelectMergeLaunchC((const uint8_t *)cands + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES, rank_stride, shard, keep,
				step->sequence_of_row + row_off + first, step->context_length, step->positions + row_off + first, M4_INDEX_TOPK, M4_INDEX_TOPK, count,
				s->bitmap_words, s->idx_bitmaps, dst_sel + (uint64_t)first * M4_INDEX_TOPK, M4Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4RunIndexerProj(M4State *s, const M4Layer *L, const SparkStageRunnerStep *step, SparkGpuStream stream, bool host_dense)
{
	const uint32_t rows = step->rows, exact = M4RowExact(step);
	const bool prefill = CudaStagePrefillUnified(step);
	if ( M4Bf16Linear(L->idx_k, s->normed, s->idx_k, 0, rows, M4_HIDDEN, M4_INDEX_DIM, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( host_dense ) return SPARK_STATUS_OK;
	if ( Mistral4Skl2_m4_layernorm_bf16_256(rows, 1u, 1u, 0u, 1u, stream, s->normed, L->idx_q_norm, L->idx_q_bias, s->idx_q_in, rows, M4_HIDDEN, M4_INDEX_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !prefill && (rows <= 8u || exact != 0u) )
	{
		if ( Mistral4Skl2_glm52_index_q_exact_skip_fp8_128((M4_INDEX_WIDTH + 7u) / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream,
				L->idx_q.weight, L->idx_q.scale, s->idx_q_in, s->idx_q, step->sequence_of_row, step->context_length, step->positions, rows, M4_HIDDEN, M4_INDEX_WIDTH, M4_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( !prefill && exact == 0u && rows <= 64u )
	{
		if ( Mistral4Skl2_hy4_index_q_mma_skip_fp8_256(M4_INDEX_WIDTH / 64u, (rows + 15u) / 16u, 1u, 0u, 1u, stream,
				L->idx_q.weight, L->idx_q.scale, s->idx_q_in, s->idx_q, step->sequence_of_row, step->context_length, step->positions, rows, M4_HIDDEN, M4_INDEX_WIDTH, M4_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( M4Fp8Linear(&L->idx_q, s->idx_q_in, s->idx_q, rows, M4_HIDDEN, M4_INDEX_WIDTH, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !prefill && (rows <= 64u || exact != 0u) )
	{
		if ( Mistral4Skl2_glm52_index_head_skip_256(M4_INDEX_HEADS, (rows + 7u) / 8u, 1u, 0u, 1u, stream,
				L->idx_weights, s->normed, s->idx_weights, step->sequence_of_row, step->context_length, step->positions, rows, M4_HIDDEN, M4_INDEX_HEADS, M4_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( M4Bf16Linear(L->idx_weights, s->normed, 0, s->idx_weights, rows, M4_HIDDEN, M4_INDEX_HEADS, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#include "mistral4_stage_attn_helpers.h"

static inline SparkStatus M4Attention(M4State *s, const M4Frame *f, const M4Layer *L, uint32_t layer_idx) {
    M4AttnCtx c;
    SparkStatus status;

    (void)layer_idx;
    MaInitCtx(&c, s, f, L);
    if (c.base->kv_attached == 0u || c.partial_stride > s->partial_stride) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = MaPrepQkv(&c);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = MaPrepIdx(&c);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = MaPrepQuery(&c);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (c.use_gather) {
        status = MaGatherAttend(&c);
    } else {
        status = MaShardAttend(&c);
    }
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return MaRunValue(&c);
}

static inline SparkStatus M4DenseFfn(M4State *s, const M4Frame *f, const M4Layer *L)
{
	if ( M4Fp8Linear(&L->ffn_gate_up, s->normed, s->gate_up, f->step->rows, M4_HIDDEN, 2u * s->dense_rows, f->step, f->stream) != LM_LAUNCH_OK ||
		Mistral4Skl2_ling_silu_mul_limit_256(f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->gate_up, s->inter, s->dense_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS ||
		M4Fp8Linear(&L->ffn_down, s->inter, s->partial, f->step->rows, s->dense_rows, M4_HIDDEN, f->step, f->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4RunNvfp4Experts(M4State *s, const M4Layer *L, uint32_t rows, uint32_t routes, SparkGpuStream stream)
{
	const uint32_t mean = (routes + M4_EXPERTS - 1u) / M4_EXPERTS;
	if ( rows > LM_SKINNY_ROWS_WIDE || mean > 2u )
	{
		static const uint32_t kU[3] = { MISTRAL4SKL2_moe_nvfp4_w1w3_m16, MISTRAL4SKL2_moe_nvfp4_w1w3_m32, MISTRAL4SKL2_moe_nvfp4_w1w3_m48 };
		static const uint32_t kD[3] = { MISTRAL4SKL2_moe_nvfp4_w2_m16, MISTRAL4SKL2_moe_nvfp4_w2_m32, MISTRAL4SKL2_moe_nvfp4_w2_m48 };
		const uint32_t mi = rows <= 128u ? 0u : (rows < 512u ? 1u : 2u);
		const SparkGpuArg ua[12] = { SparkGpuArgP(L->moe_w1.weight), SparkGpuArgP(L->moe_w1.scale), SparkGpuArgP(L->moe_w3.weight), SparkGpuArgP(L->moe_w3.scale), SparkGpuArgP(s->normed), SparkGpuArgP(s->packed_weight), SparkGpuArgP(s->expert_act), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->route_source_token), SparkGpuArgU32(M4_LOCAL_EXPERTS), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_MOE_INTER) };
		const SparkGpuArg da[12] = { SparkGpuArgP(L->moe_w2.weight), SparkGpuArgP(L->moe_w2.scale), SparkGpuArgP(0), SparkGpuArgP(0), SparkGpuArgP(s->expert_act), SparkGpuArgP(0), SparkGpuArgP(s->expert_out), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(0), SparkGpuArgU32(M4_LOCAL_EXPERTS), SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_HIDDEN) };
		if ( Mistral4Skl2LaunchArgs(kU[mi], M4_LOCAL_EXPERTS * (M4_MOE_INTER / 64u), 1u, 1u, 256u, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
			Mistral4Skl2LaunchArgs(kD[mi], M4_LOCAL_EXPERTS * (M4_HIDDEN / 128u), 1u, 1u, 256u, 1u, 0u, stream, da, 12u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint32_t sg = rows == 1u ? 1u : 0u, gy = sg ? routes : M4_LOCAL_EXPERTS;
	const uint32_t kU = sg ? (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w1w3_single_l32 : (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w1w3_batched_l32;
	const uint32_t kD = sg ? (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w2_single_l32 : (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w2_batched_l32;
	const SparkGpuArg ua[12] = { SparkGpuArgP(L->moe_w1.weight), SparkGpuArgP(L->moe_w1.scale), SparkGpuArgP(L->moe_w3.weight), SparkGpuArgP(L->moe_w3.scale), SparkGpuArgP(s->normed), SparkGpuArgP(s->packed_weight), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(sg ? s->packed_expert : s->route_source_token), SparkGpuArgP(s->expert_act), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_LOCAL_EXPERTS) };
	const SparkGpuArg ds[9] = { SparkGpuArgP(L->moe_w2.weight), SparkGpuArgP(L->moe_w2.scale), SparkGpuArgP(s->expert_act), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->packed_expert), SparkGpuArgP(s->expert_out), SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_LOCAL_EXPERTS) };
	const SparkGpuArg db[8] = { SparkGpuArgP(L->moe_w2.weight), SparkGpuArgP(L->moe_w2.scale), SparkGpuArgP(s->expert_act), SparkGpuArgP(s->group_row_offset), SparkGpuArgP(s->expert_out), SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_LOCAL_EXPERTS) };
	if ( Mistral4Skl2LaunchArgs(kU, M4_MOE_INTER / 8u, gy, 1u, 256u, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
		Mistral4Skl2LaunchArgs(kD, M4_HIDDEN / 32u, gy, 1u, 256u, 1u, 0u, stream, sg ? ds : db, sg ? 9u : 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4RunMxfp4Experts(M4State *s, const M4Layer *L, const SparkStageRunnerStep *step, uint32_t rows, uint32_t routes, SparkGpuStream stream)
{
	const uint32_t sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * M4_LOCAL_EXPERTS + M4_EXPERTS - 1u) / M4_EXPERTS);
	if ( !CudaStagePrefillUnified(step) && (M4RowExact(step) != 0u || rows <= 64u || expected_local <= 4u * M4_LOCAL_EXPERTS) )
	{
		if ( Mistral4Skl2_mimo_moe_fast_w1w3_silu_128(sms * 4u, 1u, 1u, 0u, 1u, stream, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, s->normed, s->route_source_token, s->group_row_offset, s->expert_act, rows, M4_HIDDEN, M4_MOE_INTER, M4_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
			Mistral4Skl2_mimo_moe_fast_w2_128(sms * 4u, 1u, 1u, 0u, 1u, stream, L->moe_w2.weight, L->moe_w2.scale, s->expert_act, s->group_row_offset, s->expert_out, M4_MOE_INTER, M4_HIDDEN, M4_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint32_t max_m = ((expected_local + M4_LOCAL_EXPERTS - 1u) / M4_LOCAL_EXPERTS) > 40u ? 4u : 1u;
	const uint32_t tile_m = max_m * 16u, shared = 2u * tile_m * 256u + 2u * 128u * 64u + (M4_LOCAL_EXPERTS + 1u) * (uint32_t)sizeof(uint32_t);
	uint32_t b1 = CudaStagePersistentBlocks(sms, shared), b2 = b1;
	const uint64_t tb1 = ((uint64_t)routes / tile_m + M4_LOCAL_EXPERTS) * (M4_MOE_INTER / 64u), tb2 = ((uint64_t)routes / tile_m + M4_LOCAL_EXPERTS) * (M4_HIDDEN / 128u);
	if ( tb1 < b1 ) b1 = (uint32_t)tb1;
	if ( tb2 < b2 ) b2 = (uint32_t)tb2;
	const SparkGpuError e1 = max_m == 1u
		? Mistral4Skl2_mimo_mxfp4_experts_m1_w13_256(b1, 1u, 1u, shared, 1u, stream, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, s->normed, s->expert_act, s->group_row_offset, s->route_source_token, M4_LOCAL_EXPERTS, M4_HIDDEN, M4_MOE_INTER)
		: Mistral4Skl2_mimo_mxfp4_experts_m4_w13_256(b1, 1u, 1u, shared, 1u, stream, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, s->normed, s->expert_act, s->group_row_offset, s->route_source_token, M4_LOCAL_EXPERTS, M4_HIDDEN, M4_MOE_INTER);
	const SparkGpuError e2 = max_m == 1u
		? Mistral4Skl2_mimo_mxfp4_experts_m1_w2_256(b2, 1u, 1u, shared, 1u, stream, L->moe_w2.weight, L->moe_w2.scale, 0, 0, s->expert_act, s->expert_out, s->group_row_offset, 0, M4_LOCAL_EXPERTS, M4_MOE_INTER, M4_HIDDEN)
		: Mistral4Skl2_mimo_mxfp4_experts_m4_w2_256(b2, 1u, 1u, shared, 1u, stream, L->moe_w2.weight, L->moe_w2.scale, 0, 0, s->expert_act, s->expert_out, s->group_row_offset, 0, M4_LOCAL_EXPERTS, M4_MOE_INTER, M4_HIDDEN);
	if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4MoeFfn(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, routes = rows * M4_TOP_K;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, M4_TOP_K, M4_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (M4_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N, n_down = (M4_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	SparkStatus status;
	if ( M4Bf16Linear(L->router, s->normed, s->router_logits, 0, rows, M4_HIDDEN, M4_EXPERTS, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routes <= 32u )
	{
		if ( Mistral4Skl2_moe_route_small_256(1u, 1u, 1u, 0u, 1u, stream, s->router_logits, rows, M4_EXPERTS, M4_TOP_K, s->expert_first, M4_LOCAL_EXPERTS, step->route_fault, s->route_expert, s->route_weight, s->route_global, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( Mistral4Skl2_moe_softmax_topk_local_256(rows, 1u, 1u, 0u, 1u, stream, s->router_logits, M4_EXPERTS, M4_TOP_K, s->expert_first, M4_LOCAL_EXPERTS, step->route_fault, s->route_expert, s->route_weight, s->route_global) != SPARK_GPU_SUCCESS ||
		Mistral4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, s->route_weight, routes, M4_TOP_K, M4_LOCAL_EXPERTS + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( M4Fp8Linear(&L->shared_gate_up, s->normed, s->shared_gu, rows, M4_HIDDEN, 2u * s->shared_rows, step, stream) != LM_LAUNCH_OK ||
		Mistral4Skl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, s->shared_gu, s->shared_act, s->shared_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS ||
		M4Fp8Linear(&L->shared_down, s->shared_act, s->shared_out, rows, s->shared_rows, M4_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const bool is_nvfp4 = s->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	status = is_nvfp4 ? M4RunNvfp4Experts(s, L, rows, routes, stream) : M4RunMxfp4Experts(s, L, step, rows, routes, stream);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( Mistral4Skl2_ling_moe_local_finalize_256(LmVecBlocksC(M4_HIDDEN, M4_THREADS), rows, 1u, 0u, 1u, stream,
			s->expert_out, s->route_packed_row, s->route_expert, is_nvfp4 ? (const float *)0 : s->route_weight, s->shared_out, s->partial, M4_TOP_K, M4_LOCAL_EXPERTS, M4_HIDDEN, is_nvfp4 ? 0u : 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	M4State *s = (M4State *)model;
	M4Frame *f = (M4Frame *)frame_void;
	const CudaStageState *base = M4BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)queue;
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	f->step = step; f->stream = stream;
	if ( Mistral4Skl2_bf16_rmsnorm_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->layers[0].input_norm, s->normed, M4_HIDDEN, M4_HIDDEN, M4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus M4StepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	M4State *s = (M4State *)model;
	const M4Frame *f = (const M4Frame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const M4Layer *L = &s->layers[index];
	SparkStatus status;
	(void)queue;
	if ( index >= M4_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = M4Attention(s, f, L, index)) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(M4BaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( Mistral4Skl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->partial, L->post_norm, step->hidden_bf16, s->normed, M4_HIDDEN, M4_HIDDEN, M4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = (index == 0u ? M4DenseFfn(s, f, L) : M4MoeFfn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(M4BaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	const uint16_t *next_w = (index + 1u < M4_LAYERS) ? s->layers[index + 1u].input_norm : s->layers[0].input_norm;
	if ( Mistral4Skl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->partial, next_w, step->hidden_bf16, s->normed, M4_HIDDEN, M4_HIDDEN, M4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * M4_HIDDEN;
		if ( Mistral4Skl2_m4_tap_copy_bf16_256(((M4_HIDDEN >> 3u) + M4_THREADS - 1u) / M4_THREADS, step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, dst, step->rows, M4_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(M4BaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus M4StepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	(void)model; (void)frame_void; (void)queue;
	return status;
}

CUDA_STAGE_DEFINE_STEP(M4Step, M4StepBegin, M4StepLayer, M4StepEnd, M4Frame, M4_LAYERS)

static inline SparkStatus M4KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	M4State *s = (M4State *)model;
	return CudaStageKeepMoveTwoViewsC(M4_PAGE_SLOTS, M4_KV_SLOT_BYTES, s->kv_views, M4_UNIQUE_KV, M4_SLOT,
		M4_INDEX_SLOT_BYTES, s->idx_views, M4_INDEX_LAYERS, M4_INDEX_DIM, M4BaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus M4TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	M4State *s = (M4State *)model;
	return CudaStageTapPlanApplyC(M4_TAG, "a layer output is its bf16 residual after the ffn residual add", plan, s->tap_output, M4_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t M4Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus M4ConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	M4State *s = (M4State *)model;
	if ( !s || !cfg || cfg->tp_degree == 0u || cfg->tp_rank >= cfg->tp_degree || (M4_VOCAB % cfg->tp_degree) != 0u || (M4_DENSE_INTER % cfg->tp_degree) != 0u || (M4_SHARED_INTER % cfg->tp_degree) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = cfg->tp_rank * M4_LOCAL_EXPERTS;
	SparkNamedPackEntry entry;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", M4_HIDDEN }, { "layers", M4_LAYERS },
		{ "unique_kv_layers", M4_UNIQUE_KV }, { "index_layers", M4_INDEX_LAYERS }, { "vocab_rows", M4_VOCAB / cfg->tp_degree },
		{ "dense_rows", M4_DENSE_INTER / cfg->tp_degree }, { "shared_rows", M4_SHARED_INTER / cfg->tp_degree },
		{ "experts", M4_EXPERTS }, { "local_experts", M4_LOCAL_EXPERTS }, { "expert_first", expected_first },
		{ "top_k", M4_TOP_K }, { "moe_intermediate", M4_MOE_INTER }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(M4_TAG, &s->pack.pack, checks);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( SparkNamedPackEntryLoad(&s->pack.pack, "layers.1.moe_w1", &entry) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( strcmp(entry.kind, "nvfp4_e2m1") == 0 ) s->expert_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	else if ( strcmp(entry.kind, "mxfp4_e2m1") == 0 ) s->expert_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	else SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	s->dense_rows = M4_DENSE_INTER / cfg->tp_degree;
	s->shared_rows = M4_SHARED_INTER / cfg->tp_degree;
	s->expert_first = expected_first;
	s->context_capacity = cfg->kv_pages_per_sequence * M4_PAGE_SLOTS;
	s->collective_capacity = cfg->device_collective != 0 ? cfg->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4ShapeFn(void *model)
{
	M4State *s = (M4State *)model;
	const CudaStageState *st = M4BaseC(s);
	const uint64_t unit_bytes = (uint64_t)M4_HIDDEN * sizeof(uint16_t);
	s->local_capacity = ((s->context_capacity + st->tp_degree - 1u) / st->tp_degree + 63u) / 64u * 64u;
	s->context_capacity = (s->context_capacity + 63u) / 64u * 64u;
	if ( s->local_capacity < M4_INDEX_TOPK ) s->local_capacity = M4_INDEX_TOPK;
	if ( s->context_capacity < M4_INDEX_TOPK ) s->context_capacity = M4_INDEX_TOPK;
	s->bitmap_words = LmIndexSelectBitmapWords(s->context_capacity);
	s->indexing_units_max = (uint32_t)(((uint64_t)st->max_rows * M4_LOCAL_HEADS * M4_SLOT * sizeof(uint16_t) + (uint64_t)st->max_rows * M4_INDEX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
	s->partial_stride = CudaStageRecordStride(st->max_rows, (uint64_t)M4_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(M4_LATENT), M4_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t M4Plan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	M4State *s = (M4State *)model;
	const CudaStageState *st = M4BaseC(s);
	const uint64_t rows = st->max_rows, b2 = sizeof(uint16_t), width = rows * M4_HIDDEN * b2, routes = rows * M4_TOP_K;
	const uint64_t deg = st->tp_degree, groups = M4_LOCAL_EXPERTS + 2u;
	const uint64_t comm_min = deg * s->partial_stride * sizeof(float);
	const uint64_t cand_min = ((rows + deg - 1u) / deg) * deg * M4_INDEX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t comm = comm_min > cand_min ? comm_min : cand_min;
	const uint64_t q_bytes = rows * M4_LOCAL_HEADS * M4_SLOT * b2 + rows * M4_INDEX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t gather_bytes = (uint64_t)s->indexing_units_max * M4_HIDDEN * b2;
	const uint64_t gathered_sz = deg * q_bytes > gather_bytes ? deg * q_bytes : gather_bytes;
	(void)lane;
	const CudaStageSlice plan[] = {
		{ (void **)&s->normed, width }, { (void **)&s->partial, width },
		{ (void **)&s->q, rows * M4_LOCAL_HEADS * M4_HEAD_DIM * b2 },
		{ (void **)&s->query, q_bytes }, { (void **)&s->kv, rows * M4_SLOT * b2 },
		{ (void **)&s->gathered, gathered_sz }, { (void **)&s->latent, rows * M4_LOCAL_HEADS * M4_LATENT * b2 },
		{ (void **)&s->value, rows * M4_LOCAL_HEADS * M4_V_DIM * b2 },
		{ (void **)&s->idx_q_in, width }, { (void **)&s->idx_q, rows * M4_INDEX_WIDTH * b2 },
		{ (void **)&s->idx_k, rows * M4_INDEX_DIM * b2 }, { (void **)&s->idx_weights, rows * M4_INDEX_HEADS * sizeof(float) },
		{ (void **)&s->idx_scores, rows * s->local_capacity * sizeof(float) },
		{ (void **)&s->idx_bitmaps, (uint64_t)M4_SELECT_CHUNK * s->bitmap_words * sizeof(uint32_t) },
		{ (void **)&s->selected, ((rows + deg - 1u) / deg) * deg * M4_INDEX_TOPK * sizeof(uint32_t) },
		{ (void **)&s->split_positions, ((rows + deg - 1u) / deg) * deg * M4_INDEX_TOPK * sizeof(uint32_t) },
		{ (void **)&s->split_offsets, rows * (deg + 1u) * sizeof(uint32_t) },
		{ (void **)&s->gather_seq, sizeof(uint32_t) }, { (void **)&s->gather_offset, (uint64_t)st->slots * sizeof(uint32_t) }, { (void **)&s->gather_context, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&s->send, comm }, { (void **)&s->received, comm },
		{ (void **)&s->gate_up, rows * 2u * s->dense_rows * b2 }, { (void **)&s->inter, rows * s->dense_rows * b2 },
		{ (void **)&s->router_logits, rows * M4_EXPERTS * b2 },
		{ (void **)&s->route_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_global, routes * sizeof(uint32_t) },
		{ (void **)&s->packed_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_weight, routes * sizeof(float) },
		{ (void **)&s->packed_weight, routes * sizeof(float) }, { (void **)&s->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&s->route_packed_row, routes * sizeof(uint32_t) }, { (void **)&s->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, groups * sizeof(uint32_t) }, { (void **)&s->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&s->expert_act, routes * M4_MOE_INTER * b2 }, { (void **)&s->expert_out, routes * M4_HIDDEN * b2 },
		{ (void **)&s->shared_gu, rows * 2u * s->shared_rows * b2 }, { (void **)&s->shared_act, rows * s->shared_rows * b2 },
		{ (void **)&s->shared_out, width },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus M4Head(void *model, SparkStageRunnerModelGeometry *geometry)
{
	M4State *s = (M4State *)model;
	geometry->tree_verify = 1u;
	geometry->logit_softcap = SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(M4_TAG, &s->pack.pack, M4BaseC(s)->tp_degree, M4_VOCAB, M4_HIDDEN, geometry, false, false, true);
}

static inline SparkStatus M4GlobalTensors(void *model, CudaStageTensors *t)
{
	M4State *s = (M4State *)model;
	CudaStageTensorsAdd(t, "lerope_inv_freq", "f32", (uint64_t)(M4_QK_ROPE / 2u) * sizeof(float), (const void **)&s->inv_freq, 0u);
	return SPARK_STATUS_OK;
}

static inline void M4AddExpert(const M4State *s, CudaStageTensors *t, const char *name, M4Exp *f, uint32_t rows, uint32_t cols)
{
	const bool nv = s->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	const uint32_t c = s->expert_codec;
	CudaStageTensorsAdd(t, name, nv ? "nvfp4_e2m1" : "mxfp4_e2m1", SparkWeightCodecPayloadBytes(c, (uint64_t)M4_LOCAL_EXPERTS * rows, cols), (const void **)&f->weight, M4_LOCAL_EXPERTS);
	CudaStageTensorsAddScaled(t, name, ".scale", nv ? "ue4m3_f32_global" : "e8m0", SparkWeightCodecScaleBytes(c, M4_LOCAL_EXPERTS, rows, cols), (const void **)&f->scale, nv ? 0u : M4_LOCAL_EXPERTS);
}

static inline SparkStatus M4LayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	M4State *s = (M4State *)model;
	M4Layer *L = &s->layers[index];
	const uint32_t is_nope = SparkMistral4IsNope(index), kv_sh = SparkMistral4IsKvShared(index), has_idx = SparkMistral4HasFullIndexer(index);
	const uint32_t qk_nope = is_nope != 0u ? M4_QK_NOPE_NOPE : M4_QK_NOPE_ROPE;
	const uint64_t H = M4_HIDDEN, b2 = sizeof(uint16_t);
	CudaStageTensorsAdd(t, "input_norm", "bf16", H * b2, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", H * b2, (const void **)&L->post_norm, 0u);
	CudaStageTensorsAddFp8Block(t, "attn_q", (uint64_t)M4_LOCAL_HEADS * M4_HEAD_DIM, M4_HIDDEN, M4_FP8_BLOCK, &L->q.weight, &L->q.scale, 0u);
	CudaStageTensorsAdd(t, "attn_ssmax_s", "f32", (uint64_t)M4_LOCAL_HEADS * sizeof(float), (const void **)&L->ss_s, 0u);
	CudaStageTensorsAdd(t, "attn_ssmax_b", "f32", (uint64_t)M4_LOCAL_HEADS * sizeof(float), (const void **)&L->ss_b, 0u);
	if ( kv_sh == 0u )
	{
		CudaStageTensorsAdd(t, "attn_kv_a", "bf16", (uint64_t)(is_nope != 0u ? M4_LATENT : M4_SLOT) * H * b2, (const void **)&L->kv_a, 0u);
		CudaStageTensorsAdd(t, "attn_kv_norm", "bf16", (uint64_t)M4_LATENT * b2, (const void **)&L->kv_norm, 0u);
	}
	CudaStageTensorsAdd(t, "attn_uk", "bf16", (uint64_t)M4_LOCAL_HEADS * M4_LATENT * qk_nope * b2, (const void **)&L->uk, 0u);
	CudaStageTensorsAdd(t, "attn_uv", "bf16", (uint64_t)M4_LOCAL_HEADS * M4_V_DIM * M4_LATENT * b2, (const void **)&L->uv, 0u);
	CudaStageTensorsAddFp8Block(t, "attn_out", M4_HIDDEN, M4_LOCAL_HEADS * M4_V_DIM, M4_FP8_BLOCK, &L->out.weight, &L->out.scale, 0u);
	if ( has_idx != 0u )
	{
		CudaStageTensorsAdd(t, "index_q_in_norm", "bf16", H * b2, (const void **)&L->idx_q_norm, 0u);
		CudaStageTensorsAdd(t, "index_q_in_bias", "bf16", H * b2, (const void **)&L->idx_q_bias, 0u);
		CudaStageTensorsAddFp8Block(t, "index_q", M4_INDEX_WIDTH, M4_HIDDEN, M4_FP8_BLOCK, &L->idx_q.weight, &L->idx_q.scale, 0u);
		CudaStageTensorsAdd(t, "index_k", "bf16", (uint64_t)M4_INDEX_DIM * H * b2, (const void **)&L->idx_k, 0u);
		CudaStageTensorsAdd(t, "index_k_norm", "f32", (uint64_t)M4_INDEX_DIM * sizeof(float), (const void **)&L->idx_k_norm, 0u);
		CudaStageTensorsAdd(t, "index_k_bias", "f32", (uint64_t)M4_INDEX_DIM * sizeof(float), (const void **)&L->idx_k_bias, 0u);
		CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)M4_INDEX_HEADS * H * b2, (const void **)&L->idx_weights, 0u);
		CudaStageTensorsAdd(t, "index_ssmax_s", "f32", (uint64_t)M4_INDEX_HEADS * sizeof(float), (const void **)&L->idx_ss_s, 0u);
		CudaStageTensorsAdd(t, "index_ssmax_b", "f32", (uint64_t)M4_INDEX_HEADS * sizeof(float), (const void **)&L->idx_ss_b, 0u);
	}
	if ( index == 0u )
	{
		CudaStageTensorsAddFp8Block(t, "ffn_gate_up", 2u * (uint64_t)s->dense_rows, M4_HIDDEN, M4_FP8_BLOCK, &L->ffn_gate_up.weight, &L->ffn_gate_up.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "ffn_down", M4_HIDDEN, s->dense_rows, M4_FP8_BLOCK, &L->ffn_down.weight, &L->ffn_down.scale, 0u);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)M4_EXPERTS * H * b2, (const void **)&L->router, 0u);
		CudaStageTensorsAddFp8Block(t, "shared_gate_up", 2u * (uint64_t)s->shared_rows, M4_HIDDEN, M4_FP8_BLOCK, &L->shared_gate_up.weight, &L->shared_gate_up.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "shared_down", M4_HIDDEN, s->shared_rows, M4_FP8_BLOCK, &L->shared_down.weight, &L->shared_down.scale, 0u);
		M4AddExpert(s, t, "moe_w1", &L->moe_w1, M4_MOE_INTER, M4_HIDDEN);
		M4AddExpert(s, t, "moe_w3", &L->moe_w3, M4_MOE_INTER, M4_HIDDEN);
		M4AddExpert(s, t, "moe_w2", &L->moe_w2, M4_HIDDEN, M4_MOE_INTER);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4BindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus M4Arrange(void *model)
{
	M4State *s = (M4State *)model;
	uint32_t kv_n = 0u, idx_n = 0u, share_src_slot = 0u;
	for ( uint32_t i = 0u; i < M4_LAYERS; ++i )
	{
		M4Layer *L = &s->layers[i];
		L->is_nope = SparkMistral4IsNope(i);
		L->kv_shared = SparkMistral4IsKvShared(i);
		L->has_idx = SparkMistral4HasFullIndexer(i);
		if ( L->kv_shared == 0u )
		{
			L->kv_slot = kv_n++;
			if ( i == SPARK_MISTRAL4_MODEL_KV_SHARE_SRC ) share_src_slot = L->kv_slot;
		}
		else L->kv_slot = share_src_slot;
		L->idx_slot = L->has_idx != 0u ? idx_n++ : (idx_n > 0u ? idx_n - 1u : 0u);
		s->tap_output[i] = -1;
	}
	if ( kv_n != M4_UNIQUE_KV || idx_n != M4_INDEX_LAYERS ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t M4ReportFields(const void *model, CudaStageReportField *fields)
{
	const M4State *s = (const M4State *)model;
	const CudaStageState *st = M4BaseC(s);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "expert_codec", s->expert_codec }, { "expert_first", s->expert_first }, { "partial_stride", s->partial_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void M4LaneSharedCopy(void *to_void, const void *from_void)
{
	M4State *to = (M4State *)to_void;
	const M4State *from = (const M4State *)from_void;
	to->tap_slab = from->tap_slab;
	to->tap_stride = from->tap_stride;
	memcpy(to->tap_output, from->tap_output, sizeof(to->tap_output));
	M4Base(to)->kv_error = M4BaseC(from)->kv_error;
}

static const CudaStageKvViewDesc kM4Kv[2] = {
	{ 0u, M4_UNIQUE_KV, 0u, M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, 0u, offsetof(M4State, kv_views), 0 },
	{ 1u, M4_INDEX_LAYERS, 0u, M4_PAGE_SLOTS, M4_INDEX_PAGE_BYTES, M4_INDEX_SLOT_BYTES, 0u, offsetof(M4State, idx_views), 0 }
};

static const SparkGpuStageSpec kM4Spec = {
	M4_TAG, M4_REPORT_TAG, 0, M4_TP, M4_HIDDEN, M4_VOCAB, M4_LAYERS, M4_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(M4State), SPARK_STATUS_UNSUPPORTED, kM4Kv, 2u,
	M4Accepts, 0, M4ConfigCheck, M4ShapeFn, M4Plan, M4Head, M4GlobalTensors, M4LayerTensors, 0, M4BindRefusal,
	M4Arrange, 0, 0, 0, M4ReportFields, 0, 0, M4LaneSharedCopy, 0, 0
};

static inline SparkStatus M4Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kM4Spec, request, model, geometry);
}
