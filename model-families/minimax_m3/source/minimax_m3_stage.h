#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/route.h"
#include "inference/runner/stage_model_gpu.h"
#include "skl2_minimax_m31_embedded.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weight_codec.h"

#ifndef MINIMAX_M31_FLASH_TP_DEGREE
#error "MINIMAX_M31_FLASH_TP_DEGREE must be defined by the build"
#endif

#define MM3_TP ((uint32_t)(MINIMAX_M31_FLASH_TP_DEGREE))
#define MM3_HIDDEN 6144u
#define MM3_LAYERS 60u
#define MM3_DENSE_LAYERS 3u
#define MM3_VOCAB 200064u
#define MM3_HEADS 64u
#define MM3_KV_HEADS_TOTAL 4u
#define MM3_HEAD_DIM 128u
#define MM3_ROTARY_DIM 64u
#define MM3_DENSE_INTER 12288u
#define MM3_SHARED_INTER 3072u
#define MM3_MOE_INTER 3072u
#define MM3_EXPERTS 128u
#define MM3_TOP_K 4u
#define MM3_PAGE_SLOTS 128u
#define MM3_IDX_TOPK 16u
#define MM3_IDX_INIT 0u
#define MM3_IDX_LOCAL 1u
#define MM3_EPS 1.0e-6f
#define MM3_ROPE_THETA 10000000.0f
#define MM3_ACT_ALPHA 1.702f
#define MM3_ACT_LIMIT 7.0f
#define MM3_ROUTE_SCALE 2.0f
#define MM3_SPLITK_MAX_ROWS 32u
#define MM3_SMALL_MOE_ROWS 16u

#define MM3_LOCAL_Q_HEADS (MM3_HEADS / MM3_TP)
#define MM3_LOCAL_KV_HEADS ((MM3_TP >= MM3_KV_HEADS_TOTAL) ? 1u : (MM3_KV_HEADS_TOTAL / MM3_TP))
#define MM3_Q_WIDTH (MM3_LOCAL_Q_HEADS * MM3_HEAD_DIM)
#define MM3_KV_WIDTH (MM3_LOCAL_KV_HEADS * MM3_HEAD_DIM)
#define MM3_LOCAL_DENSE_INTER (MM3_DENSE_INTER / MM3_TP)
#define MM3_LOCAL_SHARED_INTER (MM3_SHARED_INTER / MM3_TP)
#define MM3_LOCAL_EXPERTS (MM3_EXPERTS / MM3_TP)
#define MM3_KV_SLOT_BYTES (MM3_KV_WIDTH * 2u * sizeof(uint16_t))
#define MM3_KV_PAGE_BYTES (MM3_PAGE_SLOTS * MM3_KV_SLOT_BYTES)
#define MM3_IDX_SLOT_BYTES (MM3_HEAD_DIM * sizeof(uint16_t))
#define MM3_IDX_PAGE_BYTES (MM3_PAGE_SLOTS * MM3_IDX_SLOT_BYTES)
#define MM3_TAG "minimax_m31_flash_stage"
#define MM3_REPORT_TAG "minimax_m31_flash"
#define MM3_NAME "minimax_m31_flash"

typedef struct MinimaxM3Mxfp8
{
	const uint8_t *w;
	const uint8_t *s;
} MinimaxM3Mxfp8;

typedef struct MinimaxM3Layer
{
	const uint16_t *input_norm, *post_norm, *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
	MinimaxM3Mxfp8 q, k, v, o, idx_q, idx_k;
	MinimaxM3Mxfp8 dense_gate, dense_up, dense_down;
	const float *router, *router_bias;
	MinimaxM3Mxfp8 shared_gate, shared_up, shared_down;
	const uint8_t *w1, *w1_scale, *w3, *w3_scale, *w2, *w2_scale;
} MinimaxM3Layer;

typedef struct MinimaxM3State
{
	CudaStagePackStateC pack_state;
	const uint16_t *final_norm;
	MinimaxM3Layer layers[MM3_LAYERS];
	LmKvShardView kv_views[MM3_LAYERS];
	LmKvShardView idx_kv_views[MM3_LAYERS];
	uint32_t expert_first;
	int16_t tap_output[MM3_LAYERS];
	uint16_t *tap_slab;
	uint64_t tap_stride;
	uint32_t has_tap;
	float *rope_inv_freq;
	float rope_inv_host[MM3_ROTARY_DIM / 2u];
	uint32_t rope_uploaded;
	uint16_t *x_norm, *q_bf16, *k_bf16, *v_bf16, *idx_q_bf16, *idx_k_bf16;
	uint16_t *attn_out, *delta_bf16, *mlp_gate, *mlp_up, *mlp_act, *shared_out;
	uint32_t *topk_blocks;
	float *attn_split, *router_logits, *route_wt;
	uint32_t *route_idx, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	uint16_t *moe_inter, *moe_packed_out;
} MinimaxM3State;

typedef struct MinimaxM3Frame
{
	const SparkStageRunnerStep *step;
	uint32_t rows;
	uint32_t sms;
} MinimaxM3Frame;

_Static_assert(sizeof(LmKvShardView) == 56u, "LmKvShardView must match 56-byte skl2 blob");
_Static_assert(MM3_HEADS % MM3_TP == 0u, "MM3_HEADS must be divisible by MM3_TP");
_Static_assert(MM3_EXPERTS % MM3_TP == 0u, "MM3_EXPERTS must be divisible by MM3_TP");
_Static_assert(MM3_DENSE_INTER % MM3_TP == 0u, "MM3_DENSE_INTER must be divisible by MM3_TP");
_Static_assert(MM3_SHARED_INTER % MM3_TP == 0u, "MM3_SHARED_INTER must be divisible by MM3_TP");
_Static_assert(MM3_LOCAL_SHARED_INTER % 32u == 0u, "MM3_LOCAL_SHARED_INTER must be a multiple of 32 for MXFP8");

static inline CudaStageState *Mm3Base(MinimaxM3State *s) { return &s->pack_state.base; }
static inline const CudaStageState *Mm3BaseC(const MinimaxM3State *s) { return &s->pack_state.base; }
static inline uint32_t Mm3RowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline SparkStatus Mm3Mxfp8Linear(const MinimaxM3Mxfp8 *m, const uint16_t *src, uint16_t *dst,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t exact, uint32_t sms, uint32_t layer, const char *site, SparkGpuStream stream)
{
	const LmScaleTensor sc = LmScaleTensorBlockUe8m0(m->s, 1u, out_dim, in_dim, 1u, 32u);
	const bool can_stream = (exact == 0u) && (in_dim % 128u == 0u) && rows > LM_SKINNY_ROWS_WIDE;
	const uint32_t row_exact = (exact != 0u || (in_dim % 128u != 0u)) ? 1u : 0u;
	const int32_t st = LmLinearDispatchC(LM_FMT_MXFP8, m->w, sc, src, dst, 0, rows, in_dim, out_dim, can_stream, row_exact, sms, stream);
	return CudaStageCheckLaunch(MM3_TAG, st, site, layer, false);
}

static inline SparkStatus Mm3LaunchAttention(MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = f->rows, sms = f->sms, exact = Mm3RowExact(step);
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	const uint32_t *fork_pos = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *slot_off = step->tree != 0u ? step->slot_offsets : 0;
	const float qk_scale = 1.0f / sqrtf((float)MM3_HEAD_DIM);
	SparkStatus st = Mm3Mxfp8Linear(&L->q, s->x_norm, s->q_bf16, rows, MM3_HIDDEN, MM3_Q_WIDTH, exact, sms, layer, "q", stream);
	if ( st == SPARK_STATUS_OK ) st = Mm3Mxfp8Linear(&L->k, s->x_norm, s->k_bf16, rows, MM3_HIDDEN, MM3_KV_WIDTH, exact, sms, layer, "k", stream);
	if ( st == SPARK_STATUS_OK ) st = Mm3Mxfp8Linear(&L->v, s->x_norm, s->v_bf16, rows, MM3_HIDDEN, MM3_KV_WIDTH, exact, sms, layer, "v", stream);
	if ( st == SPARK_STATUS_OK ) st = Mm3Mxfp8Linear(&L->idx_q, s->x_norm, s->idx_q_bf16, rows, MM3_HIDDEN, MM3_KV_WIDTH, exact, sms, layer, "idx_q", stream);
	if ( st == SPARK_STATUS_OK ) st = Mm3Mxfp8Linear(&L->idx_k, s->x_norm, s->idx_k_bf16, rows, MM3_HIDDEN, MM3_HEAD_DIM, exact, sms, layer, "idx_k", stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( MinimaxM31Skl2_mm3_qk_norm_rope_kv_store(MM3_LOCAL_Q_HEADS + 2u * MM3_LOCAL_KV_HEADS + 1u, rows, 1u, 0u, 1u, stream,
			s->q_bf16, s->k_bf16, s->v_bf16, s->idx_q_bf16, s->idx_k_bf16,
			L->q_norm, L->k_norm, L->idx_q_norm, L->idx_k_norm,
			s->rope_inv_freq, step->sequence_of_row, step->positions, store_pos,
			&s->kv_views[layer], &s->idx_kv_views[layer],
			rows, MM3_LOCAL_Q_HEADS, MM3_LOCAL_KV_HEADS, MM3_HEAD_DIM, MM3_ROTARY_DIM, MM3_EPS) != SPARK_GPU_SUCCESS ||
		MinimaxM31Skl2_mm3_msa_index_topk(rows, MM3_LOCAL_KV_HEADS, 1u, 0u, 1u, stream,
			&s->idx_kv_views[layer], s->idx_q_bf16, step->sequence_of_row, step->context_length,
			step->positions, fork_pos, slot_off, s->topk_blocks,
			rows, MM3_LOCAL_KV_HEADS, MM3_IDX_TOPK, MM3_IDX_INIT, MM3_IDX_LOCAL) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows <= MM3_SPLITK_MAX_ROWS )
	{
		if ( MinimaxM31Skl2_mm3_sparse_gqa_splitk(rows, MM3_LOCAL_Q_HEADS, MM3_IDX_TOPK, 0u, 1u, stream,
				&s->kv_views[layer], s->q_bf16, s->topk_blocks, step->sequence_of_row, step->context_length,
				step->positions, fork_pos, slot_off, s->attn_split,
				rows, MM3_LOCAL_Q_HEADS, MM3_LOCAL_KV_HEADS, MM3_IDX_TOPK, qk_scale) != SPARK_GPU_SUCCESS ||
			MinimaxM31Skl2_mm3_sparse_gqa_reduce(rows, MM3_LOCAL_Q_HEADS, 1u, 0u, 1u, stream,
				s->attn_split, s->attn_out, rows, MM3_LOCAL_Q_HEADS, MM3_IDX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( MinimaxM31Skl2_mm3_sparse_gqa_prefill(rows, MM3_LOCAL_Q_HEADS, 1u, 0u, 1u, stream,
			&s->kv_views[layer], s->q_bf16, s->topk_blocks, step->sequence_of_row, step->context_length,
			step->positions, fork_pos, slot_off, s->attn_out,
			rows, MM3_LOCAL_Q_HEADS, MM3_LOCAL_KV_HEADS, MM3_IDX_TOPK, qk_scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = Mm3Mxfp8Linear(&L->o, s->attn_out, s->delta_bf16, rows, MM3_Q_WIDTH, MM3_HIDDEN, exact, sms, layer, "o", stream);
	if ( st != SPARK_STATUS_OK ) return st;
	st = CudaStageAllReduceSum(Mm3BaseC(s), stream, s->delta_bf16, rows);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( MinimaxM31Skl2_mm3_gemma_add_rmsnorm_bf16(rows, 1u, 1u, 0u, 1u, stream,
			step->hidden_bf16, s->delta_bf16, L->post_norm, s->x_norm, rows, MM3_HIDDEN, MM3_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3LaunchDenseMlp(MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const uint32_t rows = f->rows, sms = f->sms, exact = Mm3RowExact(f->step);
	const uint64_t elems = (uint64_t)rows * MM3_LOCAL_DENSE_INTER;
	const uint32_t sw_gx = (uint32_t)((((elems + 3u) >> 2u) + 255u) / 256u);
	SparkStatus st = Mm3Mxfp8Linear(&L->dense_gate, s->x_norm, s->mlp_gate, rows, MM3_HIDDEN, MM3_LOCAL_DENSE_INTER, exact, sms, layer, "dense_gate", stream);
	if ( st == SPARK_STATUS_OK ) st = Mm3Mxfp8Linear(&L->dense_up, s->x_norm, s->mlp_up, rows, MM3_HIDDEN, MM3_LOCAL_DENSE_INTER, exact, sms, layer, "dense_up", stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( MinimaxM31Skl2_mm3_swigluoai_bf16(sw_gx, 1u, 1u, 0u, 1u, stream,
			s->mlp_gate, s->mlp_up, s->mlp_act, elems, MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Mm3Mxfp8Linear(&L->dense_down, s->mlp_act, s->delta_bf16, rows, MM3_LOCAL_DENSE_INTER, MM3_HIDDEN, exact, sms, layer, "dense_down", stream);
}

static inline SparkStatus Mm3LaunchMoeLarge(MinimaxM3State *s, const MinimaxM3Layer *L, uint32_t rows, uint32_t layer, SparkGpuStream stream)
{
	const uint32_t packed = rows * MM3_TOP_K;
	const uint32_t n_up = (MM3_MOE_INTER + 63u) / 64u, n_dn = (MM3_HIDDEN + 127u) / 128u;
	const int32_t rst = LmRouteBuildC(MM3_LOCAL_EXPERTS, s->route_idx, rows, packed, MM3_TOP_K,
		s->group_row_offset, s->route_packed_row, s->route_source_token,
		MM3_MOE_INTER, MM3_HIDDEN, 64u, 128u, s->tile_prefix_up, s->tile_prefix_down, stream);
	const SparkStatus st = CudaStageCheckLaunch(MM3_TAG, rst, "route_build", layer, false);
	if ( st != SPARK_STATUS_OK ) return st;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, MM3_TOP_K, MM3_LOCAL_EXPERTS);
	const uint32_t gx_up = MM3_LOCAL_EXPERTS * n_up, gx_dn = MM3_LOCAL_EXPERTS * n_dn;
	SparkGpuError e1, e2;
	if ( tile_m <= 16u )
	{
		e1 = MinimaxM31Skl2_mm3_moe_nvfp4_mma_w1w3_m16(gx_up, 1u, 1u, 0u, 1u, stream, L->w1, L->w1_scale, L->w3, L->w3_scale, s->x_norm, s->moe_inter, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_HIDDEN, MM3_MOE_INTER, MM3_ACT_ALPHA, MM3_ACT_LIMIT);
		e2 = MinimaxM31Skl2_mm3_moe_nvfp4_mma_w2_m16(gx_dn, 1u, 1u, 0u, 1u, stream, L->w2, L->w2_scale, L->w2, L->w2_scale, s->moe_inter, s->moe_packed_out, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_MOE_INTER, MM3_HIDDEN, MM3_ACT_ALPHA, MM3_ACT_LIMIT);
	}
	else if ( tile_m <= 32u )
	{
		e1 = MinimaxM31Skl2_mm3_moe_nvfp4_mma_w1w3_m32(gx_up, 1u, 1u, 0u, 1u, stream, L->w1, L->w1_scale, L->w3, L->w3_scale, s->x_norm, s->moe_inter, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_HIDDEN, MM3_MOE_INTER, MM3_ACT_ALPHA, MM3_ACT_LIMIT);
		e2 = MinimaxM31Skl2_mm3_moe_nvfp4_mma_w2_m32(gx_dn, 1u, 1u, 0u, 1u, stream, L->w2, L->w2_scale, L->w2, L->w2_scale, s->moe_inter, s->moe_packed_out, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_MOE_INTER, MM3_HIDDEN, MM3_ACT_ALPHA, MM3_ACT_LIMIT);
	}
	else
	{
		e1 = MinimaxM31Skl2_mm3_moe_nvfp4_mma_w1w3_m64(gx_up, 1u, 1u, 0u, 1u, stream, L->w1, L->w1_scale, L->w3, L->w3_scale, s->x_norm, s->moe_inter, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_HIDDEN, MM3_MOE_INTER, MM3_ACT_ALPHA, MM3_ACT_LIMIT);
		e2 = MinimaxM31Skl2_mm3_moe_nvfp4_mma_w2_m64(gx_dn, 1u, 1u, 0u, 1u, stream, L->w2, L->w2_scale, L->w2, L->w2_scale, s->moe_inter, s->moe_packed_out, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_MOE_INTER, MM3_HIDDEN, MM3_ACT_ALPHA, MM3_ACT_LIMIT);
	}
	if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ||
		LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row, s->route_idx, s->route_wt, s->shared_out, s->delta_bf16, rows, MM3_TOP_K, MM3_LOCAL_EXPERTS, MM3_HIDDEN, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3LaunchMoeMlp(MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const uint32_t rows = f->rows, sms = f->sms, exact = Mm3RowExact(f->step);
	const uint64_t sh_elems = (uint64_t)rows * MM3_LOCAL_SHARED_INTER;
	const uint32_t sw_gx = (uint32_t)((((sh_elems + 3u) >> 2u) + 255u) / 256u);
	if ( MinimaxM31Skl2_mm3_router_f32((MM3_EXPERTS + 7u) / 8u, rows, 1u, 0u, 1u, stream,
			L->router, s->x_norm, s->router_logits, rows, MM3_HIDDEN, MM3_EXPERTS) != SPARK_GPU_SUCCESS ||
		MinimaxM31Skl2_mm3_moe_route_f32(rows, 1u, 1u, 0u, 1u, stream,
			s->router_logits, L->router_bias, s->route_idx, s->route_wt,
			rows, MM3_EXPERTS, s->expert_first, MM3_LOCAL_EXPERTS, MM3_TOP_K, MM3_ROUTE_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = Mm3Mxfp8Linear(&L->shared_gate, s->x_norm, s->mlp_gate, rows, MM3_HIDDEN, MM3_LOCAL_SHARED_INTER, exact, sms, layer, "shared_gate", stream);
	if ( st == SPARK_STATUS_OK ) st = Mm3Mxfp8Linear(&L->shared_up, s->x_norm, s->mlp_up, rows, MM3_HIDDEN, MM3_LOCAL_SHARED_INTER, exact, sms, layer, "shared_up", stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( MinimaxM31Skl2_mm3_swigluoai_bf16(sw_gx, 1u, 1u, 0u, 1u, stream,
			s->mlp_gate, s->mlp_up, s->mlp_act, sh_elems, MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = Mm3Mxfp8Linear(&L->shared_down, s->mlp_act, s->shared_out, rows, MM3_LOCAL_SHARED_INTER, MM3_HIDDEN, exact, sms, layer, "shared_down", stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( exact != 0u || rows <= MM3_SMALL_MOE_ROWS )
	{
		const uint64_t add_n = (uint64_t)rows * MM3_HIDDEN;
		const uint32_t add_gx = (uint32_t)((((add_n + 3u) >> 2u) + 255u) / 256u);
		if ( MinimaxM31Skl2_mm3_moe_nvfp4_w1w3(rows * MM3_TOP_K, (MM3_MOE_INTER + 31u) / 32u, 1u, 0u, 1u, stream,
				L->w1, L->w1_scale, L->w3, L->w3_scale, s->x_norm, s->route_idx, s->moe_inter,
				rows, MM3_LOCAL_EXPERTS, MM3_TOP_K, MM3_HIDDEN, MM3_MOE_INTER, MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS ||
			MinimaxM31Skl2_mm3_moe_nvfp4_w2_acc(rows, (MM3_HIDDEN + 15u) / 16u, 1u, 0u, 1u, stream,
				L->w2, L->w2_scale, s->moe_inter, s->route_idx, s->route_wt, s->delta_bf16,
				rows, MM3_LOCAL_EXPERTS, MM3_TOP_K, MM3_HIDDEN, MM3_MOE_INTER) != SPARK_GPU_SUCCESS ||
			MinimaxM31Skl2_mm3_add_bf16(add_gx, 1u, 1u, 0u, 1u, stream,
				s->delta_bf16, s->shared_out, add_n) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	return Mm3LaunchMoeLarge(s, L, rows, layer, stream);
}

static inline SparkStatus Mm3StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_raw, void *stream_ptr)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	MinimaxM3Frame *f = (MinimaxM3Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const CudaStageState *b = Mm3BaseC(s);
	if ( !step || step->rows == 0u || step->rows > b->max_rows || !step->hidden_bf16 || !step->positions || !step->context_length || !step->sequence_of_row || b->kv_attached == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = CudaStageCheckTreeBeginC(step, false, 0);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->rope_uploaded == 0u )
	{
		if ( SparkGpuMemcpyAsync(s->rope_inv_freq, s->rope_inv_host, sizeof(s->rope_inv_host), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->rope_uploaded = 1u;
	}
	f->step = step;
	f->rows = step->rows;
	f->sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
	if ( MinimaxM31Skl2_mm3_gemma_rmsnorm_bf16(f->rows, 1u, 1u, 0u, 1u, stream,
			step->hidden_bf16, s->layers[0].input_norm, s->x_norm, f->rows, MM3_HIDDEN, MM3_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3StepLayer(void *model, void *frame_raw, uint32_t layer, void *stream_ptr)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	const MinimaxM3Frame *f = (const MinimaxM3Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = f->rows;
	SparkStatus st = Mm3LaunchAttention(s, f, layer, stream);
	if ( st == SPARK_STATUS_OK )
		st = layer < MM3_DENSE_LAYERS ? Mm3LaunchDenseMlp(s, f, layer, stream) : Mm3LaunchMoeMlp(s, f, layer, stream);
	if ( st == SPARK_STATUS_OK ) st = CudaStageAllReduceSum(Mm3BaseC(s), stream, s->delta_bf16, rows);
	if ( st != SPARK_STATUS_OK ) return st;
	const uint16_t *next_w = (layer + 1u < MM3_LAYERS) ? s->layers[layer + 1u].input_norm : s->final_norm;
	if ( MinimaxM31Skl2_mm3_gemma_add_rmsnorm_bf16(rows, 1u, 1u, 0u, 1u, stream,
			f->step->hidden_bf16, s->delta_bf16, next_w, s->x_norm, rows, MM3_HIDDEN, MM3_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[layer] >= 0 )
	{
		const uint32_t tap_gx = ((MM3_HIDDEN >> 2u) + 255u) / 256u;
		uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + (uint64_t)(uint32_t)s->tap_output[layer] * MM3_HIDDEN;
		if ( MinimaxM31Skl2_mm3_copy_tap_bf16(tap_gx, rows, 1u, 0u, 1u, stream,
				f->step->hidden_bf16, dst, rows, MM3_HIDDEN, (uint32_t)s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(Mm3BaseC(s), layer);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3StepEnd(void *model, void *frame_raw, SparkStatus status, void *stream_ptr)
{
	if ( status != SPARK_STATUS_OK ) return status;
	MinimaxM3State *s = (MinimaxM3State *)model;
	const MinimaxM3Frame *f = (const MinimaxM3Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( SparkGpuMemcpyAsync(f->step->hidden_bf16, s->x_norm, (size_t)f->rows * MM3_HIDDEN * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(Mm3Step, Mm3StepBegin, Mm3StepLayer, Mm3StepEnd, MinimaxM3Frame, MM3_LAYERS)

static inline SparkStatus Mm3TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	return CudaStageTapPlanApplyC(MM3_TAG, 0, plan, s->tap_output, MM3_LAYERS, &s->tap_slab, &s->tap_stride, &s->has_tap);
}

static inline SparkStatus Mm3KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	return CudaStageKeepMoveTwoViewsC(MM3_PAGE_SLOTS, MM3_KV_SLOT_BYTES, s->kv_views, MM3_LAYERS, 2u * MM3_KV_WIDTH,
		MM3_IDX_SLOT_BYTES, s->idx_kv_views, MM3_LAYERS, MM3_HEAD_DIM, Mm3BaseC(s), step, kept, stream, false);
}

static inline SparkStatus Mm3KvShardFull(const void *model, const SparkStageRunnerKv *kv, SparkKvShard *shard)
{
	(void)model; (void)kv;
	shard->degree = 1u; shard->rank = 0u; shard->grain = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t Mm3Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus Mm3ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", MM3_HIDDEN },
		{ "layers", MM3_LAYERS }, { "vocab", MM3_VOCAB }, { "experts", MM3_EXPERTS },
		{ "top_k", MM3_TOP_K }, { "intermediate", MM3_MOE_INTER }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(MM3_TAG, &s->pack_state.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	s->expert_first = cfg->tp_rank * MM3_LOCAL_EXPERTS;
	for ( uint32_t l = 0u; l < MM3_LAYERS; ++l ) s->tap_output[l] = -1;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3HeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	g->tree_verify = 1u; g->tree_slot_grain = 1u; g->head_prenormed = 1u; g->logit_scale = 1.0f;
	g->kv_shard.degree = 1u; g->kv_shard.rank = 0u; g->kv_shard.grain = 1u;
	return CudaStageHeadCheckC(MM3_TAG, &s->pack_state.pack, MM3_TP, MM3_VOCAB, MM3_HIDDEN, g, false, true, true);
}

static inline uint64_t Mm3PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	(void)lane;
	MinimaxM3State *s = (MinimaxM3State *)model;
	const uint64_t rows = Mm3BaseC(s)->max_rows, b2 = sizeof(uint16_t), rtk = rows * MM3_TOP_K;
	const uint64_t e1 = (MM3_LOCAL_EXPERTS + 1u) * sizeof(uint32_t);
	const uint64_t mlp_w = MM3_LOCAL_DENSE_INTER > MM3_LOCAL_SHARED_INTER ? MM3_LOCAL_DENSE_INTER : MM3_LOCAL_SHARED_INTER;
	const CudaStageSlice plan[] = {
		{ (void **)&s->rope_inv_freq, (MM3_ROTARY_DIM / 2u) * sizeof(float) },
		{ (void **)&s->x_norm, rows * MM3_HIDDEN * b2 },
		{ (void **)&s->q_bf16, rows * MM3_Q_WIDTH * b2 },
		{ (void **)&s->k_bf16, rows * MM3_KV_WIDTH * b2 },
		{ (void **)&s->v_bf16, rows * MM3_KV_WIDTH * b2 },
		{ (void **)&s->idx_q_bf16, rows * MM3_KV_WIDTH * b2 },
		{ (void **)&s->idx_k_bf16, rows * MM3_HEAD_DIM * b2 },
		{ (void **)&s->attn_out, rows * MM3_Q_WIDTH * b2 },
		{ (void **)&s->delta_bf16, rows * MM3_HIDDEN * b2 },
		{ (void **)&s->mlp_gate, rows * mlp_w * b2 },
		{ (void **)&s->mlp_up, rows * mlp_w * b2 },
		{ (void **)&s->mlp_act, rows * mlp_w * b2 },
		{ (void **)&s->shared_out, rows * MM3_HIDDEN * b2 },
		{ (void **)&s->topk_blocks, rows * MM3_LOCAL_KV_HEADS * MM3_IDX_TOPK * sizeof(uint32_t) },
		{ (void **)&s->attn_split, (uint64_t)MM3_SPLITK_MAX_ROWS * MM3_LOCAL_Q_HEADS * MM3_IDX_TOPK * 130u * sizeof(float) },
		{ (void **)&s->router_logits, rows * MM3_EXPERTS * sizeof(float) },
		{ (void **)&s->route_idx, rtk * sizeof(uint32_t) },
		{ (void **)&s->route_wt, rtk * sizeof(float) },
		{ (void **)&s->group_row_offset, e1 },
		{ (void **)&s->route_packed_row, rtk * sizeof(uint32_t) },
		{ (void **)&s->route_source_token, rtk * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, e1 },
		{ (void **)&s->tile_prefix_down, e1 },
		{ (void **)&s->moe_inter, rtk * MM3_MOE_INTER * b2 },
		{ (void **)&s->moe_packed_out, rtk * MM3_HIDDEN * b2 }
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus Mm3UploadFn(void *model)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	for ( uint32_t i = 0u; i < MM3_ROTARY_DIM / 2u; ++i )
		s->rope_inv_host[i] = (float)(1.0 / pow((double)MM3_ROPE_THETA, (double)(2u * i) / (double)MM3_ROTARY_DIM));
	s->rope_uploaded = 0u;
	return SPARK_STATUS_OK;
}

static inline void Mm3AddMxfp8(CudaStageTensors *t, const char *name, uint64_t rows, uint32_t cols, MinimaxM3Mxfp8 *dst)
{
	CudaStageTensorsAdd(t, name, "fp8_e4m3", rows * cols, (const void **)&dst->w, 0u);
	CudaStageTensorsAddScaled(t, name, ".scale", "u8", rows * (cols / 32u), (const void **)&dst->s, 0u);
}

static inline SparkStatus Mm3GlobalTensorsFn(void *model, CudaStageTensors *t)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	CudaStageTensorsAdd(t, "head_norm", "bf16", (uint64_t)MM3_HIDDEN * sizeof(uint16_t), (const void **)&s->final_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3LayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	MinimaxM3Layer *L = &s->layers[index];
	const uint64_t H = MM3_HIDDEN, b2 = sizeof(uint16_t);
	CudaStageTensorsAdd(t, "input_norm", "bf16", H * b2, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", H * b2, (const void **)&L->post_norm, 0u);
	CudaStageTensorsAdd(t, "q_norm", "bf16", (uint64_t)MM3_HEAD_DIM * b2, (const void **)&L->q_norm, 0u);
	CudaStageTensorsAdd(t, "k_norm", "bf16", (uint64_t)MM3_HEAD_DIM * b2, (const void **)&L->k_norm, 0u);
	CudaStageTensorsAdd(t, "index_q_norm", "bf16", (uint64_t)MM3_HEAD_DIM * b2, (const void **)&L->idx_q_norm, 0u);
	CudaStageTensorsAdd(t, "index_k_norm", "bf16", (uint64_t)MM3_HEAD_DIM * b2, (const void **)&L->idx_k_norm, 0u);
	Mm3AddMxfp8(t, "q", MM3_Q_WIDTH, MM3_HIDDEN, &L->q);
	Mm3AddMxfp8(t, "k", MM3_KV_WIDTH, MM3_HIDDEN, &L->k);
	Mm3AddMxfp8(t, "v", MM3_KV_WIDTH, MM3_HIDDEN, &L->v);
	Mm3AddMxfp8(t, "o", MM3_HIDDEN, MM3_Q_WIDTH, &L->o);
	Mm3AddMxfp8(t, "index_q", MM3_KV_WIDTH, MM3_HIDDEN, &L->idx_q);
	Mm3AddMxfp8(t, "index_k", MM3_HEAD_DIM, MM3_HIDDEN, &L->idx_k);
	if ( index < MM3_DENSE_LAYERS )
	{
		Mm3AddMxfp8(t, "dense_gate", MM3_LOCAL_DENSE_INTER, MM3_HIDDEN, &L->dense_gate);
		Mm3AddMxfp8(t, "dense_up", MM3_LOCAL_DENSE_INTER, MM3_HIDDEN, &L->dense_up);
		Mm3AddMxfp8(t, "dense_down", MM3_HIDDEN, MM3_LOCAL_DENSE_INTER, &L->dense_down);
		return SPARK_STATUS_OK;
	}
	CudaStageTensorsAdd(t, "router", "f32", (uint64_t)MM3_EXPERTS * H * sizeof(float), (const void **)&L->router, 0u);
	CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)MM3_EXPERTS * sizeof(float), (const void **)&L->router_bias, 0u);
	Mm3AddMxfp8(t, "shared_gate", MM3_LOCAL_SHARED_INTER, MM3_HIDDEN, &L->shared_gate);
	Mm3AddMxfp8(t, "shared_up", MM3_LOCAL_SHARED_INTER, MM3_HIDDEN, &L->shared_up);
	Mm3AddMxfp8(t, "shared_down", MM3_HIDDEN, MM3_LOCAL_SHARED_INTER, &L->shared_down);
	const uint64_t le = MM3_LOCAL_EXPERTS;
	const uint64_t w13_b = le * MM3_MOE_INTER * (H / 2u), w13_s = le * (sizeof(float) + (uint64_t)MM3_MOE_INTER * (H / 16u));
	const uint64_t w2_b = le * H * (MM3_MOE_INTER / 2u), w2_s = le * (sizeof(float) + H * (MM3_MOE_INTER / 16u));
	CudaStageTensorsAdd(t, "w1", "nvfp4", w13_b, (const void **)&L->w1, 0u);
	CudaStageTensorsAdd(t, "w1.scale", "u8", w13_s, (const void **)&L->w1_scale, 0u);
	CudaStageTensorsAdd(t, "w3", "nvfp4", w13_b, (const void **)&L->w3, 0u);
	CudaStageTensorsAdd(t, "w3.scale", "u8", w13_s, (const void **)&L->w3_scale, 0u);
	CudaStageTensorsAdd(t, "w2", "nvfp4", w2_b, (const void **)&L->w2, 0u);
	CudaStageTensorsAdd(t, "w2.scale", "u8", w2_s, (const void **)&L->w2_scale, 0u);
	return SPARK_STATUS_OK;
}

static inline uint32_t Mm3ReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const MinimaxM3State *s = (const MinimaxM3State *)model;
	return CudaStageStandardReport(Mm3BaseC(s), fields, MM3_MOE_INTER, s->expert_first);
}

static const CudaStageKvViewDesc kMm3Kv[] = {
	{ 0u, MM3_LAYERS, 0u, MM3_PAGE_SLOTS, MM3_KV_PAGE_BYTES, MM3_KV_SLOT_BYTES, 0u, offsetof(MinimaxM3State, kv_views), Mm3KvShardFull },
	{ 1u, MM3_LAYERS, 0u, MM3_PAGE_SLOTS, MM3_IDX_PAGE_BYTES, MM3_IDX_SLOT_BYTES, 0u, offsetof(MinimaxM3State, idx_kv_views), Mm3KvShardFull }
};

static const SparkGpuStageSpec kMm3Spec = {
	MM3_TAG, MM3_REPORT_TAG, 0, MM3_TP, MM3_HIDDEN, MM3_VOCAB, MM3_LAYERS, MM3_EPS, SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(MinimaxM3State),
	SPARK_STATUS_UNSUPPORTED, kMm3Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kMm3Kv),
	Mm3Accepts, 0, Mm3ConfigFn, 0, Mm3PlanFn, Mm3HeadFn, Mm3GlobalTensorsFn, Mm3LayerTensorsFn, 0, 0, 0, Mm3UploadFn, 0, 0,
	Mm3ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Mm3Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kMm3Spec, request, model, geometry);
}
