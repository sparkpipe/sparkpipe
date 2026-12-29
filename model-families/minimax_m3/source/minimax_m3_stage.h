#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/route.h"
#include "inference/runner/stage_model_gpu.h"
#include "skl2_minimax_m31_embedded.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_gpu_stage_ext.h"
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
#define MM3_ROPE_THETA 10000000.0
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

typedef SgsMxfpWeight MinimaxM3Mxfp8;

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
	uint32_t *route_idx, *group_row_offset, *route_packed_row, *route_source_token;
	uint32_t *tile_prefix_up, *tile_prefix_down;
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

static inline const CudaStageState *Mm3BaseC(const MinimaxM3State *s)
{
	return &s->pack_state.base;
}

static inline uint32_t Mm3RowExact(const SparkStageRunnerStep *step)
{
	return step->commit == 0u ? 1u : 0u;
}

#define MM3_LIN(M, SRC, DST, IN_D, OUT_D, F_PTR, LAYER, SITE, SM) \
	SgsMxfpLinear(MM3_TAG, &(M), &(const SgsMxfpCall){ (SRC), (DST), (F_PTR)->rows, \
		(IN_D), (OUT_D), Mm3RowExact((F_PTR)->step), (F_PTR)->sms, (LAYER), (SITE) }, (SM))

static inline SparkStatus Mm3AttnPrep(
	MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = f->rows;
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	const uint32_t *fork_pos = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *slot_off = step->tree != 0u ? step->slot_offsets : 0;
	SparkStatus st = MM3_LIN(L->q, s->x_norm, s->q_bf16, MM3_HIDDEN, MM3_Q_WIDTH, f, layer, "q", stream);
	if ( st == SPARK_STATUS_OK )
		st = MM3_LIN(L->k, s->x_norm, s->k_bf16, MM3_HIDDEN, MM3_KV_WIDTH, f, layer, "k", stream);
	if ( st == SPARK_STATUS_OK )
		st = MM3_LIN(L->v, s->x_norm, s->v_bf16, MM3_HIDDEN, MM3_KV_WIDTH, f, layer, "v", stream);
	if ( st == SPARK_STATUS_OK )
		st = MM3_LIN(L->idx_q, s->x_norm, s->idx_q_bf16, MM3_HIDDEN, MM3_KV_WIDTH, f, layer, "idx_q", stream);
	if ( st == SPARK_STATUS_OK )
		st = MM3_LIN(L->idx_k, s->x_norm, s->idx_k_bf16, MM3_HIDDEN, MM3_HEAD_DIM, f, layer, "idx_k", stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( MinimaxM31Skl2_mm3_qk_norm_rope_kv_store(MM3_LOCAL_Q_HEADS + 2u * MM3_LOCAL_KV_HEADS + 1u,
			rows, 1u, 0u, 1u, stream, s->q_bf16, s->k_bf16, s->v_bf16, s->idx_q_bf16, s->idx_k_bf16,
			L->q_norm, L->k_norm, L->idx_q_norm, L->idx_k_norm, s->rope_inv_freq, step->sequence_of_row,
			step->positions, store_pos, &s->kv_views[layer], &s->idx_kv_views[layer],
			rows, MM3_LOCAL_Q_HEADS, MM3_LOCAL_KV_HEADS, MM3_HEAD_DIM, MM3_ROTARY_DIM, MM3_EPS) != SPARK_GPU_SUCCESS ||
	     MinimaxM31Skl2_mm3_msa_index_topk(rows, MM3_LOCAL_KV_HEADS, 1u, 0u, 1u, stream,
			&s->idx_kv_views[layer], s->idx_q_bf16, step->sequence_of_row, step->context_length,
			step->positions, fork_pos, slot_off, s->topk_blocks,
			rows, MM3_LOCAL_KV_HEADS, MM3_IDX_TOPK, MM3_IDX_INIT, MM3_IDX_LOCAL) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3LaunchAttention(
	MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = f->rows;
	const uint32_t *fork_pos = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *slot_off = step->tree != 0u ? step->slot_offsets : 0;
	const float qk_scale = 1.0f / sqrtf((float)MM3_HEAD_DIM);
	SparkStatus st = Mm3AttnPrep(s, f, layer, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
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
	st = MM3_LIN(L->o, s->attn_out, s->delta_bf16, MM3_Q_WIDTH, MM3_HIDDEN, f, layer, "o", stream);
	if ( st == SPARK_STATUS_OK )
		st = CudaStageAllReduceSum(Mm3BaseC(s), stream, s->delta_bf16, rows);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( MinimaxM31Skl2_mm3_gemma_add_rmsnorm_bf16(rows, 1u, 1u, 0u, 1u, stream,
			step->hidden_bf16, s->delta_bf16, L->post_norm, s->x_norm, rows, MM3_HIDDEN, MM3_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3SwigluMlp(
	MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, uint32_t width, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const bool dense = width == MM3_LOCAL_DENSE_INTER;
	const MinimaxM3Mxfp8 *gw = dense ? &L->dense_gate : &L->shared_gate;
	const MinimaxM3Mxfp8 *uw = dense ? &L->dense_up : &L->shared_up;
	const MinimaxM3Mxfp8 *dw = dense ? &L->dense_down : &L->shared_down;
	uint16_t *out = dense ? s->delta_bf16 : s->shared_out;
	const uint64_t elems = (uint64_t)f->rows * width;
	const uint32_t sw_gx = (uint32_t)((((elems + 3u) >> 2u) + 255u) / 256u);
	SparkStatus st = MM3_LIN(*gw, s->x_norm, s->mlp_gate, MM3_HIDDEN, width, f, layer,
		dense ? "dense_gate" : "shared_gate", stream);
	if ( st == SPARK_STATUS_OK )
	{
		st = MM3_LIN(*uw, s->x_norm, s->mlp_up, MM3_HIDDEN, width, f, layer,
			dense ? "dense_up" : "shared_up", stream);
	}
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( MinimaxM31Skl2_mm3_swigluoai_bf16(sw_gx, 1u, 1u, 0u, 1u, stream,
			s->mlp_gate, s->mlp_up, s->mlp_act, elems, MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return MM3_LIN(*dw, s->mlp_act, out, width, MM3_HIDDEN, f, layer,
		dense ? "dense_down" : "shared_down", stream);
}

typedef SparkGpuError (*Mm3MmaFn)(
	uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, const void *, const void *, const void *, const void *,
	const void *, const void *, uint32_t, uint32_t, uint32_t, float, float);

static inline SparkStatus Mm3LaunchMoeLarge(
	MinimaxM3State *s, const MinimaxM3Layer *L, uint32_t rows, uint32_t layer, SparkGpuStream stream)
{
	static const Mm3MmaFn kUp[3] = {
		MinimaxM31Skl2_mm3_moe_nvfp4_mma_w1w3_m16,
		MinimaxM31Skl2_mm3_moe_nvfp4_mma_w1w3_m32,
		MinimaxM31Skl2_mm3_moe_nvfp4_mma_w1w3_m64
	};
	static const Mm3MmaFn kDn[3] = {
		MinimaxM31Skl2_mm3_moe_nvfp4_mma_w2_m16,
		MinimaxM31Skl2_mm3_moe_nvfp4_mma_w2_m32,
		MinimaxM31Skl2_mm3_moe_nvfp4_mma_w2_m64
	};
	const int32_t rst = LmRouteBuildC(MM3_LOCAL_EXPERTS, s->route_idx, rows, rows * MM3_TOP_K, MM3_TOP_K,
		s->group_row_offset, s->route_packed_row, s->route_source_token,
		MM3_MOE_INTER, MM3_HIDDEN, 64u, 128u, s->tile_prefix_up, s->tile_prefix_down, stream);
	const SparkStatus st = CudaStageCheckLaunch(MM3_TAG, rst, "route_build", layer, false);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, MM3_TOP_K, MM3_LOCAL_EXPERTS);
	uint32_t ti = 2u;
	if ( tile_m <= 16u )
		ti = 0u;
	else if ( tile_m <= 32u )
		ti = 1u;
	const uint32_t gx_up = MM3_LOCAL_EXPERTS * ((MM3_MOE_INTER + 63u) / 64u);
	const uint32_t gx_dn = MM3_LOCAL_EXPERTS * ((MM3_HIDDEN + 127u) / 128u);
	if ( kUp[ti](gx_up, 1u, 1u, 0u, 1u, stream, L->w1, L->w1_scale, L->w3, L->w3_scale, s->x_norm, s->moe_inter,
			s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS, MM3_HIDDEN, MM3_MOE_INTER,
			MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS ||
	     kDn[ti](gx_dn, 1u, 1u, 0u, 1u, stream, L->w2, L->w2_scale, L->w2, L->w2_scale, s->moe_inter,
			s->moe_packed_out, s->group_row_offset, s->route_source_token, MM3_LOCAL_EXPERTS,
			MM3_MOE_INTER, MM3_HIDDEN, MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS ||
	     LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row, s->route_idx, s->route_wt,
			s->shared_out, s->delta_bf16, rows, MM3_TOP_K, MM3_LOCAL_EXPERTS, MM3_HIDDEN, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3LaunchMoeMlp(
	MinimaxM3State *s, const MinimaxM3Frame *f, uint32_t layer, SparkGpuStream stream)
{
	const MinimaxM3Layer *L = &s->layers[layer];
	const uint32_t rows = f->rows;
	if ( MinimaxM31Skl2_mm3_router_f32((MM3_EXPERTS + 7u) / 8u, rows, 1u, 0u, 1u, stream,
			L->router, s->x_norm, s->router_logits, rows, MM3_HIDDEN, MM3_EXPERTS) != SPARK_GPU_SUCCESS ||
	     MinimaxM31Skl2_mm3_moe_route_f32(rows, 1u, 1u, 0u, 1u, stream,
			s->router_logits, L->router_bias, s->route_idx, s->route_wt,
			rows, MM3_EXPERTS, s->expert_first, MM3_LOCAL_EXPERTS, MM3_TOP_K, MM3_ROUTE_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = Mm3SwigluMlp(s, f, layer, MM3_LOCAL_SHARED_INTER, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Mm3RowExact(f->step) != 0u || rows <= MM3_SMALL_MOE_ROWS )
	{
		const uint64_t add_n = (uint64_t)rows * MM3_HIDDEN;
		const uint32_t add_gx = (uint32_t)((((add_n + 3u) >> 2u) + 255u) / 256u);
		if ( MinimaxM31Skl2_mm3_moe_nvfp4_w1w3(rows * MM3_TOP_K, (MM3_MOE_INTER + 31u) / 32u, 1u, 0u, 1u, stream,
				L->w1, L->w1_scale, L->w3, L->w3_scale, s->x_norm, s->route_idx, s->moe_inter,
				rows, MM3_LOCAL_EXPERTS, MM3_TOP_K, MM3_HIDDEN, MM3_MOE_INTER,
				MM3_ACT_ALPHA, MM3_ACT_LIMIT) != SPARK_GPU_SUCCESS ||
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

static inline SparkStatus Mm3StepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_raw, void *stream_ptr)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	MinimaxM3Frame *f = (MinimaxM3Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !f || !SgsValidStep(Mm3BaseC(s), step, true, false) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStatus st = CudaStageCheckTreeBeginC(step, false, 0);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( s->rope_uploaded == 0u )
	{
		if ( !SgsCopyH2D(s->rope_inv_freq, s->rope_inv_host, sizeof(s->rope_inv_host), stream) )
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
	{
		st = layer < MM3_DENSE_LAYERS
			? Mm3SwigluMlp(s, f, layer, MM3_LOCAL_DENSE_INTER, stream)
			: Mm3LaunchMoeMlp(s, f, layer, stream);
	}
	if ( st == SPARK_STATUS_OK )
		st = CudaStageAllReduceSum(Mm3BaseC(s), stream, s->delta_bf16, rows);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint16_t *next_w = (layer + 1u < MM3_LAYERS) ? s->layers[layer + 1u].input_norm : s->final_norm;
	if ( MinimaxM31Skl2_mm3_gemma_add_rmsnorm_bf16(rows, 1u, 1u, 0u, 1u, stream,
			f->step->hidden_bf16, s->delta_bf16, next_w, s->x_norm, rows, MM3_HIDDEN, MM3_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[layer] >= 0 )
	{
		const uint32_t tap_gx = ((MM3_HIDDEN >> 2u) + 255u) / 256u;
		uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride +
			(uint64_t)(uint32_t)s->tap_output[layer] * MM3_HIDDEN;
		if ( MinimaxM31Skl2_mm3_copy_tap_bf16(tap_gx, rows, 1u, 0u, 1u, stream,
				f->step->hidden_bf16, dst, rows, MM3_HIDDEN, (uint32_t)s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(Mm3BaseC(s), layer);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3StepEnd(void *model, void *frame_raw, SparkStatus status, void *stream_ptr)
{
	if ( status != SPARK_STATUS_OK )
		return status;
	MinimaxM3State *s = (MinimaxM3State *)model;
	const MinimaxM3Frame *f = (const MinimaxM3Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !SgsCopyD2D(f->step->hidden_bf16, s->x_norm, (size_t)f->rows * MM3_HIDDEN * sizeof(uint16_t), stream) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(Mm3Step, Mm3StepBegin, Mm3StepLayer, Mm3StepEnd, MinimaxM3Frame, MM3_LAYERS)

static inline SparkStatus Mm3TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	return CudaStageTapPlanApplyC(MM3_TAG, 0, plan, s->tap_output, MM3_LAYERS, &s->tap_slab, &s->tap_stride, &s->has_tap);
}

static inline SparkStatus Mm3KeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	return CudaStageKeepMoveTwoViewsC(MM3_PAGE_SLOTS, MM3_KV_SLOT_BYTES, s->kv_views, MM3_LAYERS, 2u * MM3_KV_WIDTH,
		MM3_IDX_SLOT_BYTES, s->idx_kv_views, MM3_LAYERS, MM3_HEAD_DIM, Mm3BaseC(s), step, kept, stream, false);
}

static inline SparkStatus Mm3KvShardFull(const void *model, const SparkStageRunnerKv *kv, SparkKvShard *shard)
{
	(void)model;
	(void)kv;
	*shard = (SparkKvShard){ 1u, 0u, 1u };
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
	if ( st != SPARK_STATUS_OK )
		return st;
	s->expert_first = cfg->tp_rank * MM3_LOCAL_EXPERTS;
	for ( uint32_t l = 0u; l < MM3_LAYERS; ++l )
		s->tap_output[l] = -1;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3HeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	const SgsHeadCfg cfg = { true, 0.0f, 1.0f, MM3_TP, MM3_VOCAB, MM3_HIDDEN, 1u };
	return SgsPrenormedHead(MM3_TAG, &s->pack_state, &cfg, g);
}

static inline uint64_t Mm3PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	(void)lane;
	MinimaxM3State *s = (MinimaxM3State *)model;
	const uint64_t rows = Mm3BaseC(s)->max_rows, b2 = sizeof(uint16_t), rtk = rows * MM3_TOP_K;
	const uint64_t ru = rtk * sizeof(uint32_t), e1 = (MM3_LOCAL_EXPERTS + 1u) * sizeof(uint32_t);
	const uint64_t mlp_w = MM3_LOCAL_DENSE_INTER > MM3_LOCAL_SHARED_INTER
		? MM3_LOCAL_DENSE_INTER : MM3_LOCAL_SHARED_INTER;
	const CudaStageSlice plan[] = {
		SGS_S(s->rope_inv_freq, (MM3_ROTARY_DIM / 2u) * sizeof(float)),
		SGS_S(s->x_norm, rows * MM3_HIDDEN * b2), SGS_S(s->q_bf16, rows * MM3_Q_WIDTH * b2),
		SGS_S(s->k_bf16, rows * MM3_KV_WIDTH * b2), SGS_S(s->v_bf16, rows * MM3_KV_WIDTH * b2),
		SGS_S(s->idx_q_bf16, rows * MM3_KV_WIDTH * b2), SGS_S(s->idx_k_bf16, rows * MM3_HEAD_DIM * b2),
		SGS_S(s->attn_out, rows * MM3_Q_WIDTH * b2), SGS_S(s->delta_bf16, rows * MM3_HIDDEN * b2),
		SGS_S(s->mlp_gate, rows * mlp_w * b2), SGS_S(s->mlp_up, rows * mlp_w * b2),
		SGS_S(s->mlp_act, rows * mlp_w * b2), SGS_S(s->shared_out, rows * MM3_HIDDEN * b2),
		SGS_S(s->topk_blocks, rows * MM3_LOCAL_KV_HEADS * MM3_IDX_TOPK * sizeof(uint32_t)),
		SGS_S(s->attn_split, (uint64_t)MM3_SPLITK_MAX_ROWS * MM3_LOCAL_Q_HEADS * MM3_IDX_TOPK * 130u * sizeof(float)),
		SGS_S(s->router_logits, rows * MM3_EXPERTS * sizeof(float)), SGS_S(s->route_idx, ru),
		SGS_S(s->route_wt, rtk * sizeof(float)), SGS_S(s->group_row_offset, e1),
		SGS_S(s->route_packed_row, ru), SGS_S(s->route_source_token, ru),
		SGS_S(s->tile_prefix_up, e1), SGS_S(s->tile_prefix_down, e1),
		SGS_S(s->moe_inter, rtk * MM3_MOE_INTER * b2), SGS_S(s->moe_packed_out, rtk * MM3_HIDDEN * b2)
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus Mm3UploadFn(void *model)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	SgsFillInvFreq(s->rope_inv_host, MM3_ROTARY_DIM / 2u, MM3_ROTARY_DIM, MM3_ROPE_THETA, 0.0);
	s->rope_uploaded = 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Mm3GlobalTensorsFn(void *model, CudaStageTensors *t)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	CudaStageTensorsAdd(t, "head_norm", "bf16", (uint64_t)MM3_HIDDEN * sizeof(uint16_t),
		(const void **)&s->final_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline void Mm3MoeTensors(CudaStageTensors *t, MinimaxM3Layer *L)
{
	const SgsTensorSpec rt[] = {
		SGS_T("router", "f32", (uint64_t)MM3_EXPERTS * MM3_HIDDEN * sizeof(float), L->router),
		SGS_T("router_bias", "f32", (uint64_t)MM3_EXPERTS * sizeof(float), L->router_bias)
	};
	const SgsMxfpSpec s_mx[] = {
		SGS_MX("shared_gate", MM3_LOCAL_SHARED_INTER, MM3_HIDDEN, L->shared_gate),
		SGS_MX("shared_up", MM3_LOCAL_SHARED_INTER, MM3_HIDDEN, L->shared_up),
		SGS_MX("shared_down", MM3_HIDDEN, MM3_LOCAL_SHARED_INTER, L->shared_down)
	};
	const uint64_t dims[3] = { MM3_LOCAL_EXPERTS, MM3_HIDDEN, MM3_MOE_INTER };
	static const char * const nm[6] = { "w1", "w1.scale", "w3", "w3.scale", "w2", "w2.scale" };
	const uint8_t ** const ptrs[6] = { &L->w1, &L->w1_scale, &L->w3, &L->w3_scale, &L->w2, &L->w2_scale };
	SGS_ADD_TENSORS(t, rt);
	SGS_ADD_MXFP(t, s_mx);
	SgsAddNvfp(t, "nvfp4", dims, nm, ptrs);
}

static inline SparkStatus Mm3LayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	MinimaxM3State *s = (MinimaxM3State *)model;
	MinimaxM3Layer *L = &s->layers[index];
	const uint64_t H = MM3_HIDDEN, hd = (uint64_t)MM3_HEAD_DIM * sizeof(uint16_t);
	const SgsTensorSpec norms[] = {
		SGS_T("input_norm", "bf16", H * sizeof(uint16_t), L->input_norm),
		SGS_T("post_norm", "bf16", H * sizeof(uint16_t), L->post_norm),
		SGS_T("q_norm", "bf16", hd, L->q_norm), SGS_T("k_norm", "bf16", hd, L->k_norm),
		SGS_T("index_q_norm", "bf16", hd, L->idx_q_norm), SGS_T("index_k_norm", "bf16", hd, L->idx_k_norm)
	};
	const SgsMxfpSpec attn_mx[] = {
		SGS_MX("q", MM3_Q_WIDTH, MM3_HIDDEN, L->q), SGS_MX("k", MM3_KV_WIDTH, MM3_HIDDEN, L->k),
		SGS_MX("v", MM3_KV_WIDTH, MM3_HIDDEN, L->v), SGS_MX("o", MM3_HIDDEN, MM3_Q_WIDTH, L->o),
		SGS_MX("index_q", MM3_KV_WIDTH, MM3_HIDDEN, L->idx_q), SGS_MX("index_k", MM3_HEAD_DIM, MM3_HIDDEN, L->idx_k)
	};
	SGS_ADD_TENSORS(t, norms);
	SGS_ADD_MXFP(t, attn_mx);
	if ( index >= MM3_DENSE_LAYERS )
	{
		Mm3MoeTensors(t, L);
		return SPARK_STATUS_OK;
	}
	const SgsMxfpSpec d_mx[] = {
		SGS_MX("dense_gate", MM3_LOCAL_DENSE_INTER, MM3_HIDDEN, L->dense_gate),
		SGS_MX("dense_up", MM3_LOCAL_DENSE_INTER, MM3_HIDDEN, L->dense_up),
		SGS_MX("dense_down", MM3_HIDDEN, MM3_LOCAL_DENSE_INTER, L->dense_down)
	};
	SGS_ADD_MXFP(t, d_mx);
	return SPARK_STATUS_OK;
}

static inline uint32_t Mm3ReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const MinimaxM3State *s = (const MinimaxM3State *)model;
	return CudaStageStandardReport(Mm3BaseC(s), fields, MM3_MOE_INTER, s->expert_first);
}

static const CudaStageKvViewDesc kMm3Kv[] = {
	{ 0u, MM3_LAYERS, 0u, MM3_PAGE_SLOTS, MM3_KV_PAGE_BYTES, MM3_KV_SLOT_BYTES, 0u,
		offsetof(MinimaxM3State, kv_views), Mm3KvShardFull },
	{ 1u, MM3_LAYERS, 0u, MM3_PAGE_SLOTS, MM3_IDX_PAGE_BYTES, MM3_IDX_SLOT_BYTES, 0u,
		offsetof(MinimaxM3State, idx_kv_views), Mm3KvShardFull }
};

static const SparkGpuStageSpec kMm3Spec = {
	MM3_TAG, MM3_REPORT_TAG, 0, MM3_TP, MM3_HIDDEN, MM3_VOCAB, MM3_LAYERS, MM3_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(MinimaxM3State),
	SPARK_STATUS_UNSUPPORTED, kMm3Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kMm3Kv),
	Mm3Accepts, 0, Mm3ConfigFn, 0, Mm3PlanFn, Mm3HeadFn, Mm3GlobalTensorsFn, Mm3LayerTensorsFn,
	0, 0, 0, Mm3UploadFn, 0, 0, Mm3ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Mm3Open(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kMm3Spec, request, model, geometry);
}
