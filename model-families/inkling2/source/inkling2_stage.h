#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "sparkpipe/spark_gpu.h"
#include "skl2_inkling2_embedded.h"

#define INK2_LAUNCH(id, gx, gy, gz, bx, s, ...) \
	SPARK_GPU_LAUNCH(kInkling2Skl2Cubin, kInkling2Skl2Cubin, (uint64_t)sizeof(kInkling2Skl2Cubin), \
		(const char *)kInkling2Skl2Manifest, (uint64_t)(sizeof(kInkling2Skl2Manifest) - 1u), kInkling2Skl2Names, \
		(uint32_t)INKLING2SKL2_COUNT, (id), (gx), (gy), (gz), (bx), 1u, 1u, 1u, 0u, (s), __VA_ARGS__)

#define INK2_TP SPARK_INKLING2_MINI_STAGE_TP_DEGREE
#define INK2_HIDDEN SPARK_INKLING2_MINI_STAGE_HIDDEN
#define INK2_LAYERS SPARK_INKLING2_MINI_STAGE_LAYERS
#define INK2_LOOP_START 6u
#define INK2_LOOP_END 18u
#define INK2_LOOP_PASSES 3u
#define INK2_LOOP_LAYERS (INK2_LOOP_END - INK2_LOOP_START)
#define INK2_LOGICAL_LAYERS (INK2_LAYERS + (INK2_LOOP_PASSES - 1u) * INK2_LOOP_LAYERS)
#define INK2_VOCAB 201024u
#define INK2_PERIOD 6u
#define INK2_MAX_BLOCKS 4u
#define INK2_HEADS 24u
#define INK2_KV_HEADS SPARK_INKLING2_MINI_STAGE_KV_HEADS
#define INK2_HEAD_DIM SPARK_INKLING2_MINI_STAGE_HEAD_DIM
#define INK2_Q_WIDTH (INK2_HEADS * INK2_HEAD_DIM)
#define INK2_KV_WIDTH (INK2_KV_HEADS * INK2_HEAD_DIM)
#define INK2_D_REL 16u
#define INK2_R_WIDTH (INK2_HEADS * INK2_D_REL)
#define INK2_REL_EXTENT 1024u
#define INK2_SLIDING_WINDOW 1024u
#define INK2_SCONV_KERNEL 4u
#define INK2_SCONV_STATE (INK2_SCONV_KERNEL - 1u)
#define INK2_EXPERTS 128u
#define INK2_LOCAL_EXPERTS (INK2_EXPERTS / INK2_TP)
#define INK2_TOP_K 8u
#define INK2_INTER 1152u
#define INK2_GATE_RANK 64u
#define INK2_PAGE_SLOTS SPARK_INKLING2_MINI_STAGE_PAGE_SLOTS
#define INK2_KV_SLOT_BYTES (INK2_KV_HEADS * INK2_HEAD_DIM * 2u * 2u)
#define INK2_KV_PAGE_BYTES (INK2_KV_SLOT_BYTES * INK2_PAGE_SLOTS)
#define INK2_EPSILON 1.0e-6f
#define INK2_QK_CLIP 20.0f
#define INK2_REL_CLIP 5.0f
#define INK2_LOG_ALPHA 0.1f
#define INK2_LOGN_FLOOR 8192.0f
#define INK2_ROUTE_SCALE 8.0f
#define INK2_GATE_CAP 4.0f
#define INK2_UP_CAP 25.0f
#define INK2_LOGIT_SOFTCAP 30.0f
#define INK2_TAG "sparkpipe_inkling2_mini"
#define INK2_NAME "inkling2-mini"
#define INK2_REPORT_TAG "INKLING2_MINI-STATE"

static inline bool Ink2IsFull(uint32_t layer) { return (layer % INK2_PERIOD) == 5u; }

typedef struct Inkling2CtrlWeights { const uint16_t *down, *forget, *gain; } Inkling2CtrlWeights;

typedef struct Inkling2Layer
{
	const float *attn_query, *mlp_query, *attn_norm, *q_input_norm, *k_input_norm, *v_input_norm, *mlp_norm;
	const uint16_t *q_proj, *k_proj, *v_proj, *r_proj, *gate_attn, *sink_proj, *o_proj;
	const float *q_clip_scale, *rel_clip_scale, *rel_proj_t, *k_sconv, *v_sconv;
	const uint16_t *k_sconv_proj, *v_sconv_proj;
	const float *attn_sconv, *mlp_sconv;
	Inkling2CtrlWeights ctrl_q, ctrl_k, ctrl_v, ctrl_mlp;
	const uint16_t *gate_weight;
	const float *gate_bias;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	uint32_t is_mxfp8;
} Inkling2Layer;

typedef struct Inkling2State
{
	CudaStagePackState pack_state;
	uint32_t mxfp8_layer_mask;
	const float *embed_norm, *head_norm, *output_query, *loop_msg_queries;
	Inkling2Layer layers[INK2_LAYERS];
	LmKvShardView kv_views[INK2_LOGICAL_LAYERS];
	float *conv_k, *conv_v, *conv_attn, *conv_mlp;
	float *block_states, *prev_block_state, *prev_hidden, *pre_loop_hidden;
	float *hidden_f32, *residual_f32, *attn_res_out, *msg_out, *gated_f32;
	uint16_t *gate_cat_bf16, *gate_low_bf16, *gate_fg_bf16, *gate_mg_bf16;
	uint16_t *q_in_bf16, *k_in_bf16, *v_in_bf16, *q_bf16, *k_raw_bf16, *k_bf16, *v_raw_bf16, *v_bf16;
	uint16_t *dyn_w_bf16, *rel_bf16, *sink_bf16, *gate_attn_bf16, *attn_out_bf16, *proj_bf16, *sconv_out_bf16;
	uint16_t *router_logits_bf16, *moe_inter_bf16, *moe_packed_out;
	uint32_t *route_idx, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	float *route_wt, *attn_split_buf;
} Inkling2State;

typedef struct Inkling2Frame { const SparkStageRunnerStep *step; SparkGpuStream stream; } Inkling2Frame;

static inline CudaStageState *Ink2Base(Inkling2State *s) { return &s->pack_state.base; }
static inline const CudaStageState *Ink2BaseC(const Inkling2State *s) { return &s->pack_state.base; }

static inline SparkStatus Ink2Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const int32_t rc = rows <= 8u
		? LmDenseRowsC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, 0u, step->multiprocessors, stream)
		: LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, 0u, 0u, step->multiprocessors, stream);
	return rc == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Ink2RunMsgGate(Inkling2State *s, const Inkling2CtrlWeights *ctrl, const float *h_in, const float *msg_in,
	float *out_f32, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cnt = rows * INK2_HIDDEN;
	SparkStatus st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_msg_gate_prep_f32, rows, 1u, 1u, 256u, stream,
			SG_P(h_in), SG_P(msg_in), SG_P(s->gate_cat_bf16), SG_U32(rows), SG_U32(INK2_HIDDEN), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2Linear(ctrl->down, s->gate_cat_bf16, s->gate_low_bf16, rows, INK2_HIDDEN * 2u, INK2_GATE_RANK, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2Linear(ctrl->forget, s->gate_low_bf16, s->gate_fg_bf16, rows, INK2_GATE_RANK, INK2_HIDDEN, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2Linear(ctrl->gain, s->gate_low_bf16, s->gate_mg_bf16, rows, INK2_GATE_RANK, INK2_HIDDEN, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_msg_gate_mix_f32, ((cnt >> 2u) + 255u) / 256u, 1u, 1u, 256u, stream,
			SG_P(h_in), SG_P(msg_in), SG_P(s->gate_fg_bf16), SG_P(s->gate_mg_bf16), SG_P(out_f32), SG_U32(cnt)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunSconvStatic(const uint16_t *x_bf16, const float *weight_f32, float *conv_state, uint16_t *out_bf16,
	uint32_t width, float inv_scale, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t gx = (width + 255u) / 256u;
	if ( step->rows > 32u && step->sequences == 1u )
	{
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_sconv_static_par, gx, (step->rows + 31u) / 32u, 1u, 256u, stream,
				SG_P(x_bf16), SG_P(weight_f32), SG_P(conv_state), SG_P(step->sequence_row_begin), SG_P(step->sequence_row_indices),
				SG_P(step->recurrent_index), SG_P(out_bf16), SG_U32(width), SG_F32(inv_scale)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_sconv_save_state, gx, 1u, 1u, 256u, stream,
				SG_P(x_bf16), SG_P(conv_state), SG_P(step->sequence_row_begin), SG_P(step->sequence_row_indices),
				SG_P(step->recurrent_index), SG_U32(width), SG_U32(step->commit)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_sconv_static, gx, step->sequences, 1u, 256u, stream,
			SG_P(x_bf16), SG_P(weight_f32), SG_P(conv_state), SG_P(step->sequence_row_begin), SG_P(step->sequence_row_indices),
			SG_P(step->recurrent_index), SG_P(0), SG_P(out_bf16), SG_U32(step->sequences), SG_U32(width), SG_U32(step->commit), SG_F32(inv_scale)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunSconvDynamic(const uint16_t *x_bf16, const float *weight_f32, const uint16_t *dyn_w_bf16, float *conv_state,
	uint16_t *out_bf16, uint32_t width, uint32_t kv_heads, uint32_t head_dim, float inv_scale,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t gx = (width + 255u) / 256u;
	if ( step->rows > 32u && step->sequences == 1u )
	{
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_sconv_dynamic_par, gx, (step->rows + 31u) / 32u, 1u, 256u, stream,
				SG_P(x_bf16), SG_P(weight_f32), SG_P(dyn_w_bf16), SG_P(conv_state), SG_P(step->sequence_row_begin), SG_P(step->sequence_row_indices),
				SG_P(step->recurrent_index), SG_P(out_bf16), SG_U32(width), SG_U32(kv_heads), SG_U32(head_dim), SG_F32(inv_scale)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_sconv_save_state, gx, 1u, 1u, 256u, stream,
				SG_P(x_bf16), SG_P(conv_state), SG_P(step->sequence_row_begin), SG_P(step->sequence_row_indices),
				SG_P(step->recurrent_index), SG_U32(width), SG_U32(step->commit)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_sconv_dynamic, gx, step->sequences, 1u, 256u, stream,
			SG_P(x_bf16), SG_P(weight_f32), SG_P(dyn_w_bf16), SG_P(conv_state), SG_P(step->sequence_row_begin), SG_P(step->sequence_row_indices),
			SG_P(step->recurrent_index), SG_P(0), SG_P(out_bf16), SG_U32(step->sequences), SG_U32(width), SG_U32(kv_heads), SG_U32(head_dim), SG_U32(step->commit), SG_F32(inv_scale)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunLayer(Inkling2State *s, uint32_t l, uint32_t cache_l, bool has_msg, uint32_t *n_blocks,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Inkling2Layer *L = &s->layers[l];
	const uint32_t rows = step->rows, H = INK2_HIDDEN, row_floats = rows * H, vec_grid = ((row_floats >> 2u) + 255u) / 256u;
	const bool is_full = Ink2IsFull(l), is_boundary = (l % INK2_PERIOD) == 0u;
	const float inv_sqrt_h = 1.0f / sqrtf((float)H), inv_s5 = 1.0f / sqrtf((float)(INK2_SCONV_KERNEL + 1u));
	const float inv_s9 = 1.0f / sqrtf((float)(2u * INK2_SCONV_KERNEL + 1u)), qk_scale = 1.0f / sqrtf((float)INK2_HEAD_DIM);
	const uint64_t conv_kv_stride = (uint64_t)Ink2BaseC(s)->slots * INK2_KV_WIDTH * INK2_SCONV_STATE;
	const uint64_t conv_h_stride = (uint64_t)Ink2BaseC(s)->slots * H * INK2_SCONV_STATE;
	const float *q_res = s->hidden_f32, *k_res = s->hidden_f32, *v_res = s->hidden_f32;
	const float *msg_q = 0, *msg_k = 0, *msg_v = 0, *msg_mlp = 0, *mlp_in_f32;
	const uint16_t *k_in = s->q_in_bf16, *v_in = s->q_in_bf16;
	SparkStatus st = SPARK_STATUS_OK;

	if ( l > 0u )
	{
		const uint32_t nq = is_full ? 3u : 1u;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_attn_res_f32, rows, 1u, 1u, 256u, stream,
				SG_P(s->block_states), SG_P(s->hidden_f32), SG_P(L->attn_query), SG_P(s->attn_res_out),
				SG_U32(rows), SG_U32(rows), SG_U32(H), SG_U32(*n_blocks), SG_U32(nq), SG_F32(INK2_EPSILON), SG_F32(inv_sqrt_h)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		q_res = s->attn_res_out;
		k_res = is_full ? s->attn_res_out + row_floats : s->attn_res_out;
		v_res = is_full ? s->attn_res_out + 2u * row_floats : s->attn_res_out;
	}
	if ( has_msg )
	{
		const float *mq_ptr = s->loop_msg_queries + (uint64_t)(l - INK2_LOOP_START) * 4u * H;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_attn_res_f32, rows, 1u, 1u, 256u, stream,
				SG_P(s->prev_block_state), SG_P(s->prev_hidden), SG_P(mq_ptr), SG_P(s->msg_out),
				SG_U32(rows), SG_U32(rows), SG_U32(H), SG_U32(1u), SG_U32(4u), SG_F32(INK2_EPSILON), SG_F32(inv_sqrt_h)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		msg_q = s->msg_out; msg_k = s->msg_out + row_floats; msg_v = s->msg_out + 2u * row_floats; msg_mlp = s->msg_out + 3u * row_floats;
		if ( (st = Ink2RunMsgGate(s, &L->ctrl_q, q_res, msg_q, s->gated_f32, step, stream)) != SPARK_STATUS_OK ) return st;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
				SG_P(s->gated_f32), SG_P(is_full ? L->q_input_norm : L->attn_norm), SG_P(s->q_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (st = Ink2RunMsgGate(s, &L->ctrl_k, k_res, msg_k, s->gated_f32, step, stream)) != SPARK_STATUS_OK ) return st;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
				SG_P(s->gated_f32), SG_P(is_full ? L->k_input_norm : L->attn_norm), SG_P(s->k_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (st = Ink2RunMsgGate(s, &L->ctrl_v, v_res, msg_v, s->gated_f32, step, stream)) != SPARK_STATUS_OK ) return st;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
				SG_P(s->gated_f32), SG_P(is_full ? L->v_input_norm : L->attn_norm), SG_P(s->v_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		k_in = s->k_in_bf16; v_in = s->v_in_bf16;
	}
	else if ( is_full )
	{
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
				SG_P(q_res), SG_P(L->q_input_norm), SG_P(s->q_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
				SG_P(k_res), SG_P(L->k_input_norm), SG_P(s->k_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
				SG_P(v_res), SG_P(L->v_input_norm), SG_P(s->v_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		k_in = s->k_in_bf16; v_in = s->v_in_bf16;
	}
	else if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
			SG_P(q_res), SG_P(L->attn_norm), SG_P(s->q_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->q_proj, s->q_in_bf16, s->q_bf16, rows, H, INK2_Q_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_qkvr_norm_bf16, rows, INK2_HEADS, 1u, 128u, stream,
			SG_P(s->q_bf16), SG_P(L->q_clip_scale), SG_P(step->positions), SG_U32(rows), SG_U32(INK2_HEADS), SG_U32(INK2_HEAD_DIM),
			SG_U32(is_full ? 3u : 1u), SG_F32(INK2_QK_CLIP), SG_F32(INK2_LOG_ALPHA), SG_F32(INK2_LOGN_FLOOR), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->k_proj, k_in, s->k_raw_bf16, rows, H, INK2_KV_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( is_full )
	{
		if ( (st = Ink2Linear(L->k_sconv_proj, k_in, s->dyn_w_bf16, rows, H, INK2_KV_HEADS * INK2_SCONV_KERNEL, step, stream)) != SPARK_STATUS_OK ) return st;
		if ( (st = Ink2RunSconvDynamic(s->k_raw_bf16, L->k_sconv, s->dyn_w_bf16, s->conv_k + (uint64_t)cache_l * conv_kv_stride, s->k_bf16, INK2_KV_WIDTH, INK2_KV_HEADS, INK2_HEAD_DIM, inv_s9, step, stream)) != SPARK_STATUS_OK ) return st;
	}
	else if ( (st = Ink2RunSconvStatic(s->k_raw_bf16, L->k_sconv, s->conv_k + (uint64_t)cache_l * conv_kv_stride, s->k_bf16, INK2_KV_WIDTH, inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_qkvr_norm_bf16, rows, INK2_KV_HEADS, 1u, 128u, stream,
			SG_P(s->k_bf16), SG_P(0), SG_P(step->positions), SG_U32(rows), SG_U32(INK2_KV_HEADS), SG_U32(INK2_HEAD_DIM),
			SG_U32(0u), SG_F32(INK2_QK_CLIP), SG_F32(INK2_LOG_ALPHA), SG_F32(INK2_LOGN_FLOOR), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->v_proj, v_in, s->v_raw_bf16, rows, H, INK2_KV_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( is_full )
	{
		if ( (st = Ink2Linear(L->v_sconv_proj, v_in, s->dyn_w_bf16, rows, H, INK2_KV_HEADS * INK2_SCONV_KERNEL, step, stream)) != SPARK_STATUS_OK ) return st;
		if ( (st = Ink2RunSconvDynamic(s->v_raw_bf16, L->v_sconv, s->dyn_w_bf16, s->conv_v + (uint64_t)cache_l * conv_kv_stride, s->v_bf16, INK2_KV_WIDTH, INK2_KV_HEADS, INK2_HEAD_DIM, inv_s9, step, stream)) != SPARK_STATUS_OK ) return st;
	}
	else if ( (st = Ink2RunSconvStatic(s->v_raw_bf16, L->v_sconv, s->conv_v + (uint64_t)cache_l * conv_kv_stride, s->v_bf16, INK2_KV_WIDTH, inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_qkvr_norm_bf16, rows, INK2_KV_HEADS, 1u, 128u, stream,
			SG_P(s->v_bf16), SG_P(0), SG_P(step->positions), SG_U32(rows), SG_U32(INK2_KV_HEADS), SG_U32(INK2_HEAD_DIM),
			SG_U32(4u), SG_F32(INK2_QK_CLIP), SG_F32(INK2_LOG_ALPHA), SG_F32(INK2_LOGN_FLOOR), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( INK2_LAUNCH(INKLING2SKL2_ink2_kv_store_bf16, rows, 1u, 1u, 256u, stream,
			SG_V(s->kv_views[cache_l]), SG_P(s->k_bf16), SG_P(s->v_bf16), SG_P(step->sequence_of_row), SG_P(step->positions), SG_U32(rows), SG_U32(INK2_KV_WIDTH)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->r_proj, s->q_in_bf16, s->rel_bf16, rows, H, INK2_R_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_qkvr_norm_bf16, rows, INK2_HEADS, 1u, 128u, stream,
			SG_P(s->rel_bf16), SG_P(L->rel_clip_scale), SG_P(step->positions), SG_U32(rows), SG_U32(INK2_HEADS), SG_U32(INK2_D_REL),
			SG_U32(is_full ? 3u : 1u), SG_F32(INK2_REL_CLIP), SG_F32(INK2_LOG_ALPHA), SG_F32(INK2_LOGN_FLOOR), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->sink_proj, s->q_in_bf16, s->sink_bf16, rows, H, INK2_HEADS, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2Linear(L->gate_attn, s->q_in_bf16, s->gate_attn_bf16, rows, H, INK2_Q_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;

	const uint32_t win = is_full ? 0u : INK2_SLIDING_WINDOW;
	if ( rows <= 8u )
	{
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_gqa_rel_sink_splitk, rows, INK2_KV_HEADS, 32u, 96u, stream,
				SG_V(s->kv_views[cache_l]), SG_P(s->q_bf16), SG_P(s->rel_bf16), SG_P(L->rel_proj_t),
				SG_P(step->sequence_of_row), SG_P(step->context_length), SG_P(step->positions), SG_P(s->attn_split_buf),
				SG_U32(rows), SG_U32(win), SG_U32(INK2_REL_EXTENT), SG_F32(qk_scale)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_gqa_rel_sink_reduce, rows, INK2_HEADS, 1u, 32u, stream,
				SG_P(s->attn_split_buf), SG_P(s->sink_bf16), SG_P(s->gate_attn_bf16), SG_P(s->attn_out_bf16), SG_U32(rows)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( step->sequences == 1u )
	{
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_fa_prefill_tc, INK2_HEADS, (rows + 63u) / 64u, 1u, 128u, stream,
				SG_V(s->kv_views[cache_l]), SG_P(s->q_bf16), SG_P(s->rel_bf16), SG_P(L->rel_proj_t), SG_P(s->sink_bf16), SG_P(s->gate_attn_bf16),
				SG_P(step->sequence_of_row), SG_P(step->context_length), SG_P(step->positions), SG_P(s->attn_out_bf16),
				SG_U32(rows), SG_U32(win), SG_U32(INK2_REL_EXTENT), SG_F32(qk_scale)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( INK2_LAUNCH(INKLING2SKL2_ink2_gqa_rel_sink_prefill, (rows + 3u) / 4u, INK2_KV_HEADS, 1u, 96u, stream,
			SG_V(s->kv_views[cache_l]), SG_P(s->q_bf16), SG_P(s->rel_bf16), SG_P(L->rel_proj_t), SG_P(s->sink_bf16), SG_P(s->gate_attn_bf16),
			SG_P(step->sequence_of_row), SG_P(step->context_length), SG_P(step->positions), SG_P(s->attn_out_bf16),
			SG_U32(rows), SG_U32(win), SG_U32(INK2_REL_EXTENT), SG_F32(qk_scale)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->o_proj, s->attn_out_bf16, s->proj_bf16, rows, INK2_Q_WIDTH, H, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2RunSconvStatic(s->proj_bf16, L->attn_sconv, s->conv_attn + (uint64_t)cache_l * conv_h_stride, s->sconv_out_bf16, H, inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;

	if ( is_boundary )
	{
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_copy_f32, vec_grid, 1u, 1u, 256u, stream,
				SG_P(s->hidden_f32), SG_P(s->block_states + (uint64_t)(*n_blocks) * row_floats), SG_U32(row_floats)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(*n_blocks)++;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_bf16_to_f32, vec_grid, 1u, 1u, 256u, stream,
				SG_P(s->sconv_out_bf16), SG_P(s->residual_f32), SG_U32(row_floats)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( INK2_LAUNCH(INKLING2SKL2_ink2_add_f32_bf16, vec_grid, 1u, 1u, 256u, stream,
			SG_P(s->hidden_f32), SG_P(s->sconv_out_bf16), SG_P(s->residual_f32), SG_U32(row_floats)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( INK2_LAUNCH(INKLING2SKL2_ink2_attn_res_f32, rows, 1u, 1u, 256u, stream,
			SG_P(s->block_states), SG_P(s->residual_f32), SG_P(L->mlp_query), SG_P(s->attn_res_out),
			SG_U32(rows), SG_U32(rows), SG_U32(H), SG_U32(*n_blocks), SG_U32(1u), SG_F32(INK2_EPSILON), SG_F32(inv_sqrt_h)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	mlp_in_f32 = s->attn_res_out;
	if ( has_msg )
	{
		if ( (st = Ink2RunMsgGate(s, &L->ctrl_mlp, s->attn_res_out, msg_mlp, s->gated_f32, step, stream)) != SPARK_STATUS_OK ) return st;
		mlp_in_f32 = s->gated_f32;
	}
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
			SG_P(mlp_in_f32), SG_P(L->mlp_norm), SG_P(s->q_in_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( (st = Ink2Linear(L->gate_weight, s->q_in_bf16, s->router_logits_bf16, rows, H, INK2_EXPERTS, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_moe_route_f32, rows, 1u, 1u, 32u, stream,
			SG_P(s->router_logits_bf16), SG_P(L->gate_bias), SG_P(s->route_idx), SG_P(s->route_wt),
			SG_U32(rows), SG_U32(INK2_EXPERTS), SG_U32(INK2_TOP_K), SG_F32(INK2_ROUTE_SCALE)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	if ( rows <= 4u )
	{
		const uint32_t w1w3_k = L->is_mxfp8 != 0u ? INKLING2SKL2_ink2_moe_mxfp8_w1w3 : INKLING2SKL2_ink2_moe_nvfp4_w1w3;
		const uint32_t w2_k = L->is_mxfp8 != 0u ? INKLING2SKL2_ink2_moe_mxfp8_w2_acc : INKLING2SKL2_ink2_moe_nvfp4_w2_acc;
		if ( INK2_LAUNCH(w1w3_k, rows * INK2_TOP_K, (INK2_INTER + 31u) / 32u, 1u, 256u, stream,
				SG_P(L->moe_w1), SG_P(L->moe_w1_scale), SG_P(L->moe_w3), SG_P(L->moe_w3_scale), SG_P(s->q_in_bf16),
				SG_P(s->route_idx), SG_P(s->moe_inter_bf16), SG_U32(rows), SG_U32(INK2_LOCAL_EXPERTS), SG_U32(INK2_TOP_K),
				SG_U32(H), SG_U32(INK2_INTER), SG_F32(INK2_GATE_CAP), SG_F32(INK2_UP_CAP)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(w2_k, rows, (H + 15u) / 16u, 1u, 256u, stream,
				SG_P(L->moe_w2), SG_P(L->moe_w2_scale), SG_P(s->moe_inter_bf16), SG_P(s->route_idx), SG_P(s->route_wt),
				SG_P(s->proj_bf16), SG_U32(rows), SG_U32(INK2_LOCAL_EXPERTS), SG_U32(INK2_TOP_K), SG_U32(H), SG_U32(INK2_INTER)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( LmRouteBuildC(INK2_LOCAL_EXPERTS, s->route_idx, rows, rows * INK2_TOP_K, INK2_TOP_K,
				s->group_row_offset, s->route_packed_row, s->route_source_token,
				INK2_INTER, H, 64u, 128u, s->tile_prefix_up, s->tile_prefix_down, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t w1w3_k = L->is_mxfp8 != 0u
			? (rows >= 512u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m32 : INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m16))
			: (rows >= 512u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m32 : INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m16));
		const uint32_t w2_k = L->is_mxfp8 != 0u
			? (rows >= 512u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m32 : INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m16))
			: (rows >= 512u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m64 : (rows >= 128u ? INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m32 : INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m16));
		if ( INK2_LAUNCH(w1w3_k, INK2_LOCAL_EXPERTS * ((INK2_INTER + 63u) / 64u), 1u, 1u, 256u, stream,
				SG_P(L->moe_w1), SG_P(L->moe_w1_scale), SG_P(L->moe_w3), SG_P(L->moe_w3_scale), SG_P(s->q_in_bf16), SG_P(s->moe_inter_bf16),
				SG_P(s->group_row_offset), SG_P(s->route_source_token), SG_U32(INK2_LOCAL_EXPERTS), SG_U32(H), SG_U32(INK2_INTER),
				SG_F32(INK2_GATE_CAP), SG_F32(INK2_UP_CAP)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(w2_k, INK2_LOCAL_EXPERTS * ((H + 127u) / 128u), 1u, 1u, 256u, stream,
				SG_P(L->moe_w2), SG_P(L->moe_w2_scale), SG_P(L->moe_w2), SG_P(L->moe_w2_scale), SG_P(s->moe_inter_bf16), SG_P(s->moe_packed_out),
				SG_P(s->group_row_offset), SG_P(s->route_source_token), SG_U32(INK2_LOCAL_EXPERTS), SG_U32(INK2_INTER), SG_U32(H),
				SG_F32(0.0f), SG_F32(0.0f)) != SPARK_GPU_SUCCESS ||
			LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row, s->route_idx, s->route_wt,
				(const uint16_t *)0, s->proj_bf16, rows, INK2_TOP_K, INK2_LOCAL_EXPERTS, H, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}

	if ( (st = Ink2RunSconvStatic(s->proj_bf16, L->mlp_sconv, s->conv_mlp + (uint64_t)cache_l * conv_h_stride, s->sconv_out_bf16, H, inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_add_f32_bf16, vec_grid, 1u, 1u, 256u, stream,
			SG_P(s->residual_f32), SG_P(s->sconv_out_bf16), SG_P(s->hidden_f32), SG_U32(row_floats)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2Step(void *model, const SparkStageRunnerStep *step, void *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	CudaStageState *b = Ink2Base(s);
	if ( s == 0 || step == 0 || step->rows == 0u || step->rows > b->max_rows || step->sequences > b->slots || b->kv_attached == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = step->rows, H = INK2_HIDDEN, row_floats = rows * H, copy_grid = ((row_floats >> 2u) + 255u) / 256u;
	const float inv_sqrt_h = 1.0f / sqrtf((float)H);
	uint32_t n_blocks = 0u, pre_loop_blocks;
	SparkStatus st = SPARK_STATUS_OK;

	if ( INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_bf16_to_f32, rows, 1u, 1u, 256u, stream,
			SG_P(step->hidden_bf16), SG_P(s->embed_norm), SG_P(s->hidden_f32), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < INK2_LOOP_START; ++l )
		if ( (st = Ink2RunLayer(s, l, l, false, &n_blocks, step, stream)) != SPARK_STATUS_OK ) return st;
	pre_loop_blocks = n_blocks;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_copy_f32, copy_grid, 1u, 1u, 256u, stream,
			SG_P(s->hidden_f32), SG_P(s->pre_loop_hidden), SG_U32(row_floats)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = INK2_LOOP_START; l < INK2_LOOP_END; ++l )
		if ( (st = Ink2RunLayer(s, l, l, false, &n_blocks, step, stream)) != SPARK_STATUS_OK ) return st;
	for ( uint32_t pass = 1u; pass < INK2_LOOP_PASSES; ++pass )
	{
		const uint32_t prev_block_idx = pre_loop_blocks + 1u;
		const uint32_t cache_base = INK2_LAYERS + (pass - 1u) * INK2_LOOP_LAYERS;
		if ( INK2_LAUNCH(INKLING2SKL2_ink2_copy_f32, copy_grid, 1u, 1u, 256u, stream,
				SG_P(s->block_states + (uint64_t)prev_block_idx * row_floats), SG_P(s->prev_block_state), SG_U32(row_floats)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_copy_f32, copy_grid, 1u, 1u, 256u, stream,
				SG_P(s->hidden_f32), SG_P(s->prev_hidden), SG_U32(row_floats)) != SPARK_GPU_SUCCESS ||
			INK2_LAUNCH(INKLING2SKL2_ink2_copy_f32, copy_grid, 1u, 1u, 256u, stream,
				SG_P(s->pre_loop_hidden), SG_P(s->hidden_f32), SG_U32(row_floats)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		n_blocks = pre_loop_blocks;
		for ( uint32_t l = INK2_LOOP_START; l < INK2_LOOP_END; ++l )
			if ( (st = Ink2RunLayer(s, l, cache_base + (l - INK2_LOOP_START), true, &n_blocks, step, stream)) != SPARK_STATUS_OK ) return st;
	}
	for ( uint32_t l = INK2_LOOP_END; l < INK2_LAYERS; ++l )
		if ( (st = Ink2RunLayer(s, l, l, false, &n_blocks, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( INK2_LAUNCH(INKLING2SKL2_ink2_attn_res_f32, rows, 1u, 1u, 256u, stream,
			SG_P(s->block_states), SG_P(s->hidden_f32), SG_P(s->output_query), SG_P(s->attn_res_out),
			SG_U32(rows), SG_U32(rows), SG_U32(H), SG_U32(n_blocks), SG_U32(1u), SG_F32(INK2_EPSILON), SG_F32(inv_sqrt_h)) != SPARK_GPU_SUCCESS ||
		INK2_LAUNCH(INKLING2SKL2_ink2_rmsnorm_f32_to_bf16, rows, 1u, 1u, 256u, stream,
			SG_P(s->attn_res_out), SG_P(s->head_norm), SG_P(step->hidden_bf16), SG_U32(rows), SG_U32(H), SG_F32(INK2_EPSILON)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus Ink2StepBegin(void *model, const SparkStageRunnerStep *step, void *stream, void *frame_raw)
{ (void)model; Inkling2Frame *f = (Inkling2Frame *)frame_raw; f->step = step; f->stream = (SparkGpuStream)stream; return SPARK_STATUS_OK; }

static inline SparkStatus Ink2StepLayer(void *model, void *frame_raw, uint32_t index, void *stream)
{ (void)stream; Inkling2Frame *f = (Inkling2Frame *)frame_raw; return index == 0u ? Ink2Step(model, f->step, (void *)f->stream) : SPARK_STATUS_OK; }

static inline SparkStatus Ink2StepEnd(void *model, void *frame_raw, SparkStatus status, void *stream)
{ (void)model; (void)frame_raw; (void)stream; return status; }

static inline uint32_t Ink2Accepts(const SparkStageRunnerConfiguration *cfg)
{ return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u; }

static inline SparkStatus Ink2ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Inkling2State *s = (Inkling2State *)model;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", INK2_HIDDEN }, { "layers", INK2_LAYERS },
		{ "vocab", INK2_VOCAB }, { "experts", INK2_EXPERTS }, { "top_k", INK2_TOP_K }, { "intermediate", INK2_INTER },
		{ "loop_start", INK2_LOOP_START }, { "loop_end", INK2_LOOP_END }, { "loop_passes", INK2_LOOP_PASSES }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(INK2_TAG, &s->pack_state.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	s->mxfp8_layer_mask = 0u;
	(void)SparkNamedPackConfigU32(&s->pack_state.pack, "mxfp8_layer_mask", &s->mxfp8_layer_mask);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2HeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	Inkling2State *s = (Inkling2State *)model;
	geometry->tree_verify = 0u; geometry->head_prenormed = 1u; geometry->logit_softcap = INK2_LOGIT_SOFTCAP; geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(INK2_TAG, &s->pack_state.pack, INK2_TP, INK2_VOCAB, INK2_HIDDEN, geometry, false, false, true);
}

static inline uint32_t Ink2RecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const Inkling2State *s = (const Inkling2State *)model;
	const uint64_t kv_w = (uint64_t)INK2_KV_WIDTH * INK2_SCONV_STATE * sizeof(float);
	const uint64_t h_w = (uint64_t)INK2_HIDDEN * INK2_SCONV_STATE * sizeof(float);
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->conv_k, kv_w, INK2_LOGICAL_LAYERS };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->conv_v, kv_w, INK2_LOGICAL_LAYERS };
	parts[2] = (CudaStageRecurrent){ (uint8_t *)s->conv_attn, h_w, INK2_LOGICAL_LAYERS };
	parts[3] = (CudaStageRecurrent){ (uint8_t *)s->conv_mlp, h_w, INK2_LOGICAL_LAYERS };
	return 4u;
}

static inline uint64_t Ink2PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Inkling2State *s = (Inkling2State *)model;
	const uint64_t rows = Ink2BaseC(s)->max_rows, slots = Ink2BaseC(s)->slots, H = INK2_HIDDEN;
	const uint64_t rf = rows * H * sizeof(float), rb = rows * H * sizeof(uint16_t);
	const uint64_t ckv = (uint64_t)INK2_LOGICAL_LAYERS * slots * INK2_KV_WIDTH * INK2_SCONV_STATE * sizeof(float);
	const uint64_t ch = (uint64_t)INK2_LOGICAL_LAYERS * slots * H * INK2_SCONV_STATE * sizeof(float);
	const CudaStageSlice plan[] = {
		{ (void **)&s->conv_k, lane == 0u ? ckv : 0u }, { (void **)&s->conv_v, lane == 0u ? ckv : 0u },
		{ (void **)&s->conv_attn, lane == 0u ? ch : 0u }, { (void **)&s->conv_mlp, lane == 0u ? ch : 0u },
		{ (void **)&s->block_states, INK2_MAX_BLOCKS * rf }, { (void **)&s->prev_block_state, rf },
		{ (void **)&s->prev_hidden, rf }, { (void **)&s->pre_loop_hidden, rf },
		{ (void **)&s->hidden_f32, rf }, { (void **)&s->residual_f32, rf },
		{ (void **)&s->attn_res_out, 4u * rf }, { (void **)&s->msg_out, 4u * rf }, { (void **)&s->gated_f32, rf },
		{ (void **)&s->gate_cat_bf16, 2u * rb }, { (void **)&s->gate_low_bf16, rows * INK2_GATE_RANK * sizeof(uint16_t) },
		{ (void **)&s->gate_fg_bf16, rb }, { (void **)&s->gate_mg_bf16, rb },
		{ (void **)&s->q_in_bf16, rb }, { (void **)&s->k_in_bf16, rb }, { (void **)&s->v_in_bf16, rb },
		{ (void **)&s->q_bf16, rows * INK2_Q_WIDTH * sizeof(uint16_t) },
		{ (void **)&s->k_raw_bf16, rows * INK2_KV_WIDTH * sizeof(uint16_t) }, { (void **)&s->k_bf16, rows * INK2_KV_WIDTH * sizeof(uint16_t) },
		{ (void **)&s->v_raw_bf16, rows * INK2_KV_WIDTH * sizeof(uint16_t) }, { (void **)&s->v_bf16, rows * INK2_KV_WIDTH * sizeof(uint16_t) },
		{ (void **)&s->dyn_w_bf16, rows * INK2_KV_HEADS * INK2_SCONV_KERNEL * sizeof(uint16_t) },
		{ (void **)&s->rel_bf16, rows * INK2_R_WIDTH * sizeof(uint16_t) }, { (void **)&s->sink_bf16, rows * INK2_HEADS * sizeof(uint16_t) },
		{ (void **)&s->gate_attn_bf16, rows * INK2_Q_WIDTH * sizeof(uint16_t) }, { (void **)&s->attn_out_bf16, rows * INK2_Q_WIDTH * sizeof(uint16_t) },
		{ (void **)&s->proj_bf16, rb }, { (void **)&s->sconv_out_bf16, rb },
		{ (void **)&s->router_logits_bf16, rows * INK2_EXPERTS * sizeof(uint16_t) },
		{ (void **)&s->route_idx, rows * INK2_TOP_K * sizeof(uint32_t) }, { (void **)&s->route_wt, rows * INK2_TOP_K * sizeof(float) },
		{ (void **)&s->moe_inter_bf16, rows * INK2_TOP_K * INK2_INTER * sizeof(uint16_t) },
		{ (void **)&s->moe_packed_out, rows * INK2_TOP_K * H * sizeof(uint16_t) },
		{ (void **)&s->group_row_offset, (INK2_LOCAL_EXPERTS + 1u) * sizeof(uint32_t) },
		{ (void **)&s->route_packed_row, rows * INK2_TOP_K * sizeof(uint32_t) },
		{ (void **)&s->route_source_token, rows * INK2_TOP_K * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, (INK2_LOCAL_EXPERTS + 1u) * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_down, (INK2_LOCAL_EXPERTS + 1u) * sizeof(uint32_t) },
		{ (void **)&s->attn_split_buf, 8u * INK2_HEADS * 32u * 130u * sizeof(float) },
		{ (void **)&Ink2Base(s)->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u }
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus Ink2GlobalTensorsFn(void *model, CudaStageTensors *t)
{
	Inkling2State *s = (Inkling2State *)model;
	const uint64_t hb = (uint64_t)INK2_HIDDEN * sizeof(float);
	CudaStageTensorsAdd(t, "embed_norm", "f32", hb, (const void **)&s->embed_norm, 0u);
	CudaStageTensorsAdd(t, "head_norm", "f32", hb, (const void **)&s->head_norm, 0u);
	CudaStageTensorsAdd(t, "attn_res.output_query", "f32", hb, (const void **)&s->output_query, 0u);
	CudaStageTensorsAdd(t, "loop.message_queries", "f32", (uint64_t)INK2_LOOP_LAYERS * 4u * hb, (const void **)&s->loop_msg_queries, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2LayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Layer *L = &s->layers[index];
	const bool is_full = Ink2IsFull(index), is_loop = index >= INK2_LOOP_START && index < INK2_LOOP_END;
	const uint64_t H = INK2_HIDDEN, hb = H * sizeof(float), b2 = sizeof(uint16_t);
	if ( index > 0u ) CudaStageTensorsAdd(t, "attn_res.attn_query", "f32", (is_full ? 3u : 1u) * hb, (const void **)&L->attn_query, 0u);
	CudaStageTensorsAdd(t, "attn_res.mlp_query", "f32", hb, (const void **)&L->mlp_query, 0u);
	if ( is_full )
	{
		CudaStageTensorsAdd(t, "q_input_norm", "f32", hb, (const void **)&L->q_input_norm, 0u);
		CudaStageTensorsAdd(t, "k_input_norm", "f32", hb, (const void **)&L->k_input_norm, 0u);
		CudaStageTensorsAdd(t, "v_input_norm", "f32", hb, (const void **)&L->v_input_norm, 0u);
	}
	else CudaStageTensorsAdd(t, "attn_norm", "f32", hb, (const void **)&L->attn_norm, 0u);
	CudaStageTensorsAdd(t, "mlp_norm", "f32", hb, (const void **)&L->mlp_norm, 0u);
	CudaStageTensorsAdd(t, "attn.q_proj", "bf16", (uint64_t)INK2_Q_WIDTH * H * b2, (const void **)&L->q_proj, 0u);
	CudaStageTensorsAdd(t, "attn.k_proj", "bf16", (uint64_t)INK2_KV_WIDTH * H * b2, (const void **)&L->k_proj, 0u);
	CudaStageTensorsAdd(t, "attn.v_proj", "bf16", (uint64_t)INK2_KV_WIDTH * H * b2, (const void **)&L->v_proj, 0u);
	CudaStageTensorsAdd(t, "attn.r_proj", "bf16", (uint64_t)INK2_R_WIDTH * H * b2, (const void **)&L->r_proj, 0u);
	CudaStageTensorsAdd(t, "attn.gate_attn", "bf16", (uint64_t)INK2_Q_WIDTH * H * b2, (const void **)&L->gate_attn, 0u);
	CudaStageTensorsAdd(t, "attn.sink_proj", "bf16", (uint64_t)INK2_HEADS * H * b2, (const void **)&L->sink_proj, 0u);
	CudaStageTensorsAdd(t, "attn.o_proj", "bf16", H * (uint64_t)INK2_Q_WIDTH * b2, (const void **)&L->o_proj, 0u);
	CudaStageTensorsAdd(t, "attn.q_clip_scale", "f32", (uint64_t)INK2_Q_WIDTH * sizeof(float), (const void **)&L->q_clip_scale, 0u);
	CudaStageTensorsAdd(t, "attn.rel_clip_scale", "f32", (uint64_t)INK2_R_WIDTH * sizeof(float), (const void **)&L->rel_clip_scale, 0u);
	CudaStageTensorsAdd(t, "attn.rel_proj_t", "f32", (uint64_t)INK2_REL_EXTENT * INK2_D_REL * sizeof(float), (const void **)&L->rel_proj_t, 0u);
	if ( is_full )
	{
		CudaStageTensorsAdd(t, "attn.k_sconv_static", "f32", (uint64_t)INK2_SCONV_KERNEL * INK2_KV_WIDTH * sizeof(float), (const void **)&L->k_sconv, 0u);
		CudaStageTensorsAdd(t, "attn.k_sconv_proj", "bf16", (uint64_t)INK2_KV_HEADS * INK2_SCONV_KERNEL * H * b2, (const void **)&L->k_sconv_proj, 0u);
		CudaStageTensorsAdd(t, "attn.v_sconv_static", "f32", (uint64_t)INK2_SCONV_KERNEL * INK2_KV_WIDTH * sizeof(float), (const void **)&L->v_sconv, 0u);
		CudaStageTensorsAdd(t, "attn.v_sconv_proj", "bf16", (uint64_t)INK2_KV_HEADS * INK2_SCONV_KERNEL * H * b2, (const void **)&L->v_sconv_proj, 0u);
	}
	else
	{
		CudaStageTensorsAdd(t, "attn.k_sconv", "f32", (uint64_t)INK2_KV_WIDTH * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->k_sconv, 0u);
		CudaStageTensorsAdd(t, "attn.v_sconv", "f32", (uint64_t)INK2_KV_WIDTH * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->v_sconv, 0u);
	}
	CudaStageTensorsAdd(t, "attn_sconv", "f32", H * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->attn_sconv, 0u);
	CudaStageTensorsAdd(t, "mlp_sconv", "f32", H * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->mlp_sconv, 0u);
	if ( is_loop )
	{
		const uint64_t dn_b = (uint64_t)INK2_GATE_RANK * 2u * H * b2, up_b = H * (uint64_t)INK2_GATE_RANK * b2;
		CudaStageTensorsAdd(t, "ctrl.q.down", "bf16", dn_b, (const void **)&L->ctrl_q.down, 0u);
		CudaStageTensorsAdd(t, "ctrl.q.forget", "bf16", up_b, (const void **)&L->ctrl_q.forget, 0u);
		CudaStageTensorsAdd(t, "ctrl.q.gain", "bf16", up_b, (const void **)&L->ctrl_q.gain, 0u);
		CudaStageTensorsAdd(t, "ctrl.k.down", "bf16", dn_b, (const void **)&L->ctrl_k.down, 0u);
		CudaStageTensorsAdd(t, "ctrl.k.forget", "bf16", up_b, (const void **)&L->ctrl_k.forget, 0u);
		CudaStageTensorsAdd(t, "ctrl.k.gain", "bf16", up_b, (const void **)&L->ctrl_k.gain, 0u);
		CudaStageTensorsAdd(t, "ctrl.v.down", "bf16", dn_b, (const void **)&L->ctrl_v.down, 0u);
		CudaStageTensorsAdd(t, "ctrl.v.forget", "bf16", up_b, (const void **)&L->ctrl_v.forget, 0u);
		CudaStageTensorsAdd(t, "ctrl.v.gain", "bf16", up_b, (const void **)&L->ctrl_v.gain, 0u);
		CudaStageTensorsAdd(t, "ctrl.mlp.down", "bf16", dn_b, (const void **)&L->ctrl_mlp.down, 0u);
		CudaStageTensorsAdd(t, "ctrl.mlp.forget", "bf16", up_b, (const void **)&L->ctrl_mlp.forget, 0u);
		CudaStageTensorsAdd(t, "ctrl.mlp.gain", "bf16", up_b, (const void **)&L->ctrl_mlp.gain, 0u);
	}
	CudaStageTensorsAdd(t, "mlp.gate.weight", "bf16", (uint64_t)INK2_EXPERTS * H * b2, (const void **)&L->gate_weight, 0u);
	CudaStageTensorsAdd(t, "mlp.gate.bias", "f32", (uint64_t)INK2_EXPERTS * sizeof(float), (const void **)&L->gate_bias, 0u);
	L->is_mxfp8 = (s->mxfp8_layer_mask & (1u << index)) != 0u ? 1u : 0u;
	const uint64_t w13_b = L->is_mxfp8 != 0u ? (uint64_t)INK2_LOCAL_EXPERTS * INK2_INTER * H : (uint64_t)INK2_LOCAL_EXPERTS * INK2_INTER * (H / 2u);
	const uint64_t w13_sb = L->is_mxfp8 != 0u ? (uint64_t)INK2_LOCAL_EXPERTS * INK2_INTER * (H / 32u)
		: (uint64_t)INK2_LOCAL_EXPERTS * sizeof(float) + (uint64_t)INK2_LOCAL_EXPERTS * INK2_INTER * (H / 16u);
	const uint64_t w2_b = L->is_mxfp8 != 0u ? (uint64_t)INK2_LOCAL_EXPERTS * H * INK2_INTER : (uint64_t)INK2_LOCAL_EXPERTS * H * (INK2_INTER / 2u);
	const uint64_t w2_sb = L->is_mxfp8 != 0u ? (uint64_t)INK2_LOCAL_EXPERTS * H * (INK2_INTER / 32u)
		: (uint64_t)INK2_LOCAL_EXPERTS * sizeof(float) + (uint64_t)INK2_LOCAL_EXPERTS * H * (INK2_INTER / 16u);
	CudaStageTensorsAdd(t, "mlp.w1", "u8", w13_b, (const void **)&L->moe_w1, 0u);
	CudaStageTensorsAdd(t, "mlp.w1_scale", "u8", w13_sb, (const void **)&L->moe_w1_scale, 0u);
	CudaStageTensorsAdd(t, "mlp.w3", "u8", w13_b, (const void **)&L->moe_w3, 0u);
	CudaStageTensorsAdd(t, "mlp.w3_scale", "u8", w13_sb, (const void **)&L->moe_w3_scale, 0u);
	CudaStageTensorsAdd(t, "mlp.w2", "u8", w2_b, (const void **)&L->moe_w2, 0u);
	CudaStageTensorsAdd(t, "mlp.w2_scale", "u8", w2_sb, (const void **)&L->moe_w2_scale, 0u);
	return SPARK_STATUS_OK;
}

static inline uint32_t Ink2ReportFieldsFn(const void *model, CudaStageReportField *fields)
{ return CudaStageStandardReport(Ink2BaseC((const Inkling2State *)model), fields, INK2_INTER, 0u); }

static const CudaStageKvViewDesc kInk2Kv[] = {
	{ 0u, INK2_LOGICAL_LAYERS, 0u, INK2_PAGE_SLOTS, INK2_KV_PAGE_BYTES, INK2_KV_SLOT_BYTES, 0u, offsetof(Inkling2State, kv_views), 0 }
};

static const SparkGpuStageSpec kInk2Spec = {
	INK2_TAG, INK2_REPORT_TAG, 0, INK2_TP, INK2_HIDDEN, INK2_VOCAB, INK2_LAYERS, INK2_EPSILON, 256u, 0u, 1u, (uint32_t)sizeof(Inkling2State),
	SPARK_STATUS_UNSUPPORTED, kInk2Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kInk2Kv),
	Ink2Accepts, 0, Ink2ConfigFn, 0, Ink2PlanFn, Ink2HeadFn, Ink2GlobalTensorsFn, Ink2LayerTensorsFn, 0, 0, 0, 0, 0, Ink2RecurrentPartsFn,
	Ink2ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Ink2Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{ return SparkGpuStageOpen(&kInk2Spec, request, model, geometry); }
