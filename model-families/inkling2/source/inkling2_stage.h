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
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/route.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_inkling2_embedded.h"

#if !defined(INK2_TP) || !defined(INK2_HIDDEN) || !defined(INK2_LAYERS) || !defined(INK2_LOOP_START) || !defined(INK2_LOOP_END) || \
	!defined(INK2_LOOP_PASSES) || !defined(INK2_MAX_BLOCKS) || !defined(INK2_HEADS) || !defined(INK2_KV_HEADS) || \
	!defined(INK2_LOCAL_HEADS) || !defined(INK2_LOCAL_KV_HEADS) || !defined(INK2_HEAD_DIM) || !defined(INK2_EXPERTS) || \
	!defined(INK2_INTER) || !defined(INK2_PAGE_SLOTS) || !defined(INK2_QK_CLIP) || !defined(INK2_REL_CLIP) || \
	!defined(INK2_LOGN_FLOOR) || !defined(INK2_TAG) || !defined(INK2_NAME) || !defined(INK2_REPORT_TAG)
#error "INK2_* variant macros must be defined explicitly before including inkling2_stage.h"
#endif

#define INK2_LOOP_LAYERS (INK2_LOOP_END - INK2_LOOP_START)
#define INK2_LOGICAL_LAYERS (INK2_LAYERS + (INK2_LOOP_PASSES - 1u) * INK2_LOOP_LAYERS)
#define INK2_VOCAB 201024u
#define INK2_PERIOD 6u
#define INK2_Q_WIDTH (INK2_LOCAL_HEADS * INK2_HEAD_DIM)
#define INK2_KV_WIDTH (INK2_LOCAL_KV_HEADS * INK2_HEAD_DIM)
#define INK2_D_REL 16u
#define INK2_R_WIDTH (INK2_LOCAL_HEADS * INK2_D_REL)
#define INK2_REL_EXTENT 1024u
#define INK2_SLIDING_WINDOW 1024u
#define INK2_SCONV_KERNEL 4u
#define INK2_SCONV_STATE (INK2_SCONV_KERNEL - 1u)
#define INK2_LOCAL_EXPERTS (INK2_EXPERTS / INK2_TP)
#define INK2_TOP_K 8u
#define INK2_GATE_RANK 64u
#define INK2_VERIFY_ROWS 256u
#define INK2_KV_SLOT_BYTES (INK2_LOCAL_KV_HEADS * INK2_HEAD_DIM * 2u * 2u)
#define INK2_KV_PAGE_BYTES (INK2_KV_SLOT_BYTES * INK2_PAGE_SLOTS)
#define INK2_EPSILON 1.0e-6f
#define INK2_LOG_ALPHA 0.1f
#define INK2_ROUTE_SCALE 8.0f
#define INK2_GATE_CAP 4.0f
#define INK2_UP_CAP 25.0f
#define INK2_LOGIT_SOFTCAP 30.0f

static inline bool Ink2IsFull(uint32_t layer) { return (layer % INK2_PERIOD) == 5u; }

typedef struct Inkling2CtrlWeights { const uint16_t *down, *forget, *gain; } Inkling2CtrlWeights;

typedef struct Inkling2Layer
{
	const float *attn_query, *mlp_query, *attn_norm, *q_input_norm, *k_input_norm, *v_input_norm, *mlp_norm;
	const uint16_t *q_proj, *k_proj, *v_proj, *r_proj, *gate_attn, *sink_proj, *o_proj;
	const float *q_clip_scale, *rel_clip_scale, *rel_proj_t, *k_sconv, *v_sconv, *attn_sconv, *mlp_sconv;
	const uint16_t *k_sconv_proj, *v_sconv_proj, *gate_weight;
	Inkling2CtrlWeights ctrl_q, ctrl_k, ctrl_v, ctrl_mlp;
	const float *gate_bias;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	uint32_t is_mxfp8;
} Inkling2Layer;

typedef struct Inkling2State
{
	CudaStagePackState pack_state;
	uint64_t mxfp8_layer_mask;
	uint32_t expert_first;
	const float *embed_norm, *head_norm, *output_query, *loop_msg_queries;
	Inkling2Layer layers[INK2_LAYERS];
	LmKvShardView kv_views[INK2_LOGICAL_LAYERS];
	float *conv_k, *conv_v, *conv_attn, *conv_mlp;
	uint16_t *replay_k, *replay_v, *replay_attn, *replay_mlp;
	float *block_states, *prev_block_state, *prev_hidden, *pre_loop_hidden;
	float *hidden_f32, *residual_f32, *attn_res_out, *msg_out, *gated_f32;
	uint16_t *gate_cat_bf16, *gate_low_bf16, *gate_fg_bf16, *gate_mg_bf16;
	uint16_t *q_in_bf16, *k_in_bf16, *v_in_bf16, *q_bf16, *k_raw_bf16, *k_bf16, *v_raw_bf16, *v_bf16;
	uint16_t *dyn_w_bf16, *rel_bf16, *sink_bf16, *gate_attn_bf16, *attn_out_bf16, *proj_bf16, *sconv_out_bf16;
	uint16_t *router_logits_bf16, *moe_inter_bf16, *moe_packed_out;
	uint32_t *route_idx, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	float *route_wt, *attn_split_buf;
	uint16_t *tap_slab;
	uint64_t tap_stride;
	int16_t tap_output[INK2_LOGICAL_LAYERS + 1u];
} Inkling2State;

typedef struct Inkling2Frame { const SparkStageRunnerStep *step; uint32_t n_blocks, pre_loop_blocks; } Inkling2Frame;
typedef struct Ink2PrefillRuns { uint32_t row0[64], count[64]; } Ink2PrefillRuns;

static inline const CudaStageState *Ink2BaseC(const Inkling2State *s) { return &s->pack_state.base; }

static inline void Ink2RecordRun(void *ctx, uint32_t run_index, uint32_t seq_id, uint32_t row0, uint32_t count, uint32_t old_ctx)
{
	(void)seq_id; (void)old_ctx;
	Ink2PrefillRuns *runs = (Ink2PrefillRuns *)ctx;
	runs->row0[run_index] = row0; runs->count[run_index] = count;
}

static inline SparkStatus Ink2Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t odd = (N & 1u) != 0u ? 1u : 0u;
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, odd == 0u && rows > 8u, odd, step->multiprocessors, stream) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Ink2SaveReplay(uint16_t *dst, const uint16_t *src, uint32_t cache_l, uint32_t rows, uint32_t width, SparkGpuStream stream)
{
	if ( SparkGpuMemcpyAsync(dst + (uint64_t)cache_l * INK2_VERIFY_ROWS * width, src, (size_t)rows * width * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunMsgGate(Inkling2State *s, const Inkling2CtrlWeights *ctrl, const float *h_in, const float *msg_in,
	float *out_f32, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	const uint64_t cnt64 = (uint64_t)rows * INK2_HIDDEN;
	if ( cnt64 > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t cnt = (uint32_t)cnt64;
	SparkStatus st;
	if ( Inkling2Skl2_ink2_msg_gate_prep_f32(rows, 1u, 1u, 0u, 1u, stream, h_in, msg_in, s->gate_cat_bf16, rows, INK2_HIDDEN, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2Linear(ctrl->down, s->gate_cat_bf16, s->gate_low_bf16, rows, INK2_HIDDEN * 2u, INK2_GATE_RANK, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2Linear(ctrl->forget, s->gate_low_bf16, s->gate_fg_bf16, rows, INK2_GATE_RANK, INK2_HIDDEN, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2Linear(ctrl->gain, s->gate_low_bf16, s->gate_mg_bf16, rows, INK2_GATE_RANK, INK2_HIDDEN, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Inkling2Skl2_ink2_msg_gate_mix_f32(((cnt >> 2u) + 255u) / 256u, 1u, 1u, 0u, 1u, stream, h_in, msg_in, s->gate_fg_bf16, s->gate_mg_bf16, out_f32, cnt) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunSconv(const uint16_t *x_bf16, const float *weight_f32, const uint16_t *dyn_w_bf16, float *conv_state,
	uint16_t *out_bf16, uint32_t width, uint32_t kv_heads, uint32_t head_dim, float inv_scale, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t gx = (width + 255u) / 256u;
	SparkGpuError err;
	if ( step->tree != 0u )
		err = dyn_w_bf16 != 0
			? Inkling2Skl2_ink2_sconv_dynamic_tree(gx, 1u, 1u, 0u, 1u, stream, x_bf16, weight_f32, dyn_w_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, step->parent_rows, out_bf16, width, kv_heads, head_dim, inv_scale)
			: Inkling2Skl2_ink2_sconv_static_tree(gx, 1u, 1u, 0u, 1u, stream, x_bf16, weight_f32, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, step->parent_rows, out_bf16, width, inv_scale);
	else if ( step->rows > 32u * step->sequences )
	{
		err = dyn_w_bf16 != 0
			? Inkling2Skl2_ink2_sconv_dynamic_par(gx, (step->rows + 31u) / 32u, step->sequences, 0u, 1u, stream, x_bf16, weight_f32, dyn_w_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, out_bf16, width, kv_heads, head_dim, inv_scale)
			: Inkling2Skl2_ink2_sconv_static_par(gx, (step->rows + 31u) / 32u, step->sequences, 0u, 1u, stream, x_bf16, weight_f32, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, out_bf16, width, inv_scale);
		if ( err == SPARK_GPU_SUCCESS && step->commit != 0u )
			err = Inkling2Skl2_ink2_sconv_save_state(gx, step->sequences, 1u, 0u, 1u, stream, x_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, width, step->commit);
	}
	else
		err = dyn_w_bf16 != 0
			? Inkling2Skl2_ink2_sconv_dynamic(gx, step->sequences, 1u, 0u, 1u, stream, x_bf16, weight_f32, dyn_w_bf16, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, (const void *)0, out_bf16, step->sequences, width, kv_heads, head_dim, step->commit, inv_scale)
			: Inkling2Skl2_ink2_sconv_static(gx, step->sequences, 1u, 0u, 1u, stream, x_bf16, weight_f32, conv_state, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, (const void *)0, out_bf16, step->sequences, width, step->commit, inv_scale);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunAttnSpan(Inkling2State *s, const Inkling2Layer *L, uint32_t cache_l, uint32_t row0, uint32_t count,
	uint32_t win, float qk_scale, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint16_t *q = s->q_bf16 + (uint64_t)row0 * INK2_Q_WIDTH, *rel = s->rel_bf16 + (uint64_t)row0 * INK2_R_WIDTH;
	const uint16_t *sink = s->sink_bf16 + (uint64_t)row0 * INK2_LOCAL_HEADS, *gate = s->gate_attn_bf16 + (uint64_t)row0 * INK2_Q_WIDTH;
	uint16_t *out = s->attn_out_bf16 + (uint64_t)row0 * INK2_Q_WIDTH;
	const uint32_t *seq = step->sequence_of_row + row0, *pos = step->positions + row0;
	if ( count <= 8u )
	{
		const SparkGpuError e1 = INK2_LOCAL_KV_HEADS == 1u
			? Inkling2Skl2_ink2_kv1_gqa_rel_sink_splitk(count, INK2_LOCAL_KV_HEADS, 32u, 0u, 1u, stream, &s->kv_views[cache_l], q, rel, L->rel_proj_t, seq, step->context_length, pos, s->attn_split_buf, count, win, INK2_REL_EXTENT, qk_scale)
			: Inkling2Skl2_ink2_gqa_rel_sink_splitk(count, INK2_LOCAL_KV_HEADS, 32u, 0u, 1u, stream, &s->kv_views[cache_l], q, rel, L->rel_proj_t, seq, step->context_length, pos, s->attn_split_buf, count, win, INK2_REL_EXTENT, qk_scale);
		const SparkGpuError e2 = e1 != SPARK_GPU_SUCCESS ? e1 : (INK2_LOCAL_KV_HEADS == 1u
			? Inkling2Skl2_ink2_kv1_gqa_rel_sink_reduce(count, INK2_LOCAL_HEADS, 1u, 0u, 1u, stream, s->attn_split_buf, sink, gate, out, count)
			: Inkling2Skl2_ink2_gqa_rel_sink_reduce(count, INK2_LOCAL_HEADS, 1u, 0u, 1u, stream, s->attn_split_buf, sink, gate, out, count));
		if ( e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const SparkGpuError fa = INK2_LOCAL_KV_HEADS == 1u
		? Inkling2Skl2_ink2_kv1_fa_prefill_tc(INK2_LOCAL_HEADS, (count + 63u) / 64u, 1u, 0u, 1u, stream, &s->kv_views[cache_l], q, rel, L->rel_proj_t, sink, gate, seq, step->context_length, pos, out, count, win, INK2_REL_EXTENT, qk_scale)
		: Inkling2Skl2_ink2_fa_prefill_tc(INK2_LOCAL_HEADS, (count + 63u) / 64u, 1u, 0u, 1u, stream, &s->kv_views[cache_l], q, rel, L->rel_proj_t, sink, gate, seq, step->context_length, pos, out, count, win, INK2_REL_EXTENT, qk_scale);
	if ( fa != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError Ink2LaunchMoeMma(uint32_t is_mxfp8, uint32_t is_w1w3, uint32_t rows, uint32_t gx, SparkGpuStream stream,
	const void *w1, const void *w1s, const void *w3, const void *w3s, const void *act, const void *out,
	const void *gro, const void *rst, uint32_t experts, uint32_t k, uint32_t n, float gcap, float ucap)
{
	switch ( (is_mxfp8 != 0u ? 6u : 0u) + (is_w1w3 != 0u ? 0u : 3u) + (rows >= 512u ? 2u : (rows >= 128u ? 1u : 0u)) )
	{
	case 0u: return Inkling2Skl2_ink2_moe_nvfp4_mma_w1w3_m16(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 1u: return Inkling2Skl2_ink2_moe_nvfp4_mma_w1w3_m32(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 2u: return Inkling2Skl2_ink2_moe_nvfp4_mma_w1w3_m64(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 3u: return Inkling2Skl2_ink2_moe_nvfp4_mma_w2_m16(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 4u: return Inkling2Skl2_ink2_moe_nvfp4_mma_w2_m32(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 5u: return Inkling2Skl2_ink2_moe_nvfp4_mma_w2_m64(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 6u: return Inkling2Skl2_ink2_moe_mxfp8_mma_w1w3_m16(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 7u: return Inkling2Skl2_ink2_moe_mxfp8_mma_w1w3_m32(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 8u: return Inkling2Skl2_ink2_moe_mxfp8_mma_w1w3_m64(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 9u: return Inkling2Skl2_ink2_moe_mxfp8_mma_w2_m16(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	case 10u: return Inkling2Skl2_ink2_moe_mxfp8_mma_w2_m32(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	default: return Inkling2Skl2_ink2_moe_mxfp8_mma_w2_m64(gx, 1u, 1u, 0u, 1u, stream, w1, w1s, w3, w3s, act, out, gro, rst, experts, k, n, gcap, ucap);
	}
}

static inline SparkStatus Ink2RunKvBranch(Inkling2State *s, const uint16_t *proj, const uint16_t *in_bf16, const uint16_t *sconv_proj,
	const float *sconv_w, uint16_t *raw_bf16, uint16_t *out_bf16, uint16_t *replay, float *conv_pool, uint32_t cache_l,
	bool is_full, uint32_t norm_mode, float inv_s5, float inv_s9, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	const uint64_t conv_kv_stride = (uint64_t)Ink2BaseC(s)->slots * INK2_KV_WIDTH * INK2_SCONV_STATE;
	SparkStatus st;
	if ( (st = Ink2Linear(proj, in_bf16, raw_bf16, rows, INK2_HIDDEN, INK2_KV_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( step->commit == 0u && (st = Ink2SaveReplay(replay, raw_bf16, cache_l, rows, INK2_KV_WIDTH, stream)) != SPARK_STATUS_OK ) return st;
	if ( is_full && (st = Ink2Linear(sconv_proj, in_bf16, s->dyn_w_bf16, rows, INK2_HIDDEN, INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2RunSconv(raw_bf16, sconv_w, is_full ? s->dyn_w_bf16 : (const uint16_t *)0, conv_pool + (uint64_t)cache_l * conv_kv_stride,
			out_bf16, INK2_KV_WIDTH, INK2_LOCAL_KV_HEADS, INK2_HEAD_DIM, is_full ? inv_s9 : inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Inkling2Skl2_ink2_qkvr_norm_bf16(rows, INK2_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, out_bf16, (const void *)0, step->positions, rows, INK2_LOCAL_KV_HEADS, INK2_HEAD_DIM,
			norm_mode, INK2_QK_CLIP, INK2_LOG_ALPHA, INK2_LOGN_FLOOR, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunLayer(Inkling2State *s, uint32_t l, uint32_t cache_l, bool has_msg, uint32_t *n_blocks,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Inkling2Layer *L = &s->layers[l];
	const uint32_t rows = step->rows, H = INK2_HIDDEN;
	const uint64_t row_floats = (uint64_t)rows * H;
	if ( row_floats > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t rf32 = (uint32_t)row_floats, vec_grid = (uint32_t)(((row_floats >> 2u) + 255u) / 256u);
	const bool is_full = Ink2IsFull(l), is_boundary = (l % INK2_PERIOD) == 0u;
	const float inv_sqrt_h = 1.0f / sqrtf((float)H), inv_s5 = 1.0f / sqrtf((float)(INK2_SCONV_KERNEL + 1u));
	const float inv_s9 = 1.0f / sqrtf((float)(2u * INK2_SCONV_KERNEL + 1u)), qk_scale = 1.0f / sqrtf((float)INK2_HEAD_DIM);
	const uint64_t conv_h_stride = (uint64_t)Ink2BaseC(s)->slots * H * INK2_SCONV_STATE;
	const float *res[3] = { s->hidden_f32, s->hidden_f32, s->hidden_f32 }, *msg_mlp = 0, *mlp_in_f32;
	const uint16_t *k_in = s->q_in_bf16, *v_in = s->q_in_bf16;
	SparkStatus st = SPARK_STATUS_OK;
	if ( l > 0u )
	{
		if ( Inkling2Skl2_ink2_attn_res_f32(rows, 1u, 1u, 0u, 1u, stream, s->block_states, s->hidden_f32, L->attn_query, s->attn_res_out, rows, rows, H, *n_blocks, is_full ? 3u : 1u, INK2_EPSILON, inv_sqrt_h) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		res[0] = s->attn_res_out;
		res[1] = is_full ? s->attn_res_out + row_floats : s->attn_res_out;
		res[2] = is_full ? s->attn_res_out + 2u * row_floats : s->attn_res_out;
	}
	if ( has_msg )
	{
		const Inkling2CtrlWeights *ctrls[3] = { &L->ctrl_q, &L->ctrl_k, &L->ctrl_v };
		const float *norms[3] = { is_full ? L->q_input_norm : L->attn_norm, is_full ? L->k_input_norm : L->attn_norm, is_full ? L->v_input_norm : L->attn_norm };
		uint16_t *outs[3] = { s->q_in_bf16, s->k_in_bf16, s->v_in_bf16 };
		if ( Inkling2Skl2_ink2_attn_res_f32(rows, 1u, 1u, 0u, 1u, stream, s->prev_block_state, s->prev_hidden, s->loop_msg_queries + (uint64_t)(l - INK2_LOOP_START) * 4u * H, s->msg_out, rows, rows, H, 1u, 4u, INK2_EPSILON, inv_sqrt_h) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		msg_mlp = s->msg_out + 3u * row_floats;
		for ( uint32_t i = 0u; i < 3u; ++i )
		{
			if ( (st = Ink2RunMsgGate(s, ctrls[i], res[i], s->msg_out + (uint64_t)i * row_floats, s->gated_f32, step, stream)) != SPARK_STATUS_OK ) return st;
			if ( Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, s->gated_f32, norms[i], outs[i], rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		k_in = s->k_in_bf16; v_in = s->v_in_bf16;
	}
	else if ( is_full )
	{
		if ( Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, res[0], L->q_input_norm, s->q_in_bf16, rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS ||
			Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, res[1], L->k_input_norm, s->k_in_bf16, rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS ||
			Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, res[2], L->v_input_norm, s->v_in_bf16, rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		k_in = s->k_in_bf16; v_in = s->v_in_bf16;
	}
	else if ( Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, res[0], L->attn_norm, s->q_in_bf16, rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2Linear(L->q_proj, s->q_in_bf16, s->q_bf16, rows, H, INK2_Q_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Inkling2Skl2_ink2_qkvr_norm_bf16(rows, INK2_LOCAL_HEADS, 1u, 0u, 1u, stream, s->q_bf16, L->q_clip_scale, step->positions, rows, INK2_LOCAL_HEADS, INK2_HEAD_DIM, is_full ? 3u : 1u, INK2_QK_CLIP, INK2_LOG_ALPHA, INK2_LOGN_FLOOR, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2RunKvBranch(s, L->k_proj, k_in, L->k_sconv_proj, L->k_sconv, s->k_raw_bf16, s->k_bf16, s->replay_k, s->conv_k, cache_l, is_full, 0u, inv_s5, inv_s9, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2RunKvBranch(s, L->v_proj, v_in, L->v_sconv_proj, L->v_sconv, s->v_raw_bf16, s->v_bf16, s->replay_v, s->conv_v, cache_l, is_full, 4u, inv_s5, inv_s9, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Inkling2Skl2_ink2_kv_store_bf16(rows, 1u, 1u, 0u, 1u, stream, &s->kv_views[cache_l], s->k_bf16, s->v_bf16, step->sequence_of_row, step->tree != 0u ? step->slots : step->positions, rows, INK2_KV_WIDTH) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2Linear(L->r_proj, s->q_in_bf16, s->rel_bf16, rows, H, INK2_R_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Inkling2Skl2_ink2_qkvr_norm_bf16(rows, INK2_LOCAL_HEADS, 1u, 0u, 1u, stream, s->rel_bf16, L->rel_clip_scale, step->positions, rows, INK2_LOCAL_HEADS, INK2_D_REL, is_full ? 3u : 1u, INK2_REL_CLIP, INK2_LOG_ALPHA, INK2_LOGN_FLOOR, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2Linear(L->sink_proj, s->q_in_bf16, s->sink_bf16, rows, H, INK2_LOCAL_HEADS, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2Linear(L->gate_attn, s->q_in_bf16, s->gate_attn_bf16, rows, H, INK2_Q_WIDTH, step, stream)) != SPARK_STATUS_OK ) return st;
	const uint32_t win = is_full ? 0u : INK2_SLIDING_WINDOW;
	if ( step->tree != 0u )
	{
		const SparkGpuError te = INK2_LOCAL_KV_HEADS == 1u
			? Inkling2Skl2_ink2_kv1_gqa_rel_sink_tree(rows, INK2_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, &s->kv_views[cache_l], s->q_bf16, s->rel_bf16, L->rel_proj_t, s->sink_bf16, s->gate_attn_bf16, step->sequence_of_row, step->context_length, step->positions, step->fork_positions, step->slot_offsets, s->attn_out_bf16, rows, win, INK2_REL_EXTENT, qk_scale)
			: Inkling2Skl2_ink2_gqa_rel_sink_tree(rows, INK2_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, &s->kv_views[cache_l], s->q_bf16, s->rel_bf16, L->rel_proj_t, s->sink_bf16, s->gate_attn_bf16, step->sequence_of_row, step->context_length, step->positions, step->fork_positions, step->slot_offsets, s->attn_out_bf16, rows, win, INK2_REL_EXTENT, qk_scale);
		if ( te != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( rows <= 8u )
	{
		if ( (st = Ink2RunAttnSpan(s, L, cache_l, 0u, rows, win, qk_scale, step, stream)) != SPARK_STATUS_OK ) return st;
	}
	else
	{
		Ink2PrefillRuns runs;
		uint32_t run_count = 0u;
		if ( CudaStagePrefillWave(step) && CudaStageScanPrefillRunsC(step, 64u, &run_count, Ink2RecordRun, &runs) )
		{
			for ( uint32_t r = 0u; r < run_count; ++r )
				if ( (st = Ink2RunAttnSpan(s, L, cache_l, runs.row0[r], runs.count[r], win, qk_scale, step, stream)) != SPARK_STATUS_OK ) return st;
		}
		else
		{
			const SparkGpuError pe = INK2_LOCAL_KV_HEADS == 1u
				? Inkling2Skl2_ink2_kv1_gqa_rel_sink_prefill((rows + 3u) / 4u, INK2_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, &s->kv_views[cache_l], s->q_bf16, s->rel_bf16, L->rel_proj_t, s->sink_bf16, s->gate_attn_bf16, step->sequence_of_row, step->context_length, step->positions, s->attn_out_bf16, rows, win, INK2_REL_EXTENT, qk_scale)
				: Inkling2Skl2_ink2_gqa_rel_sink_prefill((rows + 3u) / 4u, INK2_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, &s->kv_views[cache_l], s->q_bf16, s->rel_bf16, L->rel_proj_t, s->sink_bf16, s->gate_attn_bf16, step->sequence_of_row, step->context_length, step->positions, s->attn_out_bf16, rows, win, INK2_REL_EXTENT, qk_scale);
			if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if ( (st = Ink2Linear(L->o_proj, s->attn_out_bf16, s->proj_bf16, rows, INK2_Q_WIDTH, H, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Ink2BaseC(s)->tp_degree > 1u && (st = CudaStageAllReduceSum(Ink2BaseC(s), stream, s->proj_bf16, rows)) != SPARK_STATUS_OK ) return st;
	if ( step->commit == 0u && (st = Ink2SaveReplay(s->replay_attn, s->proj_bf16, cache_l, rows, H, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2RunSconv(s->proj_bf16, L->attn_sconv, 0, s->conv_attn + (uint64_t)cache_l * conv_h_stride, s->sconv_out_bf16, H, 0u, 0u, inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( is_boundary )
	{
		if ( Inkling2Skl2_ink2_copy_f32(vec_grid, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->block_states + (uint64_t)(*n_blocks) * row_floats, rf32) != SPARK_GPU_SUCCESS ||
			Inkling2Skl2_ink2_bf16_to_f32(vec_grid, 1u, 1u, 0u, 1u, stream, s->sconv_out_bf16, s->residual_f32, rf32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(*n_blocks)++;
	}
	else if ( Inkling2Skl2_ink2_add_f32_bf16(vec_grid, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->sconv_out_bf16, s->residual_f32, rf32) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Inkling2Skl2_ink2_attn_res_f32(rows, 1u, 1u, 0u, 1u, stream, s->block_states, s->residual_f32, L->mlp_query, s->attn_res_out, rows, rows, H, *n_blocks, 1u, INK2_EPSILON, inv_sqrt_h) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	mlp_in_f32 = s->attn_res_out;
	if ( has_msg )
	{
		if ( (st = Ink2RunMsgGate(s, &L->ctrl_mlp, s->attn_res_out, msg_mlp, s->gated_f32, step, stream)) != SPARK_STATUS_OK ) return st;
		mlp_in_f32 = s->gated_f32;
	}
	if ( Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, mlp_in_f32, L->mlp_norm, s->q_in_bf16, rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (st = Ink2Linear(L->gate_weight, s->q_in_bf16, s->router_logits_bf16, rows, H, INK2_EXPERTS, step, stream)) != SPARK_STATUS_OK ) return st;
	{
		const SparkGpuError re = INK2_EXPERTS == 384u
			? Inkling2Skl2_ink2_moe_route_e384_ep_f32(rows, 1u, 1u, 0u, 1u, stream, s->router_logits_bf16, L->gate_bias, s->route_idx, s->route_wt, rows, INK2_EXPERTS, INK2_TOP_K, INK2_ROUTE_SCALE, s->expert_first, INK2_LOCAL_EXPERTS)
			: Inkling2Skl2_ink2_moe_route_f32(rows, 1u, 1u, 0u, 1u, stream, s->router_logits_bf16, L->gate_bias, s->route_idx, s->route_wt, rows, INK2_EXPERTS, INK2_TOP_K, INK2_ROUTE_SCALE);
		if ( re != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( rows <= 4u )
	{
		const SparkGpuError e1 = L->is_mxfp8 != 0u
			? Inkling2Skl2_ink2_moe_mxfp8_w1w3(rows * INK2_TOP_K, (INK2_INTER + 31u) / 32u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale, s->q_in_bf16, s->route_idx, s->moe_inter_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K, H, INK2_INTER, INK2_GATE_CAP, INK2_UP_CAP)
			: Inkling2Skl2_ink2_moe_nvfp4_w1w3(rows * INK2_TOP_K, (INK2_INTER + 31u) / 32u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale, s->q_in_bf16, s->route_idx, s->moe_inter_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K, H, INK2_INTER, INK2_GATE_CAP, INK2_UP_CAP);
		const SparkGpuError e2 = e1 != SPARK_GPU_SUCCESS ? e1 : (L->is_mxfp8 != 0u
			? Inkling2Skl2_ink2_moe_mxfp8_w2_acc(rows, (H + 15u) / 16u, 1u, 0u, 1u, stream, L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx, s->route_wt, s->proj_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K, H, INK2_INTER)
			: Inkling2Skl2_ink2_moe_nvfp4_w2_acc(rows, (H + 15u) / 16u, 1u, 0u, 1u, stream, L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx, s->route_wt, s->proj_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K, H, INK2_INTER));
		if ( e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmRouteBuildC(INK2_LOCAL_EXPERTS, s->route_idx, rows, rows * INK2_TOP_K, INK2_TOP_K, s->group_row_offset, s->route_packed_row, s->route_source_token, INK2_INTER, H, 64u, 128u, s->tile_prefix_up, s->tile_prefix_down, stream) != LM_LAUNCH_OK ||
		Ink2LaunchMoeMma(L->is_mxfp8, 1u, rows, INK2_LOCAL_EXPERTS * ((INK2_INTER + 63u) / 64u), stream, L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale, s->q_in_bf16, s->moe_inter_bf16, s->group_row_offset, s->route_source_token, INK2_LOCAL_EXPERTS, H, INK2_INTER, INK2_GATE_CAP, INK2_UP_CAP) != SPARK_GPU_SUCCESS ||
		Ink2LaunchMoeMma(L->is_mxfp8, 0u, rows, INK2_LOCAL_EXPERTS * ((H + 127u) / 128u), stream, L->moe_w2, L->moe_w2_scale, L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->moe_packed_out, s->group_row_offset, s->route_source_token, INK2_LOCAL_EXPERTS, INK2_INTER, H, 0.0f, 0.0f) != SPARK_GPU_SUCCESS ||
		LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row, s->route_idx, s->route_wt, (const uint16_t *)0, s->proj_bf16, rows, INK2_TOP_K, INK2_LOCAL_EXPERTS, H, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Ink2BaseC(s)->tp_degree > 1u && (st = CudaStageAllReduceSum(Ink2BaseC(s), stream, s->proj_bf16, rows)) != SPARK_STATUS_OK ) return st;
	if ( step->commit == 0u && (st = Ink2SaveReplay(s->replay_mlp, s->proj_bf16, cache_l, rows, H, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2RunSconv(s->proj_bf16, L->mlp_sconv, 0, s->conv_mlp + (uint64_t)cache_l * conv_h_stride, s->sconv_out_bf16, H, 0u, 0u, inv_s5, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( Inkling2Skl2_ink2_add_f32_bf16(vec_grid, 1u, 1u, 0u, 1u, stream, s->residual_f32, s->sconv_out_bf16, s->hidden_f32, rf32) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_raw, void *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Frame *f = (Inkling2Frame *)frame_raw;
	const CudaStageState *b = Ink2BaseC(s);
	SparkStatus st;
	if ( !s || !step || !f || step->rows == 0u || step->rows > b->max_rows || step->sequences == 0u || step->sequences > b->slots || b->kv_attached == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->commit == 0u && step->rows > INK2_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (st = CudaStageCheckTreeBeginC(step, false, 0)) != SPARK_STATUS_OK ) return st;
	if ( step->tree != 0u && !step->parent_rows ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	f->step = step; f->n_blocks = 0u; f->pre_loop_blocks = 0u;
	if ( Inkling2Skl2_ink2_rmsnorm_bf16_to_f32(step->rows, 1u, 1u, 0u, 1u, (SparkGpuStream)stream_ptr, step->hidden_bf16, s->embed_norm, s->hidden_f32, step->rows, INK2_HIDDEN, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MaybeTap(const Inkling2State *s, const SparkStageRunnerStep *step, uint32_t visit, const void *src, bool in_f32, SparkGpuStream stream)
{
	if ( s->tap_slab == 0 || visit > INK2_LOGICAL_LAYERS || s->tap_output[visit] < 0 ) return SPARK_STATUS_OK;
	uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[visit] * INK2_HIDDEN;
	const uint32_t gx = (INK2_HIDDEN + 255u) / 256u;
	const SparkGpuError err = in_f32
		? Inkling2Skl2_ink2_tap_f32_to_bf16(gx, step->rows, 1u, 0u, 1u, stream, src, dst, step->rows, INK2_HIDDEN, s->tap_stride)
		: Inkling2Skl2_ink2_tap_bf16(gx, step->rows, 1u, 0u, 1u, stream, src, dst, step->rows, INK2_HIDDEN, s->tap_stride);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Ink2TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Inkling2State *s = (Inkling2State *)model;
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(INK2_TAG, "logical layer outputs 0..47 are post-MLP hidden states and 48 is post-final-norm", plan, s->tap_output, INK2_LOGICAL_LAYERS + 1u, &s->tap_slab, &s->tap_stride, 0);
}

static inline SparkStatus Ink2StepLayer(void *model, void *frame_raw, uint32_t index, void *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Frame *f = (Inkling2Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const SparkStageRunnerStep *step = f->step;
#if INK2_LOOP_PASSES > 1u
	const uint32_t visit = index >= INK2_LOOP_END ? INK2_LOOP_END + (INK2_LOOP_PASSES - 1u) * INK2_LOOP_LAYERS + (index - INK2_LOOP_END) : index;
#else
	const uint32_t visit = index;
#endif
	SparkStatus st;
	if ( index >= INK2_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( INK2_LOOP_PASSES > 1u && index == INK2_LOOP_START )
	{
		const uint64_t row_floats = (uint64_t)step->rows * INK2_HIDDEN;
		if ( row_floats > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		const uint32_t rf32 = (uint32_t)row_floats, copy_grid = (uint32_t)(((row_floats >> 2u) + 255u) / 256u);
		f->pre_loop_blocks = f->n_blocks;
		if ( Inkling2Skl2_ink2_copy_f32(copy_grid, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->pre_loop_hidden, rf32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( (st = Ink2RunLayer(s, index, index, false, &f->n_blocks, step, stream)) != SPARK_STATUS_OK ) return st;
	if ( (st = Ink2MaybeTap(s, step, visit, s->hidden_f32, true, stream)) != SPARK_STATUS_OK ) return st;
#if INK2_LOOP_PASSES > 1u
	if ( index + 1u == INK2_LOOP_END )
	{
		const uint64_t row_floats = (uint64_t)step->rows * INK2_HIDDEN;
		if ( row_floats > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		const uint32_t rf32 = (uint32_t)row_floats, copy_grid = (uint32_t)(((row_floats >> 2u) + 255u) / 256u);
		for ( uint32_t pass = 1u; pass < INK2_LOOP_PASSES; ++pass )
		{
			const uint32_t cache_base = INK2_LAYERS + (pass - 1u) * INK2_LOOP_LAYERS;
			const uint32_t visit_base = INK2_LOOP_END + (pass - 1u) * INK2_LOOP_LAYERS;
			if ( Inkling2Skl2_ink2_copy_f32(copy_grid, 1u, 1u, 0u, 1u, stream, s->block_states + (uint64_t)(f->pre_loop_blocks + 1u) * row_floats, s->prev_block_state, rf32) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2_ink2_copy_f32(copy_grid, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->prev_hidden, rf32) != SPARK_GPU_SUCCESS ||
				Inkling2Skl2_ink2_copy_f32(copy_grid, 1u, 1u, 0u, 1u, stream, s->pre_loop_hidden, s->hidden_f32, rf32) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			f->n_blocks = f->pre_loop_blocks;
			for ( uint32_t l = INK2_LOOP_START; l < INK2_LOOP_END; ++l )
			{
				if ( (st = Ink2RunLayer(s, l, cache_base + (l - INK2_LOOP_START), true, &f->n_blocks, step, stream)) != SPARK_STATUS_OK ) return st;
				if ( (st = Ink2MaybeTap(s, step, visit_base + (l - INK2_LOOP_START), s->hidden_f32, true, stream)) != SPARK_STATUS_OK ) return st;
			}
		}
	}
#endif
	CudaStageLayerDone(Ink2BaseC(s), index);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2StepEnd(void *model, void *frame_raw, SparkStatus status, void *stream_ptr)
{
	if ( status != SPARK_STATUS_OK ) return status;
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Frame *f = (Inkling2Frame *)frame_raw;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = f->step->rows, H = INK2_HIDDEN;
	if ( Inkling2Skl2_ink2_attn_res_f32(rows, 1u, 1u, 0u, 1u, stream, s->block_states, s->hidden_f32, s->output_query, s->attn_res_out, rows, rows, H, f->n_blocks, 1u, INK2_EPSILON, 1.0f / sqrtf((float)H)) != SPARK_GPU_SUCCESS ||
		Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, s->attn_res_out, s->head_norm, f->step->hidden_bf16, rows, H, INK2_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = Ink2MaybeTap(s, f->step, INK2_LOGICAL_LAYERS, f->step->hidden_bf16, false, stream);
	return status == SPARK_STATUS_OK ? CudaStageLaunched() : status;
}

CUDA_STAGE_DEFINE_STEP(Ink2Step, Ink2StepBegin, Ink2StepLayer, Ink2StepEnd, Inkling2Frame, INK2_LAYERS)

static inline SparkStatus Ink2KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	const CudaStageState *b = Ink2BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	SparkStatus st = CudaStageKeepRowsCheck(b, step, kept);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( step->commit != 0u || step->rows > INK2_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t ckv = (uint64_t)b->slots * INK2_KV_WIDTH * INK2_SCONV_STATE, ch = (uint64_t)b->slots * INK2_HIDDEN * INK2_SCONV_STATE;
	const uint32_t gx_kv = (INK2_KV_WIDTH + 255u) / 256u, gx_h = (INK2_HIDDEN + 255u) / 256u;
	for ( uint32_t c = 0u; c < INK2_LOGICAL_LAYERS; ++c )
	{
		const uint32_t li = (INK2_LOOP_LAYERS > 0u && c >= INK2_LAYERS) ? (INK2_LOOP_START + ((c - INK2_LAYERS) % (INK2_LOOP_LAYERS > 0u ? INK2_LOOP_LAYERS : 1u))) : c;
		const Inkling2Layer *L = &s->layers[li];
		const uint64_t rk = (uint64_t)c * INK2_VERIFY_ROWS * INK2_KV_WIDTH, rh = (uint64_t)c * INK2_VERIFY_ROWS * INK2_HIDDEN;
		if ( Inkling2Skl2_ink2_sconv_static(gx_kv, step->sequences, 1u, 0u, 1u, stream, s->replay_k + rk, L->k_sconv, s->conv_k + (uint64_t)c * ckv, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, kept, s->k_bf16, step->sequences, INK2_KV_WIDTH, 1u, 1.0f) != SPARK_GPU_SUCCESS ||
			Inkling2Skl2_ink2_sconv_static(gx_kv, step->sequences, 1u, 0u, 1u, stream, s->replay_v + rk, L->v_sconv, s->conv_v + (uint64_t)c * ckv, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, kept, s->v_bf16, step->sequences, INK2_KV_WIDTH, 1u, 1.0f) != SPARK_GPU_SUCCESS ||
			Inkling2Skl2_ink2_sconv_static(gx_h, step->sequences, 1u, 0u, 1u, stream, s->replay_attn + rh, L->attn_sconv, s->conv_attn + (uint64_t)c * ch, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, kept, s->sconv_out_bf16, step->sequences, INK2_HIDDEN, 1u, 1.0f) != SPARK_GPU_SUCCESS ||
			Inkling2Skl2_ink2_sconv_static(gx_h, step->sequences, 1u, 0u, 1u, stream, s->replay_mlp + rh, L->mlp_sconv, s->conv_mlp + (uint64_t)c * ch, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, kept, s->sconv_out_bf16, step->sequences, INK2_HIDDEN, 1u, 1.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->tree != 0u )
		return CudaStageKeepMoveViewsC(INK2_PAGE_SLOTS, INK2_KV_PAGE_BYTES, INK2_KV_SLOT_BYTES, b, s->kv_views, INK2_LOGICAL_LAYERS, 2u * INK2_KV_WIDTH, INK2_VERIFY_ROWS, step, kept, stream, false);
	return CudaStageLaunched();
}

static inline uint32_t Ink2Accepts(const SparkStageRunnerConfiguration *cfg) { return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u; }

static inline SparkStatus Ink2ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Inkling2State *s = (Inkling2State *)model;
	const uint32_t exp_first = cfg->tp_rank * INK2_LOCAL_EXPERTS;
	uint32_t mx_lo = 0u, mx_hi = 0u;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", INK2_HIDDEN }, { "layers", INK2_LAYERS },
		{ "vocab", INK2_VOCAB }, { "experts", INK2_EXPERTS }, { "top_k", INK2_TOP_K }, { "intermediate", INK2_INTER },
		{ "loop_start", INK2_LOOP_START }, { "loop_end", INK2_LOOP_END }, { "loop_passes", INK2_LOOP_PASSES }
	};
	SparkStatus st = CUDA_STAGE_PACK_EXPECT(INK2_TAG, &s->pack_state.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( INK2_TP > 1u )
	{
		const CudaStagePackCheck tp_checks[] = {
			{ "heads", INK2_HEADS }, { "kv_heads", INK2_KV_HEADS }, { "local_heads", INK2_LOCAL_HEADS },
			{ "local_kv_heads", INK2_LOCAL_KV_HEADS }, { "local_experts", INK2_LOCAL_EXPERTS }, { "expert_first", exp_first }
		};
		if ( (st = CUDA_STAGE_PACK_EXPECT(INK2_TAG, &s->pack_state.pack, tp_checks)) != SPARK_STATUS_OK ) return st;
	}
	s->expert_first = exp_first;
	(void)SparkNamedPackConfigU32(&s->pack_state.pack, "mxfp8_layer_mask", &mx_lo);
	(void)SparkNamedPackConfigU32(&s->pack_state.pack, "mxfp8_layer_mask_hi", &mx_hi);
	s->mxfp8_layer_mask = (uint64_t)mx_lo | ((uint64_t)mx_hi << 32u);
	for ( uint32_t i = 0u; i <= INK2_LOGICAL_LAYERS; ++i ) s->tap_output[i] = -1;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2HeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	Inkling2State *s = (Inkling2State *)model;
	geometry->tree_verify = 1u; geometry->head_prenormed = 1u; geometry->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	geometry->logit_softcap = INK2_LOGIT_SOFTCAP; geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(INK2_TAG, &s->pack_state.pack, INK2_TP, INK2_VOCAB, INK2_HIDDEN, geometry, false, false, true);
}

static inline uint32_t Ink2RecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const Inkling2State *s = (const Inkling2State *)model;
	const uint64_t kv_w = (uint64_t)INK2_KV_WIDTH * INK2_SCONV_STATE * sizeof(float), h_w = (uint64_t)INK2_HIDDEN * INK2_SCONV_STATE * sizeof(float);
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->conv_k, kv_w, INK2_LOGICAL_LAYERS };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->conv_v, kv_w, INK2_LOGICAL_LAYERS };
	parts[2] = (CudaStageRecurrent){ (uint8_t *)s->conv_attn, h_w, INK2_LOGICAL_LAYERS };
	parts[3] = (CudaStageRecurrent){ (uint8_t *)s->conv_mlp, h_w, INK2_LOGICAL_LAYERS };
	return 4u;
}

static inline uint64_t Ink2PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Inkling2State *s = (Inkling2State *)model;
	const uint64_t rows = Ink2BaseC(s)->max_rows, slots = Ink2BaseC(s)->slots, H = INK2_HIDDEN, b2 = sizeof(uint16_t);
	const uint64_t rf = rows * H * sizeof(float), rb = rows * H * b2, lrf = INK2_LOOP_PASSES > 1u ? rf : 0u, lrb = INK2_LOOP_PASSES > 1u ? rb : 0u;
	const uint64_t ckv = (uint64_t)INK2_LOGICAL_LAYERS * slots * INK2_KV_WIDTH * INK2_SCONV_STATE * sizeof(float);
	const uint64_t ch = (uint64_t)INK2_LOGICAL_LAYERS * slots * H * INK2_SCONV_STATE * sizeof(float);
	const uint64_t rkv = lane == 0u ? (uint64_t)INK2_LOGICAL_LAYERS * INK2_VERIFY_ROWS * INK2_KV_WIDTH * b2 : 0u;
	const uint64_t rh = lane == 0u ? (uint64_t)INK2_LOGICAL_LAYERS * INK2_VERIFY_ROWS * H * b2 : 0u;
	const uint64_t e1 = (INK2_LOCAL_EXPERTS + 1u) * sizeof(uint32_t), rtk = rows * INK2_TOP_K;
	const CudaStageSlice plan[] = {
		{ (void **)&s->conv_k, lane == 0u ? ckv : 0u }, { (void **)&s->conv_v, lane == 0u ? ckv : 0u },
		{ (void **)&s->conv_attn, lane == 0u ? ch : 0u }, { (void **)&s->conv_mlp, lane == 0u ? ch : 0u },
		{ (void **)&s->replay_k, rkv }, { (void **)&s->replay_v, rkv }, { (void **)&s->replay_attn, rh }, { (void **)&s->replay_mlp, rh },
		{ (void **)&s->block_states, INK2_MAX_BLOCKS * rf }, { (void **)&s->prev_block_state, lrf }, { (void **)&s->prev_hidden, lrf },
		{ (void **)&s->pre_loop_hidden, lrf }, { (void **)&s->hidden_f32, rf }, { (void **)&s->residual_f32, rf },
		{ (void **)&s->attn_res_out, 3u * rf }, { (void **)&s->msg_out, 4u * lrf }, { (void **)&s->gated_f32, lrf },
		{ (void **)&s->gate_cat_bf16, 2u * lrb }, { (void **)&s->gate_low_bf16, INK2_LOOP_PASSES > 1u ? rows * INK2_GATE_RANK * b2 : 0u },
		{ (void **)&s->gate_fg_bf16, lrb }, { (void **)&s->gate_mg_bf16, lrb },
		{ (void **)&s->q_in_bf16, rb }, { (void **)&s->k_in_bf16, rb }, { (void **)&s->v_in_bf16, rb },
		{ (void **)&s->q_bf16, rows * INK2_Q_WIDTH * b2 }, { (void **)&s->k_raw_bf16, rows * INK2_KV_WIDTH * b2 },
		{ (void **)&s->k_bf16, rows * INK2_KV_WIDTH * b2 }, { (void **)&s->v_raw_bf16, rows * INK2_KV_WIDTH * b2 },
		{ (void **)&s->v_bf16, rows * INK2_KV_WIDTH * b2 }, { (void **)&s->dyn_w_bf16, rows * INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL * b2 },
		{ (void **)&s->rel_bf16, rows * INK2_R_WIDTH * b2 }, { (void **)&s->sink_bf16, rows * INK2_LOCAL_HEADS * b2 },
		{ (void **)&s->gate_attn_bf16, rows * INK2_Q_WIDTH * b2 }, { (void **)&s->attn_out_bf16, rows * INK2_Q_WIDTH * b2 },
		{ (void **)&s->proj_bf16, rb }, { (void **)&s->sconv_out_bf16, rb }, { (void **)&s->router_logits_bf16, rows * INK2_EXPERTS * b2 },
		{ (void **)&s->route_idx, rtk * sizeof(uint32_t) }, { (void **)&s->route_wt, rtk * sizeof(float) },
		{ (void **)&s->moe_inter_bf16, rtk * INK2_INTER * b2 }, { (void **)&s->moe_packed_out, rtk * H * b2 },
		{ (void **)&s->group_row_offset, e1 }, { (void **)&s->route_packed_row, rtk * sizeof(uint32_t) },
		{ (void **)&s->route_source_token, rtk * sizeof(uint32_t) }, { (void **)&s->tile_prefix_up, e1 },
		{ (void **)&s->tile_prefix_down, e1 }, { (void **)&s->attn_split_buf, 8u * INK2_LOCAL_HEADS * 32u * 130u * sizeof(float) }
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
	if ( INK2_LOOP_LAYERS > 0u )
		CudaStageTensorsAdd(t, "loop.message_queries", "f32", (uint64_t)INK2_LOOP_LAYERS * 4u * hb, (const void **)&s->loop_msg_queries, 0u);
	return SPARK_STATUS_OK;
}

static inline void Ink2AddCtrl(CudaStageTensors *t, const char *p, Inkling2CtrlWeights *c, uint64_t dn_b, uint64_t up_b)
{
	CudaStageTensorsAddScaled(t, p, ".down", "bf16", dn_b, (const void **)&c->down, 0u);
	CudaStageTensorsAddScaled(t, p, ".forget", "bf16", up_b, (const void **)&c->forget, 0u);
	CudaStageTensorsAddScaled(t, p, ".gain", "bf16", up_b, (const void **)&c->gain, 0u);
}

static inline SparkStatus Ink2LayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Layer *L = &s->layers[index];
	const bool is_full = Ink2IsFull(index);
#if INK2_LOOP_LAYERS > 0u
	const bool is_loop = index >= INK2_LOOP_START && index < INK2_LOOP_END;
#else
	const bool is_loop = false;
#endif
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
	CudaStageTensorsAdd(t, "attn.sink_proj", "bf16", (uint64_t)INK2_LOCAL_HEADS * H * b2, (const void **)&L->sink_proj, 0u);
	CudaStageTensorsAdd(t, "attn.o_proj", "bf16", H * (uint64_t)INK2_Q_WIDTH * b2, (const void **)&L->o_proj, 0u);
	CudaStageTensorsAdd(t, "attn.q_clip_scale", "f32", (uint64_t)INK2_Q_WIDTH * sizeof(float), (const void **)&L->q_clip_scale, 0u);
	CudaStageTensorsAdd(t, "attn.rel_clip_scale", "f32", (uint64_t)INK2_R_WIDTH * sizeof(float), (const void **)&L->rel_clip_scale, 0u);
	CudaStageTensorsAdd(t, "attn.rel_proj_t", "f32", (uint64_t)INK2_REL_EXTENT * INK2_D_REL * sizeof(float), (const void **)&L->rel_proj_t, 0u);
	CudaStageTensorsAdd(t, is_full ? "attn.k_sconv_static" : "attn.k_sconv", "f32", (uint64_t)INK2_KV_WIDTH * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->k_sconv, 0u);
	CudaStageTensorsAdd(t, is_full ? "attn.v_sconv_static" : "attn.v_sconv", "f32", (uint64_t)INK2_KV_WIDTH * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->v_sconv, 0u);
	if ( is_full )
	{
		CudaStageTensorsAdd(t, "attn.k_sconv_proj", "bf16", (uint64_t)INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL * H * b2, (const void **)&L->k_sconv_proj, 0u);
		CudaStageTensorsAdd(t, "attn.v_sconv_proj", "bf16", (uint64_t)INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL * H * b2, (const void **)&L->v_sconv_proj, 0u);
	}
	CudaStageTensorsAdd(t, "attn_sconv", "f32", H * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->attn_sconv, 0u);
	CudaStageTensorsAdd(t, "mlp_sconv", "f32", H * INK2_SCONV_KERNEL * sizeof(float), (const void **)&L->mlp_sconv, 0u);
	if ( is_loop )
	{
		const uint64_t dn_b = (uint64_t)INK2_GATE_RANK * 2u * H * b2, up_b = H * (uint64_t)INK2_GATE_RANK * b2;
		Ink2AddCtrl(t, "ctrl.q", &L->ctrl_q, dn_b, up_b); Ink2AddCtrl(t, "ctrl.k", &L->ctrl_k, dn_b, up_b);
		Ink2AddCtrl(t, "ctrl.v", &L->ctrl_v, dn_b, up_b); Ink2AddCtrl(t, "ctrl.mlp", &L->ctrl_mlp, dn_b, up_b);
	}
	CudaStageTensorsAdd(t, "mlp.gate.weight", "bf16", (uint64_t)INK2_EXPERTS * H * b2, (const void **)&L->gate_weight, 0u);
	CudaStageTensorsAdd(t, "mlp.gate.bias", "f32", (uint64_t)INK2_EXPERTS * sizeof(float), (const void **)&L->gate_bias, 0u);
	L->is_mxfp8 = ((s->mxfp8_layer_mask >> index) & 1ull) != 0ull ? 1u : 0u;
	const uint64_t w13_b = (uint64_t)INK2_LOCAL_EXPERTS * INK2_INTER * (L->is_mxfp8 != 0u ? H : H / 2u);
	const uint64_t w13_sb = L->is_mxfp8 != 0u ? (uint64_t)INK2_LOCAL_EXPERTS * INK2_INTER * (H / 32u) : (uint64_t)INK2_LOCAL_EXPERTS * (sizeof(float) + (uint64_t)INK2_INTER * (H / 16u));
	const uint64_t w2_b = (uint64_t)INK2_LOCAL_EXPERTS * H * (L->is_mxfp8 != 0u ? INK2_INTER : INK2_INTER / 2u);
	const uint64_t w2_sb = L->is_mxfp8 != 0u ? (uint64_t)INK2_LOCAL_EXPERTS * H * (INK2_INTER / 32u) : (uint64_t)INK2_LOCAL_EXPERTS * (sizeof(float) + H * (INK2_INTER / 16u));
	CudaStageTensorsAdd(t, "mlp.w1", "u8", w13_b, (const void **)&L->moe_w1, 0u); CudaStageTensorsAdd(t, "mlp.w1_scale", "u8", w13_sb, (const void **)&L->moe_w1_scale, 0u);
	CudaStageTensorsAdd(t, "mlp.w3", "u8", w13_b, (const void **)&L->moe_w3, 0u); CudaStageTensorsAdd(t, "mlp.w3_scale", "u8", w13_sb, (const void **)&L->moe_w3_scale, 0u);
	CudaStageTensorsAdd(t, "mlp.w2", "u8", w2_b, (const void **)&L->moe_w2, 0u); CudaStageTensorsAdd(t, "mlp.w2_scale", "u8", w2_sb, (const void **)&L->moe_w2_scale, 0u);
	return SPARK_STATUS_OK;
}

static inline uint32_t Ink2ReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const Inkling2State *s = (const Inkling2State *)model;
	return CudaStageStandardReport(Ink2BaseC(s), fields, INK2_INTER, s->expert_first);
}

static const CudaStageKvViewDesc kInk2Kv[] = {
	{ 0u, INK2_LOGICAL_LAYERS, 0u, INK2_PAGE_SLOTS, INK2_KV_PAGE_BYTES, INK2_KV_SLOT_BYTES, 0u, offsetof(Inkling2State, kv_views), 0 }
};

static const SparkGpuStageSpec kInk2Spec = {
	INK2_TAG, INK2_REPORT_TAG, 0, INK2_TP, INK2_HIDDEN, INK2_VOCAB, INK2_LAYERS, INK2_EPSILON, SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(Inkling2State),
	SPARK_STATUS_UNSUPPORTED, kInk2Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kInk2Kv),
	Ink2Accepts, 0, Ink2ConfigFn, 0, Ink2PlanFn, Ink2HeadFn, Ink2GlobalTensorsFn, Ink2LayerTensorsFn, 0, 0, 0, 0, 0, Ink2RecurrentPartsFn,
	Ink2ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Ink2Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{ return SparkGpuStageOpen(&kInk2Spec, request, model, geometry); }
