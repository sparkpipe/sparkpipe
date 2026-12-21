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
#include "sparkpipe/spark_gigachat4_model.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_gigachat4_embedded.h"

#define GC4_TP 16u
#define GC4_VOCAB SPARK_GIGACHAT4_MODEL_VOCAB
#define GC4_Q_LORA SPARK_GIGACHAT4_MODEL_Q_LORA
#define GC4_KV_LORA SPARK_GIGACHAT4_MODEL_KV_LORA
#define GC4_QK_NOPE SPARK_GIGACHAT4_MODEL_QK_NOPE
#define GC4_QK_ROPE SPARK_GIGACHAT4_MODEL_QK_ROPE
#define GC4_QK_DIM SPARK_GIGACHAT4_MODEL_QK_DIM
#define GC4_V_DIM SPARK_GIGACHAT4_MODEL_V_DIM
#define GC4_SLOT SPARK_GIGACHAT4_MODEL_SLOT
#define GC4_IDX_HEADS SPARK_GIGACHAT4_MODEL_INDEX_HEADS
#define GC4_IDX_DIM SPARK_GIGACHAT4_MODEL_INDEX_DIM
#define GC4_IDX_WIDTH SPARK_GIGACHAT4_MODEL_INDEX_WIDTH
#define GC4_IDX_TOPK SPARK_GIGACHAT4_MODEL_INDEX_TOPK
#define GC4_GDN_K_DIM SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM
#define GC4_GDN_V_DIM SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM
#define GC4_GDN_CONV SPARK_GIGACHAT4_MODEL_GDN_CONV
#define GC4_NORM_RANK SPARK_GIGACHAT4_MODEL_NORM_RANK
#define GC4_TOP_K SPARK_GIGACHAT4_MODEL_TOP_K
#define GC4_PAGE_SLOTS SPARK_GIGACHAT4_MODEL_PAGE_SLOTS
#define GC4_KV_SLOT_BYTES SPARK_GIGACHAT4_MODEL_KV_SLOT_BYTES
#define GC4_KV_PAGE_BYTES (GC4_KV_SLOT_BYTES * GC4_PAGE_SLOTS)
#define GC4_IDX_SLOT_BYTES SPARK_GIGACHAT4_MODEL_INDEX_SLOT_BYTES
#define GC4_IDX_PAGE_BYTES (GC4_IDX_SLOT_BYTES * GC4_PAGE_SLOTS)
#define GC4_FP8_BLOCK 128u
#define GC4_SELECT_CHUNK 256u
#define GC4_VERIFY_ROWS 256u
#define GC4_THREADS 256u
#define GC4_EPS SPARK_GIGACHAT4_MODEL_RMS_EPS
#define GC4_NORM_GATE SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT
#define GC4_ROUTED_SCALE SPARK_GIGACHAT4_MODEL_ROUTED_SCALE
#define GC4_SWIGLU_LIMIT SPARK_GIGACHAT4_MODEL_SWIGLU_LIMIT
#define GC4_MLA_SCALE SPARK_GIGACHAT4_MODEL_MLA_QK_SCALE
#define GC4_IDX_WSCALE SPARK_GIGACHAT4_MODEL_IDX_WSCALE
#define GC4_IDX_QK_SCALE SPARK_GIGACHAT4_MODEL_IDX_QK_SCALE

typedef struct Gc4Variant
{
	uint32_t hidden, layers, full_layers, gdn_layers, dense_layers;
	uint32_t dense_inter, moe_inter, experts, heads, gdn_k_heads, gdn_v_heads;
	float alpha_q, alpha_kv;
	const char *tag, *report_tag;
} Gc4Variant;

typedef struct Gc4Weight { const void *weight, *scale; } Gc4Weight;
typedef struct Gc4Norm { const uint16_t *w, *gu, *gd; } Gc4Norm;

typedef struct Gc4Layer
{
	Gc4Norm in_norm, post_attn_norm, pre_mlp_norm, post_mlp_norm, q_a_norm, kv_a_norm;
	Gc4Weight gdn_qkvz, gdn_out, q_a, q_b, kv_a, o_proj, idx_q, moe_w1, moe_w3, moe_w2;
	const uint16_t *gdn_ba, *gdn_conv, *gdn_norm, *uk, *uv, *o_gate;
	const uint16_t *idx_k, *idx_k_norm, *idx_weights, *ffn_gate_up, *ffn_down, *router, *shared_gu, *shared_down;
	const float *gdn_a_log, *gdn_dt_bias, *router_bias;
	uint32_t is_full, full_slot, gdn_slot;
} Gc4Layer;

typedef struct Gc4State
{
	CudaStagePackStateC pack;
	uint32_t is_fp8, expert_codec, local_heads, local_experts, expert_first, dense_rows, shared_rows;
	uint32_t gdn_heads, gdn_qk, gdn_v, gdn_channels, context_capacity, local_capacity, bitmap_words, indexing_units_max, collective_capacity;
	uint64_t gdn_state_bytes, gdn_window_bytes, partial_stride, tap_stride;
	const float *inv_freq;
	Gc4Norm final_norm;
	Gc4Layer layers[SPARK_GIGACHAT4_MODEL_MAX_LAYERS];
	int16_t tap_output[SPARK_GIGACHAT4_MODEL_MAX_LAYERS];
	uint8_t *gdn_state;
	uint16_t *gdn_window, *replay_qkv, *replay_ba, *tap_slab, *normed, *partial;
	uint16_t *gdn_qkvz, *gdn_qkv, *gdn_z, *gdn_ba, *gdn_qh, *gdn_kh, *gdn_val, *gdn_mixed;
	uint16_t *q_a, *q_c, *q, *query, *kv, *gathered, *latent, *value, *o_gate;
	uint16_t *idx_q, *idx_k, *gate_up, *inter, *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gu, *shared_act, *shared_out;
	float *gdn_ret, *gdn_beta, *gdn_snapshots, *send, *received, *idx_weights, *idx_scores, *router_f32, *route_weight, *packed_weight;
	uint32_t *idx_bitmaps, *selected, *split_positions, *split_offsets, *gather_seq, *gather_offset, *gather_context;
	uint32_t *route_expert, *route_global, *packed_expert, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView kv_views[SPARK_GIGACHAT4_MODEL_MAX_FULL_LAYERS], idx_views[SPARK_GIGACHAT4_MODEL_MAX_FULL_LAYERS];
} Gc4State;

typedef struct Gc4Frame { const SparkStageRunnerStep *step; SparkGpuStream stream; } Gc4Frame;

static inline CudaStageState *Gc4Base(Gc4State *s) { return &s->pack.base; }
static inline const CudaStageState *Gc4BaseC(const Gc4State *s) { return &s->pack.base; }
static inline const Gc4Variant *Gc4Var(const Gc4State *s) { return (const Gc4Variant *)s->pack.base.spec->cfg; }
static inline uint32_t Gc4RowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline int32_t Gc4Linear(const Gc4Weight *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = Gc4RowExact(step);
	const bool fp8 = w->scale != 0;
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= 2048u)));
	const LmScaleTensor sc = fp8 ? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_dim, in_dim, 1u, GC4_FP8_BLOCK) : LmScaleTensorNone();
	return LmLinearDispatchC(fp8 ? LM_FMT_FP8 : LM_FMT_BF16, w->weight, sc, src, dst, 0, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline int32_t Gc4Bf16Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = Gc4RowExact(step);
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (dst_f32 == 0 && rows > 8u && out_dim >= 4096u)));
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline SparkStatus Gc4RunGatedNorm(const Gc4Norm *n, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t dim, float scale, SparkGpuStream stream)
{
	if ( GigaChat4Skl2_gc4_gated_norm_256(rows, 1u, 1u, 0u, 1u, stream, src, n->w, n->gu, n->gd, dst, rows, dim, dim, 0u, GC4_EPS, scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4RunGatedNormResAdd(const Gc4Norm *n, const uint16_t *src, uint16_t *res, uint32_t rows, uint32_t dim, SparkGpuStream stream)
{
	if ( GigaChat4Skl2_gc4_gated_norm_res_add_256(rows, 1u, 1u, 0u, 1u, stream, src, res, n->w, n->gu, n->gd, res, rows, dim, dim, 0u, GC4_EPS, GC4_NORM_GATE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnRecur(Gc4State *s, const Gc4Layer *L, const SparkStageRunnerStep *step, const uint16_t *qkv,
	const uint16_t *ba, const uint32_t *kept, uint32_t commit, SparkGpuStream stream, uint32_t qkv_stride, uint16_t *replay_out)
{
	const CudaStageState *base = Gc4BaseC(s);
	const uint32_t rows = step->rows, seqs = step->sequences, heads = s->gdn_heads, tree = (step->tree != 0u && commit == 0u) ? 1u : 0u;
	const uint32_t istride = qkv_stride != 0u ? qkv_stride : s->gdn_channels;
	uint8_t *pool = s->gdn_state + (uint64_t)L->gdn_slot * base->slots * s->gdn_state_bytes;
	uint16_t *win = s->gdn_window + (uint64_t)L->gdn_slot * base->slots * (s->gdn_window_bytes / sizeof(uint16_t));
	if ( tree == 0u && commit != 0u && kept == 0 && CudaStagePrefillWave(step) )
	{
		const uint32_t rt = (rows + LM_CAUSAL_CONV_TILE_ROWS - 1u) / LM_CAUSAL_CONV_TILE_ROWS;
		const uint32_t ct = (s->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
		if ( GigaChat4Skl2_qwen_gdn_conv_prefill_2d_4_128_pdl(seqs, ct, rt, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, L->gdn_conv, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_qk, s->gdn_v, istride, seqs, rt == 1u ? 1u : 0u, step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			(rt > 1u && GigaChat4Skl2_qwen_gdn_conv_window_commit_4_pdl(seqs, (s->gdn_channels + GC4_THREADS - 1u) / GC4_THREADS, 1u, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, s->gdn_channels, istride, seqs, step->sequence_row_indices) != SPARK_GPU_SUCCESS) ||
			(step->positions != 0 && GigaChat4Skl2_qwen_gdn_exact_edge_pre_128_128_pdl(seqs, heads, GC4_GDN_V_DIM / LM_WARP_LANES, 0u, 1u, stream, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, s->gdn_qh, s->gdn_kh, s->gdn_val, ba, L->gdn_a_log, L->gdn_dt_bias, s->gdn_mixed, s->gdn_qk / GC4_GDN_K_DIM, heads, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS) ||
			GigaChat4Skl2_qwen_gdn_scalar_chunk_128_128_16_pdl(seqs, heads, 8u, 76800u, 1u, stream, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, s->gdn_qh, s->gdn_kh, s->gdn_val, ba, L->gdn_a_log, L->gdn_dt_bias, s->gdn_mixed, s->gdn_qk / GC4_GDN_K_DIM, heads, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			(step->positions != 0 && GigaChat4Skl2_qwen_gdn_exact_edge_post_128_128_pdl(seqs, heads, GC4_GDN_V_DIM / LM_WARP_LANES, 0u, 1u, stream, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, s->gdn_qh, s->gdn_kh, s->gdn_val, ba, L->gdn_a_log, L->gdn_dt_bias, s->gdn_mixed, s->gdn_qk / GC4_GDN_K_DIM, heads, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( tree == 0u )
	{
		const uint32_t gb = (heads + (GC4_THREADS / LM_WARP_LANES) - 1u) / (GC4_THREADS / LM_WARP_LANES);
		if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seqs )
		{
			const uint32_t cb = (s->gdn_channels + GC4_THREADS - 1u) / GC4_THREADS;
			if ( GigaChat4Skl2_qwen_gdn_conv_split_serial_4_128_pdl(seqs, cb + gb, 1u, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, L->gdn_conv, ba, L->gdn_a_log, L->gdn_dt_bias, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret, s->gdn_beta, replay_out, s->gdn_qk, s->gdn_v, heads, istride, cb, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( GigaChat4Skl2_gdn_conv_split_tiled_4_128_pdl(seqs, (s->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, L->gdn_conv, s->gdn_qh, s->gdn_kh, s->gdn_val, replay_out, s->gdn_qk, s->gdn_v, heads, istride, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			GigaChat4Skl2_qwen_gdn_gate_only_128_pdl(gb, rows, 1u, 0u, 1u, stream, ba, L->gdn_a_log, L->gdn_dt_bias, s->gdn_ret, s->gdn_beta, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmCausalConvLaunchC(GC4_GDN_CONV, LM_CONV_SWISH, 0u, 1u, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, L->gdn_conv, s->gdn_qkv, s->gdn_channels, seqs, commit, step->sequence_row_indices, rows, stream, step->parent_rows) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_qwen_gdn_split_expand_gate_256_128_pdl(rows, 1u, 1u, 0u, 1u, stream, s->gdn_qkv, ba, L->gdn_a_log, L->gdn_dt_bias, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret, s->gdn_beta, s->gdn_qk, s->gdn_v, heads, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkGpuError de = (commit != 0u && kept == 0 && CudaStagePrefillWave(step))
		? LmDeltaRuleChunkLaunchC(GC4_GDN_V_DIM, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret, s->gdn_beta, s->gdn_mixed, heads, 1u, seqs, commit, step->sequence_row_indices, stream)
		: LmDeltaRuleLaunchC(GC4_GDN_V_DIM, rows, pool, (uint32_t)s->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ret, s->gdn_beta, s->gdn_mixed, heads, 1u, seqs, commit, step->sequence_row_indices, stream, tree ? step->state_loads : 0, tree ? step->state_saves : 0, tree ? s->gdn_snapshots : 0);
	if ( de != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4GdnAttn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, heads = s->gdn_heads, qkvz_w = s->gdn_channels + s->gdn_v;
	const uint64_t replay = (uint64_t)L->gdn_slot * GC4_VERIFY_ROWS;
	const bool fused_qkvz = step->tree == 0u;
	if ( step->commit == 0u && rows > GC4_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( fused_qkvz )
	{
		if ( Gc4Linear(&L->gdn_qkvz, s->normed, s->gdn_qkvz, rows, v->hidden, qkvz_w, step, stream) != LM_LAUNCH_OK ||
			Gc4Bf16Linear(L->gdn_ba, s->normed, s->gdn_ba, 0, rows, v->hidden, 2u * heads, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint64_t elem_b = s->is_fp8 != 0u ? 1u : sizeof(uint16_t);
		const Gc4Weight w_qkv = { L->gdn_qkvz.weight, L->gdn_qkvz.scale };
		const Gc4Weight w_z = {
			(const uint8_t *)L->gdn_qkvz.weight + (uint64_t)s->gdn_channels * v->hidden * elem_b,
			L->gdn_qkvz.scale != 0 ? (const float *)L->gdn_qkvz.scale + (uint64_t)s->gdn_channels * (v->hidden / GC4_FP8_BLOCK) : 0
		};
		if ( Gc4Linear(&w_qkv, s->normed, s->gdn_qkv, rows, v->hidden, s->gdn_channels, step, stream) != LM_LAUNCH_OK ||
			Gc4Linear(&w_z, s->normed, s->gdn_z, rows, v->hidden, s->gdn_v, step, stream) != LM_LAUNCH_OK ||
			Gc4Bf16Linear(L->gdn_ba, s->normed, s->gdn_ba, 0, rows, v->hidden, 2u * heads, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->commit == 0u )
	{
		if ( (!fused_qkvz && SparkGpuMemcpyAsync(s->replay_qkv + replay * s->gdn_channels, s->gdn_qkv, (uint64_t)rows * s->gdn_channels * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) ||
			SparkGpuMemcpyAsync(s->replay_ba + replay * (2u * heads), s->gdn_ba, (uint64_t)rows * (2u * heads) * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	CudaStageRowState(base, L->gdn_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkStatus st = Gc4GdnRecur(s, L, step, fused_qkvz ? s->gdn_qkvz : (step->tree != 0u ? s->replay_qkv + replay * s->gdn_channels : s->gdn_qkv),
		s->gdn_ba, 0, step->commit, stream, fused_qkvz ? qkvz_w : 0u, (fused_qkvz && step->commit == 0u) ? (s->replay_qkv + replay * s->gdn_channels) : 0);
	CudaStageRowState(base, L->gdn_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( GigaChat4Skl2_head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16((heads + 7u) >> 3u, rows, 1u, 0u, 1u, stream,
			s->gdn_mixed, fused_qkvz ? s->gdn_qkvz : s->gdn_z, L->gdn_norm, s->gdn_mixed, rows, heads, fused_qkvz ? qkvz_w : s->gdn_v, fused_qkvz ? s->gdn_channels : 0u) != SPARK_GPU_SUCCESS ||
		Gc4Linear(&L->gdn_out, s->gdn_mixed, s->partial, rows, s->gdn_v, v->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4MergeChunked(Gc4State *s, SparkKvShard shard, const void *cands, uint64_t rank_stride, uint32_t keep,
	const SparkStageRunnerStep *step, uint32_t row_off, uint32_t row_cnt, uint32_t *dst_sel, SparkGpuStream stream)
{
	for ( uint32_t first = 0u; first < row_cnt; first += GC4_SELECT_CHUNK )
	{
		const uint32_t count = row_cnt - first < GC4_SELECT_CHUNK ? row_cnt - first : GC4_SELECT_CHUNK;
		if ( LmIndexSelectMergeLaunchC((const uint8_t *)cands + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES, rank_stride, shard, keep,
				step->sequence_of_row + row_off + first, step->context_length, step->positions + row_off + first, GC4_IDX_TOPK, GC4_IDX_TOPK, count,
				s->bitmap_words, s->idx_bitmaps, dst_sel + (uint64_t)first * GC4_IDX_TOPK, Gc4Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4FullAttn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = Gc4RowExact(step), lh = s->local_heads;
	const bool prefill = CudaStagePrefillUnified(step);
	const bool host_dense = step->gather_context != 0u && step->gather_context <= GC4_IDX_TOPK, run_idx = !host_dense;
	const uint64_t unit_bytes = (uint64_t)v->hidden * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA) + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *kv_view = &s->kv_views[L->full_slot], *iv = &s->idx_views[L->full_slot];
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > s->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( Gc4Linear(&L->q_a, s->normed, s->q_a, rows, v->hidden, GC4_Q_LORA, step, stream) != LM_LAUNCH_OK ||
		Gc4RunGatedNorm(&L->q_a_norm, s->q_a, s->q_c, rows, GC4_Q_LORA, GC4_NORM_GATE * v->alpha_q, stream) != SPARK_STATUS_OK ||
		Gc4Linear(&L->q_b, s->q_c, s->q, rows, GC4_Q_LORA, lh * GC4_QK_DIM, step, stream) != LM_LAUNCH_OK ||
		Gc4Linear(&L->kv_a, s->normed, s->kv, rows, v->hidden, GC4_SLOT, step, stream) != LM_LAUNCH_OK ||
		Gc4Bf16Linear(L->o_gate, s->normed, s->o_gate, 0, rows, v->hidden, lh * GC4_V_DIM, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, L->full_slot, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( GigaChat4Skl2_gc4_kv_prep_store_256(rows, 1u, 1u, 0u, 1u, stream, s->kv, L->kv_a_norm.w, L->kv_a_norm.gu, L->kv_a_norm.gd,
			s->inv_freq, step->positions, store_pos, step->sequence_of_row, kv_view, GC4_EPS, GC4_NORM_GATE * v->alpha_kv) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, L->full_slot, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( Gc4Bf16Linear(L->idx_k, s->normed, s->idx_k, 0, rows, v->hidden, GC4_IDX_DIM, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( run_idx )
	{
		if ( Gc4Linear(&L->idx_q, s->q_c, s->idx_q, rows, GC4_Q_LORA, GC4_IDX_WIDTH, step, stream) != LM_LAUNCH_OK ||
			Gc4Bf16Linear(L->idx_weights, s->normed, 0, s->idx_weights, rows, v->hidden, GC4_IDX_HEADS, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( GigaChat4Skl2_gc4_index_prep_store_128(host_dense ? rows : (GC4_IDX_HEADS + 1u), host_dense ? 1u : rows, 1u, 0u, 1u, stream,
			s->idx_q, s->idx_k, L->idx_k_norm, s->idx_weights, s->inv_freq, step->positions, store_pos, step->sequence_of_row,
			iv, host_dense ? 1u : 0u, GC4_IDX_HEADS, GC4_IDX_WSCALE, GC4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows == 1u && !prefill )
	{
		if ( GigaChat4Skl2_glm52_kv_b_key_rope_b1_32(GC4_KV_LORA / 16u, lh, 1u, 0u, 1u, stream, s->q, L->uk, step->positions, s->inv_freq, s->query, GC4_QK_NOPE, GC4_KV_LORA, GC4_QK_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmPerHeadProjectChainLaunchC(GC4_QK_NOPE, GC4_KV_LORA, GC4_QK_DIM, 0u, GC4_SLOT, s->q, L->uk, s->query, lh, rows, stream, exact, prefill ? 1u : 0u) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_gc4_prefill_extract_rope_32(rows, lh, 1u, 0u, 1u, stream, s->q, s->query, step->positions, s->inv_freq, rows, lh, GC4_QK_DIM, GC4_QK_NOPE, GC4_SLOT, GC4_KV_LORA) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t gather_ctx = (step->gather_context != 0u && step->gather_context <= s->context_capacity) ? step->gather_context : 0u;
	const uint64_t comm_min = (uint64_t)degree * s->partial_stride * sizeof(float);
	const uint64_t cand_min = (((uint64_t)base->max_rows + degree - 1u) / degree) * degree * GC4_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t send_cap_bytes = comm_min > cand_min ? comm_min : cand_min;
	const uint32_t local_kv_keys = gather_ctx != 0u ? SparkKvShardGatherKeys(kv_view->shard, gather_ctx) : 0u;
	const uint32_t kv_pack_units = local_kv_keys != 0u ? (uint32_t)(((uint64_t)local_kv_keys * GC4_KV_SLOT_BYTES + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
	const uint32_t select_slice = (rows + degree - 1u) / degree;
	const uint32_t idx_keep = gather_ctx != 0u ? (local_kv_keys < GC4_IDX_TOPK ? local_kv_keys : GC4_IDX_TOPK) : 0u;
	const bool use_kv_gather = prefill && gather_ctx >= rows && kv_pack_units <= s->indexing_units_max && (s->collective_capacity == 0u || kv_pack_units <= s->collective_capacity) &&
		kv_rank_stride <= send_cap_bytes && (host_dense || (uint64_t)degree * select_slice * idx_keep * LM_INDEX_SHARD_CANDIDATE_BYTES <= send_cap_bytes);
	if ( use_kv_gather )
	{
		if ( run_idx )
		{
			const uint32_t score_stride = (local_kv_keys > 0u && local_kv_keys <= s->local_capacity) ? local_kv_keys : s->local_capacity;
			const uint32_t keep = score_stride < GC4_IDX_TOPK ? score_stride : GC4_IDX_TOPK;
			uint8_t *cand_local = (uint8_t *)s->received;
			if ( LmWeightedSparseScoreLaunchC(GC4_PAGE_SLOTS, GC4_IDX_SLOT_BYTES, GC4_IDX_HEADS, GC4_IDX_DIM, 0u, 1u, 0, *iv, s->idx_q, s->idx_weights, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, GC4_IDX_QK_SCALE, s->idx_scores, stream, 0, 0, GC4_IDX_TOPK) != SPARK_GPU_SUCCESS ||
				LmIndexSelectLocalLaunchC(iv->shard, s->idx_scores, score_stride, step->sequence_of_row, step->context_length, step->positions, keep, GC4_IDX_TOPK, rows, cand_local, Gc4Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( degree > 1u )
			{
				const uint32_t padded_rows = select_slice * degree, own_first = base->tp_rank * select_slice;
				const uint32_t own_rows = own_first < rows ? (rows - own_first < select_slice ? rows - own_first : select_slice) : 0u;
				if ( padded_rows > rows && GigaChat4Skl2_g5n_pad_candidates_256((uint32_t)(((uint64_t)(padded_rows - rows) * keep + GC4_THREADS - 1u) / GC4_THREADS), 1u, 1u, 0u, 1u, stream, cand_local, rows, padded_rows, keep) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 4u * select_slice, keep, s->received, s->send)) != SPARK_STATUS_OK ) return status;
				if ( (status = Gc4MergeChunked(s, iv->shard, s->send, (uint64_t)select_slice * keep, keep, step, own_first, own_rows, s->split_positions, stream)) != SPARK_STATUS_OK ) return status;
				if ( (status = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 2u * select_slice, GC4_IDX_TOPK, s->split_positions, s->selected)) != SPARK_STATUS_OK ) return status;
			}
			else if ( (status = Gc4MergeChunked(s, iv->shard, cand_local, (uint64_t)rows * keep, keep, step, 0u, rows, s->selected, stream)) != SPARK_STATUS_OK ) return status;
			if ( GigaChat4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, iv->shard.degree, iv->shard.rank, iv->shard.grain, s->selected, step->sequence_of_row, step->context_length, step->positions, GC4_IDX_TOPK, s->split_positions, s->split_offsets) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		LmKvShardGatherAllView all_view;
		memset(&all_view, 0, sizeof(all_view));
		if ( GigaChat4Skl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, step->sequence_of_row, gather_ctx, s->gather_seq, s->gather_offset, s->gather_context) != SPARK_GPU_SUCCESS ||
			LmKvShardGatherPackRangeLaunchC(*kv_view, s->gather_seq, s->gather_offset, s->gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL, local_kv_keys, (uint8_t *)s->send, GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, s->send, s->gathered)) != SPARK_STATUS_OK ) return status;
		if ( LmKvShardGatherAllViewInitC(&all_view, GC4_PAGE_SLOTS, 1u, kv_view->pages, kv_view->shard, (const uint8_t *)s->gathered, kv_rank_stride, s->gather_offset, s->gather_context) != 0 )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LmLatentShardAttendHeadsLaunchC(GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, GC4_KV_LORA, GC4_QK_ROPE, LmKvShardGatherAllToAnyView(all_view), s->query, (uint64_t)rows * lh * GC4_SLOT, lh, lh, step->sequence_of_row, step->context_length, step->positions, host_dense ? 0 : s->selected, GC4_IDX_TOPK, GC4_IDX_TOPK, GC4_MLA_SCALE, s->send, (uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA), lh, 1u, rows, stream, host_dense ? 0 : s->split_positions, host_dense ? 0 : s->split_offsets, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
			LmLatentShardMergeLaunchC(GC4_KV_LORA, s->send, (uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA), 1u, lh, s->latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		uint64_t query_stride = (uint64_t)rows * lh * GC4_SLOT;
		if ( run_idx )
		{
			const uint32_t ctx = gather_ctx != 0u ? gather_ctx : s->context_capacity;
			const uint32_t local_keys = SparkKvShardGatherKeys(iv->shard, ctx);
			const uint32_t score_stride = (local_keys > 0u && local_keys <= s->local_capacity) ? local_keys : s->local_capacity;
			const uint32_t keep = score_stride < GC4_IDX_TOPK ? score_stride : GC4_IDX_TOPK;
			const uint64_t cand_offset = query_stride * sizeof(uint16_t);
			const uint32_t gather_units = (uint32_t)((cand_offset + (uint64_t)rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
			const uint32_t *forks = step->tree != 0u ? step->fork_positions : 0, *offs = step->tree != 0u ? step->slot_offsets : 0;
			if ( LmWeightedSparseScoreLaunchC(GC4_PAGE_SLOTS, GC4_IDX_SLOT_BYTES, GC4_IDX_HEADS, GC4_IDX_DIM, 0u, 1u, 0, *iv, s->idx_q, s->idx_weights, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, GC4_IDX_QK_SCALE, s->idx_scores, stream, forks, offs, GC4_IDX_TOPK) != SPARK_GPU_SUCCESS ||
				LmIndexSelectLocalLaunchC(iv->shard, s->idx_scores, score_stride, step->sequence_of_row, step->context_length, step->positions, keep, GC4_IDX_TOPK, rows, (uint8_t *)s->query + cand_offset, Gc4Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (status = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gather_units, 0u, s->query, s->gathered)) != SPARK_STATUS_OK ) return status;
			query_stride = (uint64_t)gather_units * v->hidden;
			if ( (status = Gc4MergeChunked(s, iv->shard, (const uint8_t *)s->gathered + cand_offset, (uint64_t)gather_units * (unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES), keep, step, 0u, rows, s->selected, stream)) != SPARK_STATUS_OK ) return status;
			if ( GigaChat4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, iv->shard.degree, iv->shard.rank, iv->shard.grain, s->selected, step->sequence_of_row, step->context_length, step->positions, GC4_IDX_TOPK, s->split_positions, s->split_offsets) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( (status = CudaStageAllGather(base, stream, rows, lh * GC4_SLOT, v->hidden, s->query, s->gathered)) != SPARK_STATUS_OK ) { return status; }
		if ( LmLatentShardAttendHeadsLaunchC(GC4_PAGE_SLOTS, GC4_KV_PAGE_BYTES, GC4_KV_SLOT_BYTES, GC4_KV_LORA, GC4_QK_ROPE, LmKvShardToAnyView(*kv_view), s->gathered, query_stride, lh, v->heads, step->sequence_of_row, step->context_length, step->positions, host_dense ? 0 : s->selected, GC4_IDX_TOPK, GC4_IDX_TOPK, GC4_MLA_SCALE, s->send, partial_stride, lh, 1u, rows, stream, host_dense ? 0 : s->split_positions, host_dense ? 0 : s->split_offsets, 4u, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, s->send, s->received)) != SPARK_STATUS_OK ) return status;
		if ( LmLatentShardMergeLaunchC(GC4_KV_LORA, s->received, partial_stride, degree, lh, s->latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkGpuError uv_err = SPARK_GPU_SUCCESS;
	if ( rows == 1u && !prefill )
		uv_err = GigaChat4Skl2_glm52_kv_b_value_b1_gate_32(GC4_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	else if ( !prefill && rows <= LM_PROJECT_CHAIN_ROWS )
		uv_err = rows == 2u ? GigaChat4Skl2_glm52_kv_b_value_chain_r2(GC4_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u)
			: (rows <= 4u ? GigaChat4Skl2_glm52_kv_b_value_chain_r4(GC4_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u)
			: GigaChat4Skl2_glm52_kv_b_value_chain_r8(GC4_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u));
	else if ( exact == 0u )
		uv_err = GigaChat4Skl2_glm52_kv_b_value_mma_gate_128(GC4_V_DIM / LM_PROJECT_MMA_OUTPUTS, lh, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, GC4_KV_LORA, GC4_V_DIM, GC4_V_DIM, 0u, 0u);
	else
		uv_err = LmPerHeadProjectChainLaunchC(GC4_KV_LORA, GC4_V_DIM, GC4_KV_LORA, 0u, GC4_V_DIM, s->latent, L->uv, s->value, lh, rows, stream, exact, prefill ? 1u : 0u);
	if ( uv_err != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_ling_output_gate_256(rows, 1u, 1u, 0u, 1u, stream, s->value, s->o_gate, lh * GC4_V_DIM) != SPARK_GPU_SUCCESS ||
		Gc4Linear(&L->o_proj, s->value, s->partial, rows, lh * GC4_V_DIM, v->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t Gc4ExpertProj(const Gc4State *s, const LmLocalExpertRoutes *routes, const Gc4Weight *w, const uint16_t *src, uint16_t *dst,
	uint32_t is_down, uint32_t in_dim, uint32_t out_dim, uint32_t exact, SparkGpuStream stream, bool force_stream)
{
	const Gc4Variant *v = Gc4Var(s);
	const LmWeightFormat fmt = LmWeightCodecFormatC(s->expert_codec);
	const LmScaleTensor sc = LmWeightCodecScaleTensorC(s->expert_codec, w->scale, s->local_experts, out_dim, in_dim);
	if ( exact == 0u && LmFormatInfo(fmt).stream_supported != 0u && (force_stream || routes->rows >= 32u) )
	{
		const uint32_t exp_loc = (uint32_t)(((uint64_t)routes->routes * s->local_experts + v->experts - 1u) / v->experts);
		const int32_t st = LmStreamGemmGroupedC(fmt, w->weight, sc, src, dst, routes->group_row_offset,
			is_down != 0u ? 0 : routes->route_source_token, routes->local_experts, exp_loc > 0u ? exp_loc : 1u, in_dim, out_dim, routes->multiprocessors, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return is_down != 0u ? LmLocalExpertsDownC(fmt, routes, w->weight, sc, src, dst, in_dim, out_dim, stream, exact)
		: LmLocalExpertsUpC(fmt, routes, w->weight, sc, src, dst, in_dim, out_dim, stream, exact);
}

static inline SparkStatus Gc4DenseFfn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	if ( Gc4Bf16Linear(L->ffn_gate_up, s->normed, s->gate_up, 0, f->step->rows, v->hidden, 2u * s->dense_rows, f->step, f->stream) != LM_LAUNCH_OK ||
		GigaChat4Skl2_ling_silu_mul_limit_256(f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->gate_up, s->inter, s->dense_rows, 4u, GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
		Gc4Bf16Linear(L->ffn_down, s->inter, s->partial, 0, f->step->rows, s->dense_rows, v->hidden, f->step, f->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4MoeFfn(Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, routes_n = rows * GC4_TOP_K, exact = Gc4RowExact(step);
	const bool pw = CudaStagePrefillWave(step);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, GC4_TOP_K, s->local_experts + 1u);
	const uint32_t n_up = (v->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (v->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const LmLocalExpertRoutes routes = {
		s->group_row_offset, s->route_source_token, s->tile_prefix_up, s->tile_prefix_down,
		rows, routes_n, GC4_TOP_K, s->local_experts, step->multiprocessors != 0u ? step->multiprocessors : 48u
	};
	if ( Gc4Bf16Linear(L->router, s->normed, 0, s->router_f32, rows, v->hidden, v->experts, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows <= 4u )
	{
		if ( GigaChat4Skl2_hy4_sigmoid_route_small_256(1u, 1u, 1u, 0u, 1u, stream, s->router_f32, L->router_bias, rows, v->experts, s->expert_first, s->local_experts, GC4_ROUTED_SCALE, step->route_fault, s->route_expert, s->route_weight, s->packed_expert, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( GigaChat4Skl2_ling_group_topk_256((rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream, s->router_f32, L->router_bias, rows, v->experts, 1u, 1u, s->expert_first, s->local_experts, GC4_ROUTED_SCALE, step->route_fault, s->route_expert, s->route_weight) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, s->route_weight, routes_n, GC4_TOP_K, s->local_experts + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Gc4Bf16Linear(L->shared_gu, s->normed, s->shared_gu, 0, rows, v->hidden, 2u * s->shared_rows, step, stream) != LM_LAUNCH_OK ||
		GigaChat4Skl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, s->shared_gu, s->shared_act, s->shared_rows, 4u, GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
		Gc4Bf16Linear(L->shared_down, s->shared_act, s->shared_out, 0, rows, s->shared_rows, v->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Gc4ExpertProj(s, &routes, &L->moe_w1, s->normed, s->expert_gate, 0u, v->hidden, v->moe_inter, exact, stream, pw) != LM_LAUNCH_OK ||
		Gc4ExpertProj(s, &routes, &L->moe_w3, s->normed, s->expert_up, 0u, v->hidden, v->moe_inter, exact, stream, pw) != LM_LAUNCH_OK ||
		GigaChat4Skl2_ling_silu_clamp_packed_256(LmVecBlocksC(v->moe_inter, GC4_THREADS), routes_n, 1u, 0u, 1u, stream, s->expert_gate, s->expert_up, s->packed_weight, s->group_row_offset, s->local_experts, s->expert_act, v->moe_inter, 4u, GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
		Gc4ExpertProj(s, &routes, &L->moe_w2, s->expert_act, s->expert_out, 1u, v->moe_inter, v->hidden, exact, stream, pw) != LM_LAUNCH_OK ||
		GigaChat4Skl2_ling_moe_local_finalize_256(LmVecBlocksC(v->hidden, GC4_THREADS), rows, 1u, 0u, 1u, stream, s->expert_out, s->route_packed_row, s->route_expert, s->route_weight, s->shared_out, s->partial, GC4_TOP_K, s->local_experts, v->hidden, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	Gc4State *s = (Gc4State *)model;
	Gc4Frame *f = (Gc4Frame *)frame_void;
	const CudaStageState *base = Gc4BaseC(s);
	const SparkStatus st = CudaStageCheckTreeBeginC(step, true, 0);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	f->step = step; f->stream = (SparkGpuStream)queue;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4StepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const Gc4Frame *f = (const Gc4Frame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const Gc4Layer *L = &s->layers[index];
	SparkStatus status;
	(void)queue;
	if ( index >= v->layers ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = Gc4RunGatedNorm(&L->in_norm, step->hidden_bf16, s->normed, step->rows, v->hidden, GC4_NORM_GATE, stream)) != SPARK_STATUS_OK ) return status;
	if ( (status = (L->is_full != 0u ? Gc4FullAttn(s, f, L) : Gc4GdnAttn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(Gc4BaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( (status = Gc4RunGatedNormResAdd(&L->post_attn_norm, s->partial, step->hidden_bf16, step->rows, v->hidden, stream)) != SPARK_STATUS_OK ) return status;
	if ( (status = Gc4RunGatedNorm(&L->pre_mlp_norm, step->hidden_bf16, s->normed, step->rows, v->hidden, GC4_NORM_GATE, stream)) != SPARK_STATUS_OK ) return status;
	if ( (status = (index < v->dense_layers ? Gc4DenseFfn(s, f, L) : Gc4MoeFfn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(Gc4BaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( (status = Gc4RunGatedNormResAdd(&L->post_mlp_norm, s->partial, step->hidden_bf16, step->rows, v->hidden, stream)) != SPARK_STATUS_OK ) return status;
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * v->hidden;
		if ( GigaChat4Skl2_m4_tap_copy_bf16_256(((v->hidden >> 3u) + GC4_THREADS - 1u) / GC4_THREADS, step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, dst, step->rows, v->hidden, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(Gc4BaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus Gc4StepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const SparkStageRunnerStep *step = ((const Gc4Frame *)frame_void)->step;
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( (status = Gc4RunGatedNorm(&s->final_norm, step->hidden_bf16, s->normed, step->rows, v->hidden, GC4_NORM_GATE, stream)) != SPARK_STATUS_OK ) return status;
	if ( SparkGpuMemcpyAsync(step->hidden_bf16, s->normed, (uint64_t)step->rows * v->hidden * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus Gc4StepRun(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	const uint32_t layers = Gc4Var((const Gc4State *)model)->layers;
	Gc4Frame frame;
	SparkStatus status = Gc4StepBegin(model, step, &frame, queue);
	for ( uint32_t l = 0u; status == SPARK_STATUS_OK && l < layers; ++l )
		status = Gc4StepLayer(model, &frame, l, queue);
	return Gc4StepEnd(model, &frame, status, queue);
}

static inline SparkStatus Gc4KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *base = Gc4BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	SparkStatus status = CudaStageKeepRowsCheck(base, step, kept);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( step->tree != 0u )
	{
		status = CudaStageKeepMoveTwoViewsC(GC4_PAGE_SLOTS, GC4_KV_SLOT_BYTES, s->kv_views, v->full_layers, GC4_SLOT,
			GC4_IDX_SLOT_BYTES, s->idx_views, v->full_layers, GC4_IDX_DIM, base, step, kept, stream_void, true);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	for ( uint32_t i = 0u; i < v->layers; ++i )
	{
		const Gc4Layer *L = &s->layers[i];
		if ( L->is_full != 0u ) continue;
		const uint64_t replay = (uint64_t)L->gdn_slot * GC4_VERIFY_ROWS;
		status = Gc4GdnRecur(s, L, step, s->replay_qkv + replay * s->gdn_channels, s->replay_ba + replay * (2u * s->gdn_heads), kept, 1u, stream, 0u, 0);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return CudaStageLaunched();
}

static inline SparkStatus Gc4TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	return CudaStageTapPlanApplyC(v->tag, "a layer output is its bf16 residual before final GatedNorm", plan, s->tap_output, v->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t Gc4Accepts(const SparkStageRunnerConfiguration *cfg)
{
	const uint32_t lc = cfg->linear_weight_codec, ec = cfg->expert_weight_codec != 0u ? cfg->expert_weight_codec : lc;
	return ((lc == SPARK_WEIGHT_CODEC_FP8_E4M3 || lc == SPARK_WEIGHT_CODEC_BF16) &&
		(ec == SPARK_WEIGHT_CODEC_BF16 || ec == SPARK_WEIGHT_CODEC_FP8_E4M3 || ec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)) ? 1u : 0u;
}

static inline SparkStatus Gc4Prepare(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Gc4State *s = (Gc4State *)model;
	s->is_fp8 = cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	s->expert_codec = cfg->expert_weight_codec != 0u ? cfg->expert_weight_codec : cfg->linear_weight_codec;
	s->context_capacity = cfg->kv_pages_per_sequence * GC4_PAGE_SLOTS;
	s->collective_capacity = cfg->device_collective != 0 ? cfg->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4ConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	if ( cfg == 0 || cfg->tp_degree == 0u || cfg->tp_rank >= cfg->tp_degree || (GC4_VOCAB % cfg->tp_degree) != 0u ||
		(v->heads % cfg->tp_degree) != 0u || (v->experts % cfg->tp_degree) != 0u || (v->dense_inter % cfg->tp_degree) != 0u ||
		(v->moe_inter % cfg->tp_degree) != 0u || (v->gdn_k_heads % cfg->tp_degree) != 0u || (v->gdn_v_heads % cfg->tp_degree) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t le = v->experts / cfg->tp_degree, ef = cfg->tp_rank * le;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", v->hidden }, { "layers", v->layers },
		{ "full_layers", v->full_layers }, { "gdn_layers", v->gdn_layers }, { "dense_layers", v->dense_layers },
		{ "vocab_rows", GC4_VOCAB / cfg->tp_degree }, { "dense_rows", v->dense_inter / cfg->tp_degree },
		{ "shared_rows", v->moe_inter / cfg->tp_degree }, { "experts", v->experts }, { "local_experts", le },
		{ "expert_first", ef }, { "top_k", GC4_TOP_K }, { "moe_intermediate", v->moe_inter }, { "is_fp8", s->is_fp8 }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(v->tag, &s->pack.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	s->local_heads = v->heads / cfg->tp_degree; s->local_experts = le; s->expert_first = ef;
	s->dense_rows = v->dense_inter / cfg->tp_degree; s->shared_rows = v->moe_inter / cfg->tp_degree;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4ShapeFn(void *model)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *st = Gc4BaseC(s);
	const uint64_t unit_bytes = (uint64_t)v->hidden * sizeof(uint16_t);
	s->gdn_heads = v->gdn_v_heads / st->tp_degree;
	s->gdn_qk = (v->gdn_k_heads / st->tp_degree) * GC4_GDN_K_DIM;
	s->gdn_v = s->gdn_heads * GC4_GDN_V_DIM;
	s->gdn_channels = 2u * s->gdn_qk + s->gdn_v;
	s->gdn_state_bytes = (uint64_t)s->gdn_heads * GC4_GDN_K_DIM * GC4_GDN_V_DIM * sizeof(float);
	s->gdn_window_bytes = (uint64_t)s->gdn_channels * GC4_GDN_CONV * sizeof(uint16_t);
	s->local_capacity = ((s->context_capacity + st->tp_degree - 1u) / st->tp_degree + 63u) / 64u * 64u;
	s->context_capacity = (s->context_capacity + 63u) / 64u * 64u;
	if ( s->local_capacity < GC4_IDX_TOPK ) s->local_capacity = GC4_IDX_TOPK;
	if ( s->context_capacity < GC4_IDX_TOPK ) s->context_capacity = GC4_IDX_TOPK;
	s->bitmap_words = LmIndexSelectBitmapWords(s->context_capacity);
	s->indexing_units_max = (uint32_t)(((uint64_t)st->max_rows * s->local_heads * GC4_SLOT * sizeof(uint16_t) + (uint64_t)st->max_rows * GC4_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
	s->partial_stride = CudaStageRecordStride(st->max_rows, (uint64_t)s->local_heads * LM_LATENT_SHARD_RECORD_FLOATS(GC4_KV_LORA), v->hidden);
	return SPARK_STATUS_OK;
}

static inline uint64_t Gc4Plan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	const CudaStageState *st = Gc4BaseC(s);
	const uint64_t rows = st->max_rows, b2 = sizeof(uint16_t), width = rows * v->hidden * b2, routes = rows * GC4_TOP_K;
	const uint64_t deg = st->tp_degree, groups = s->local_experts + 2u, gdn_l = v->gdn_layers;
	const uint64_t comm_min = deg * s->partial_stride * sizeof(float);
	const uint64_t cand_min = ((rows + deg - 1u) / deg) * deg * GC4_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t comm = comm_min > cand_min ? comm_min : cand_min;
	const uint64_t q_bytes = rows * s->local_heads * GC4_SLOT * b2 + rows * GC4_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t gather_bytes = (uint64_t)s->indexing_units_max * v->hidden * b2;
	const uint64_t gathered_sz = deg * q_bytes > gather_bytes ? deg * q_bytes : gather_bytes;
	const CudaStageSlice persistent[] = {
		{ (void **)&s->gdn_state, lane == 0u ? gdn_l * st->slots * s->gdn_state_bytes : 0u },
		{ (void **)&s->gdn_window, lane == 0u ? gdn_l * st->slots * s->gdn_window_bytes : 0u },
		{ (void **)&s->replay_qkv, gdn_l * GC4_VERIFY_ROWS * s->gdn_channels * b2 },
		{ (void **)&s->replay_ba, gdn_l * GC4_VERIFY_ROWS * (2u * s->gdn_heads) * b2 },
	};
	const uint64_t fixed = CUDA_STAGE_PLACE(persistent, base_ptr);
	uint8_t *sb = base_ptr != 0 ? base_ptr + fixed : 0;
	const CudaStageSlice scratch[] = {
		{ (void **)&s->normed, width }, { (void **)&s->partial, width },
		{ (void **)&s->gdn_qkvz, rows * (s->gdn_channels + s->gdn_v) * b2 },
		{ (void **)&s->gdn_qkv, rows * s->gdn_channels * b2 }, { (void **)&s->gdn_z, rows * s->gdn_v * b2 },
		{ (void **)&s->gdn_ba, rows * 2u * s->gdn_heads * b2 },
		{ (void **)&s->gdn_qh, rows * s->gdn_v * b2 }, { (void **)&s->gdn_kh, rows * s->gdn_v * b2 },
		{ (void **)&s->gdn_val, rows * s->gdn_v * b2 }, { (void **)&s->gdn_mixed, rows * s->gdn_v * b2 },
		{ (void **)&s->gdn_ret, rows * s->gdn_v * sizeof(float) }, { (void **)&s->gdn_beta, rows * s->gdn_heads * sizeof(float) },
		{ (void **)&s->gdn_snapshots, LmDeltaRuleSnapshotBytes(s->gdn_heads, GC4_GDN_K_DIM, GC4_GDN_V_DIM) },
		{ (void **)&s->q_a, rows * GC4_Q_LORA * b2 }, { (void **)&s->q_c, rows * GC4_Q_LORA * b2 },
		{ (void **)&s->q, rows * s->local_heads * GC4_QK_DIM * b2 }, { (void **)&s->query, q_bytes },
		{ (void **)&s->kv, rows * GC4_SLOT * b2 }, { (void **)&s->gathered, gathered_sz },
		{ (void **)&s->latent, rows * s->local_heads * GC4_KV_LORA * b2 },
		{ (void **)&s->value, rows * s->local_heads * GC4_V_DIM * b2 },
		{ (void **)&s->o_gate, rows * s->local_heads * GC4_V_DIM * b2 },
		{ (void **)&s->idx_q, rows * GC4_IDX_WIDTH * b2 }, { (void **)&s->idx_k, rows * GC4_IDX_DIM * b2 },
		{ (void **)&s->idx_weights, rows * GC4_IDX_HEADS * sizeof(float) },
		{ (void **)&s->idx_scores, rows * s->local_capacity * sizeof(float) },
		{ (void **)&s->idx_bitmaps, (uint64_t)GC4_SELECT_CHUNK * s->bitmap_words * sizeof(uint32_t) },
		{ (void **)&s->selected, ((rows + deg - 1u) / deg) * deg * GC4_IDX_TOPK * sizeof(uint32_t) },
		{ (void **)&s->split_positions, ((rows + deg - 1u) / deg) * deg * GC4_IDX_TOPK * sizeof(uint32_t) },
		{ (void **)&s->split_offsets, rows * (deg + 1u) * sizeof(uint32_t) },
		{ (void **)&s->gather_seq, sizeof(uint32_t) }, { (void **)&s->gather_offset, (uint64_t)st->slots * sizeof(uint32_t) }, { (void **)&s->gather_context, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&s->send, comm }, { (void **)&s->received, comm },
		{ (void **)&s->gate_up, rows * 2u * s->dense_rows * b2 }, { (void **)&s->inter, rows * s->dense_rows * b2 },
		{ (void **)&s->router_f32, rows * v->experts * sizeof(float) },
		{ (void **)&s->route_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_global, routes * sizeof(uint32_t) },
		{ (void **)&s->packed_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_weight, routes * sizeof(float) },
		{ (void **)&s->packed_weight, routes * sizeof(float) }, { (void **)&s->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&s->route_packed_row, routes * sizeof(uint32_t) }, { (void **)&s->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, groups * sizeof(uint32_t) }, { (void **)&s->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&s->expert_gate, routes * v->moe_inter * b2 }, { (void **)&s->expert_up, routes * v->moe_inter * b2 },
		{ (void **)&s->expert_act, routes * v->moe_inter * b2 }, { (void **)&s->expert_out, routes * v->hidden * b2 },
		{ (void **)&s->shared_gu, rows * 2u * s->shared_rows * b2 }, { (void **)&s->shared_act, rows * s->shared_rows * b2 },
		{ (void **)&s->shared_out, width },
	};
	return fixed + CUDA_STAGE_PLACE(scratch, sb);
}

static inline SparkStatus Gc4Head(void *model, SparkStageRunnerModelGeometry *geometry)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(v->tag, &s->pack.pack, Gc4BaseC(s)->tp_degree, GC4_VOCAB, v->hidden, geometry, false, true, true);
}

static inline void Gc4AddNormTensors(CudaStageTensors *t, const char *pfx, uint32_t dim, Gc4Norm *n)
{
	char nm[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(nm, sizeof(nm), "%s.weight", pfx);
	CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)dim * sizeof(uint16_t), (const void **)&n->w, 0u);
	snprintf(nm, sizeof(nm), "%s.gate_up", pfx);
	CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)GC4_NORM_RANK * dim * sizeof(uint16_t), (const void **)&n->gu, 0u);
	snprintf(nm, sizeof(nm), "%s.gate_down", pfx);
	CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)dim * GC4_NORM_RANK * sizeof(uint16_t), (const void **)&n->gd, 0u);
}

static inline void Gc4AddLinearTensor(const Gc4State *s, CudaStageTensors *t, const char *name, uint64_t rows, uint32_t cols, Gc4Weight *w, uint32_t check_rows)
{
	if ( s->is_fp8 != 0u ) CudaStageTensorsAddFp8Block(t, name, rows, cols, GC4_FP8_BLOCK, &w->weight, &w->scale, check_rows);
	else { w->scale = 0; CudaStageTensorsAdd(t, name, "bf16", rows * cols * sizeof(uint16_t), &w->weight, check_rows); }
}

static inline void Gc4AddExpertTensor(const Gc4State *s, CudaStageTensors *t, const char *name, uint64_t rows, uint32_t cols, Gc4Weight *w)
{
	const uint32_t c = s->expert_codec;
	if ( c == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ) {
		CudaStageTensorsAdd(t, name, "nvfp4_e2m1", SparkWeightCodecPayloadBytes(c, (uint64_t)s->local_experts * rows, cols), &w->weight, 0u);
		CudaStageTensorsAddScaled(t, name, ".scale", "ue4m3_f32_global", SparkWeightCodecScaleBytes(c, s->local_experts, rows, cols), &w->scale, 0u);
	} else if ( c == SPARK_WEIGHT_CODEC_FP8_E4M3 ) CudaStageTensorsAddFp8Block(t, name, (uint64_t)s->local_experts * rows, cols, GC4_FP8_BLOCK, &w->weight, &w->scale, 0u);
	else { w->scale = 0; CudaStageTensorsAdd(t, name, "bf16", (uint64_t)s->local_experts * rows * cols * sizeof(uint16_t), &w->weight, 0u); }
}

static inline SparkStatus Gc4GlobalTensors(void *model, CudaStageTensors *t)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	CudaStageTensorsAdd(t, "yarn_inv_freq", "f32", (uint64_t)(GC4_QK_ROPE / 2u) * sizeof(float), (const void **)&s->inv_freq, 0u);
	Gc4AddNormTensors(t, "final_norm", v->hidden, &s->final_norm);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4LayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	Gc4Layer *L = &s->layers[index];
	const uint64_t H = v->hidden, b2 = sizeof(uint16_t);
	Gc4AddNormTensors(t, "input_norm", v->hidden, &L->in_norm);
	Gc4AddNormTensors(t, "post_attn_norm", v->hidden, &L->post_attn_norm);
	Gc4AddNormTensors(t, "pre_mlp_norm", v->hidden, &L->pre_mlp_norm);
	Gc4AddNormTensors(t, "post_mlp_norm", v->hidden, &L->post_mlp_norm);
	if ( SparkGigaChat4IsFullAttn(index) != 0u )
	{
		Gc4AddLinearTensor(s, t, "attn_q_a", GC4_Q_LORA, v->hidden, &L->q_a, 0u);
		Gc4AddNormTensors(t, "attn_q_a_norm", GC4_Q_LORA, &L->q_a_norm);
		Gc4AddLinearTensor(s, t, "attn_q_b", (uint64_t)s->local_heads * GC4_QK_DIM, GC4_Q_LORA, &L->q_b, 0u);
		Gc4AddLinearTensor(s, t, "attn_kv_a", GC4_SLOT, v->hidden, &L->kv_a, 0u);
		Gc4AddNormTensors(t, "attn_kv_a_norm", GC4_KV_LORA, &L->kv_a_norm);
		CudaStageTensorsAdd(t, "attn_uk", "bf16", (uint64_t)s->local_heads * GC4_KV_LORA * GC4_QK_NOPE * b2, (const void **)&L->uk, 0u);
		CudaStageTensorsAdd(t, "attn_uv", "bf16", (uint64_t)s->local_heads * GC4_V_DIM * GC4_KV_LORA * b2, (const void **)&L->uv, 0u);
		CudaStageTensorsAdd(t, "attn_gate", "bf16", (uint64_t)s->local_heads * GC4_V_DIM * H * b2, (const void **)&L->o_gate, 0u);
		Gc4AddLinearTensor(s, t, "attn_out", H, s->local_heads * GC4_V_DIM, &L->o_proj, 0u);
		Gc4AddLinearTensor(s, t, "index_q", GC4_IDX_WIDTH, GC4_Q_LORA, &L->idx_q, 0u);
		CudaStageTensorsAdd(t, "index_k", "bf16", (uint64_t)GC4_IDX_DIM * H * b2, (const void **)&L->idx_k, 0u);
		CudaStageTensorsAdd(t, "index_k_norm", "bf16", (uint64_t)GC4_IDX_DIM * b2, (const void **)&L->idx_k_norm, 0u);
		CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)GC4_IDX_HEADS * H * b2, (const void **)&L->idx_weights, 0u);
	}
	else
	{
		Gc4AddLinearTensor(s, t, "gdn_qkvz", (uint64_t)(s->gdn_channels + s->gdn_v), v->hidden, &L->gdn_qkvz, 0u);
		CudaStageTensorsAdd(t, "gdn_ba", "bf16", (uint64_t)2u * s->gdn_heads * H * b2, (const void **)&L->gdn_ba, 0u);
		CudaStageTensorsAdd(t, "gdn_conv", "bf16", (uint64_t)s->gdn_channels * GC4_GDN_CONV * b2, (const void **)&L->gdn_conv, 0u);
		CudaStageTensorsAdd(t, "gdn_a_log", "f32", (uint64_t)s->gdn_heads * sizeof(float), (const void **)&L->gdn_a_log, 0u);
		CudaStageTensorsAdd(t, "gdn_dt_bias", "f32", (uint64_t)s->gdn_heads * sizeof(float), (const void **)&L->gdn_dt_bias, 0u);
		CudaStageTensorsAdd(t, "gdn_norm", "bf16", (uint64_t)GC4_GDN_V_DIM * b2, (const void **)&L->gdn_norm, 0u);
		Gc4AddLinearTensor(s, t, "gdn_out", H, s->gdn_v, &L->gdn_out, 0u);
	}
	if ( index < v->dense_layers )
	{
		CudaStageTensorsAdd(t, "ffn_gate_up", "bf16", (uint64_t)2u * s->dense_rows * H * b2, (const void **)&L->ffn_gate_up, 0u);
		CudaStageTensorsAdd(t, "ffn_down", "bf16", H * s->dense_rows * b2, (const void **)&L->ffn_down, 0u);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)v->experts * H * b2, (const void **)&L->router, 0u);
		CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)v->experts * sizeof(float), (const void **)&L->router_bias, 0u);
		CudaStageTensorsAdd(t, "shared_gate_up", "bf16", (uint64_t)2u * s->shared_rows * H * b2, (const void **)&L->shared_gu, 0u);
		CudaStageTensorsAdd(t, "shared_down", "bf16", H * s->shared_rows * b2, (const void **)&L->shared_down, 0u);
		Gc4AddExpertTensor(s, t, "moe_w1", v->moe_inter, v->hidden, &L->moe_w1);
		Gc4AddExpertTensor(s, t, "moe_w3", v->moe_inter, v->hidden, &L->moe_w3);
		Gc4AddExpertTensor(s, t, "moe_w2", v->hidden, v->moe_inter, &L->moe_w2);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Gc4BindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus Gc4Arrange(void *model)
{
	Gc4State *s = (Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	uint32_t fn = 0u, gn = 0u;
	for ( uint32_t i = 0u; i < v->layers; ++i )
	{
		Gc4Layer *L = &s->layers[i];
		L->is_full = SparkGigaChat4IsFullAttn(i);
		L->full_slot = L->is_full != 0u ? fn++ : 0u;
		L->gdn_slot = L->is_full == 0u ? gn++ : 0u;
		s->tap_output[i] = -1;
	}
	if ( fn != v->full_layers || gn != v->gdn_layers ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t Gc4RecurrentParts(const void *model, CudaStageRecurrent *parts)
{
	const Gc4State *s = (const Gc4State *)model;
	const Gc4Variant *v = Gc4Var(s);
	parts[0] = (CudaStageRecurrent){ s->gdn_state, s->gdn_state_bytes, v->gdn_layers };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->gdn_window, s->gdn_window_bytes, v->gdn_layers };
	return 2u;
}

static inline uint32_t Gc4ReportFields(const void *model, CudaStageReportField *fields)
{
	const Gc4State *s = (const Gc4State *)model;
	const CudaStageState *st = Gc4BaseC(s);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "is_fp8", s->is_fp8 }, { "expert_first", s->expert_first }, { "partial_stride", s->partial_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void Gc4LaneSharedCopy(void *to_void, const void *from_void)
{
	Gc4State *to = (Gc4State *)to_void;
	const Gc4State *from = (const Gc4State *)from_void;
	to->gdn_state = from->gdn_state;
	to->gdn_window = from->gdn_window;
	to->tap_slab = from->tap_slab;
	to->tap_stride = from->tap_stride;
	memcpy(to->tap_output, from->tap_output, sizeof(to->tap_output));
	Gc4Base(to)->kv_error = Gc4BaseC(from)->kv_error;
}
