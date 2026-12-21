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
#include "sparkpipe/spark_ernie55_model.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/hc.h"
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
#include "skl2_ernie55_embedded.h"

#define E55_TP ERNIE55_FLASH_TP_DEGREE
#define E55_HIDDEN SPARK_ERNIE55_MODEL_HIDDEN
#define E55_LAYERS SPARK_ERNIE55_MODEL_LAYERS
#define E55_HCA_LAYERS SPARK_ERNIE55_MODEL_HCA_LAYERS
#define E55_DSA_LAYERS SPARK_ERNIE55_MODEL_DSA_LAYERS
#define E55_VOCAB SPARK_ERNIE55_MODEL_VOCAB
#define E55_HEADS SPARK_ERNIE55_MODEL_HEADS
#define E55_LOCAL_HEADS (E55_HEADS / E55_TP)
#define E55_Q_LORA SPARK_ERNIE55_MODEL_Q_LORA
#define E55_KV_LORA SPARK_ERNIE55_MODEL_KV_LORA
#define E55_HCA_DIM SPARK_ERNIE55_MODEL_HCA_HEAD_DIM
#define E55_HCA_NOPE SPARK_ERNIE55_MODEL_HCA_QK_NOPE
#define E55_ROPE SPARK_ERNIE55_MODEL_HCA_QK_ROPE
#define E55_O_GROUPS SPARK_ERNIE55_MODEL_O_GROUPS
#define E55_O_LORA SPARK_ERNIE55_MODEL_O_LORA
#define E55_O_SLICE (E55_O_LORA / 2u)
#define E55_VHA_RANK SPARK_ERNIE55_MODEL_VHA_RANK
#define E55_SWA SPARK_ERNIE55_MODEL_SLIDING_WINDOW
#define E55_SLOT SPARK_ERNIE55_MODEL_SLOT
#define E55_MLA_NOPE SPARK_ERNIE55_MODEL_MLA_QK_NOPE
#define E55_MLA_QK SPARK_ERNIE55_MODEL_MLA_QK_DIM
#define E55_MLA_V SPARK_ERNIE55_MODEL_MLA_V_DIM
#define E55_IDX_HEADS SPARK_ERNIE55_MODEL_INDEX_HEADS
#define E55_IDX_DIM SPARK_ERNIE55_MODEL_INDEX_DIM
#define E55_IDX_WIDTH SPARK_ERNIE55_MODEL_INDEX_WIDTH
#define E55_IDX_TOPK SPARK_ERNIE55_MODEL_INDEX_TOPK
#define E55_IDX_MERGED SPARK_ERNIE55_MODEL_INDEX_MERGED
#define E55_FI_TOPK SPARK_ERNIE55_MODEL_FLASHINDEXER_TOPK
#define E55_DENSE_INTER SPARK_ERNIE55_MODEL_DENSE_INTER
#define E55_MOE_LATENT SPARK_ERNIE55_MODEL_MOE_LATENT
#define E55_MOE_INTER SPARK_ERNIE55_MODEL_MOE_INTER
#define E55_SHARED_INTER SPARK_ERNIE55_MODEL_SHARED_INTER
#define E55_EXPERTS SPARK_ERNIE55_MODEL_EXPERTS
#define E55_LOCAL_EXPERTS (E55_EXPERTS / E55_TP)
#define E55_TOP_K SPARK_ERNIE55_MODEL_TOP_K
#define E55_HC_MULT SPARK_ERNIE55_MODEL_HC_MULT
#define E55_HC_MIX SPARK_ERNIE55_MODEL_HC_MIX
#define E55_HC_FLAT SPARK_ERNIE55_MODEL_HC_FLAT
#define E55_HC_ITERS SPARK_ERNIE55_MODEL_HC_SINKHORN_ITERS
#define E55_PAGE_SLOTS SPARK_ERNIE55_MODEL_PAGE_SLOTS
#define E55_KV_SLOT_BYTES SPARK_ERNIE55_MODEL_KV_SLOT_BYTES
#define E55_KV_PAGE_BYTES (E55_KV_SLOT_BYTES * E55_PAGE_SLOTS)
#define E55_INDEX_SLOT_BYTES SPARK_ERNIE55_MODEL_INDEX_SLOT_BYTES
#define E55_INDEX_PAGE_BYTES (E55_INDEX_SLOT_BYTES * E55_PAGE_SLOTS)
#define E55_REC_LAYER_BYTES ((uint64_t)E55_SWA * E55_HCA_DIM * sizeof(uint16_t) + 3u * E55_HCA_DIM * sizeof(float))
#define E55_REC_SLOT_BYTES ((uint64_t)E55_HCA_LAYERS * E55_REC_LAYER_BYTES)
#define E55_VERIFY_ROWS 256u
#define E55_FP8_BLOCK 128u
#define E55_SELECT_CHUNK 256u
#define E55_THREADS 256u
#define E55_EPS SPARK_ERNIE55_MODEL_RMS_EPS
#define E55_HC_EPS SPARK_ERNIE55_MODEL_HC_EPS
#define E55_SITU_BETA SPARK_ERNIE55_MODEL_SITU_BETA
#define E55_SITU_LIN SPARK_ERNIE55_MODEL_SITU_LINEAR_BETA
#define E55_HCA_SCALE 0.04419417382415922f
#define E55_MLA_SCALE 0.0625f
#define E55_IDX_WSCALE 0.011048543456039806f
#define E55_TAG "sparkpipe_ernie55"
#define E55_REPORT_TAG "ERNIE55-STATE"

typedef struct E55Fp8 { const void *weight, *scale; } E55Fp8;
typedef struct E55Exp { const uint8_t *weight; const void *scale; } E55Exp;
typedef struct E55Hc { const float *fn, *base, *scale; } E55Hc;

typedef struct E55Layer
{
	const uint16_t *input_norm, *post_norm, *q_a_norm, *kv_norm, *vha_u, *vha_v;
	const uint16_t *comp_wkv, *comp_wgate, *comp_norm;
	const uint16_t *dsa_kv_a, *uk, *uv, *idx_k, *idx_weights, *fi_gate;
	const uint16_t *router, *latent_norm;
	const float *comp_ape, *attn_sink, *idx_k_norm, *idx_k_bias, *fi_bias;
	const float *router_bias, *router_scale;
	E55Hc attn_hc, ffn_hc;
	E55Fp8 q_a, q_b, hca_kv_a, wo_a, o_gate, wo_b, idx_q;
	E55Fp8 ffn_gate_up, ffn_down, fc1_latent, fc2_latent, shared_gate_up, shared_down;
	E55Exp moe_w1, moe_w3, moe_w2;
	uint32_t is_dsa, hca_slot, dsa_slot;
} E55Layer;

typedef struct E55State
{
	CudaStagePackStateC pack;
	uint32_t expert_codec, has_flashindexer, dense_rows, shared_rows, latent_rows, expert_first;
	uint32_t context_capacity, local_capacity, bitmap_words, indexing_units_max;
	uint64_t partial_stride, tap_stride;
	const float *hca_inv_freq, *dsa_inv_freq, *hc_head_fn, *hc_head_base, *hc_head_scale;
	const float *multimax_ranges, *multimax_ts;
	E55Layer layers[E55_LAYERS];
	int16_t tap_output[E55_LAYERS];
	uint8_t *hca_rec;
	uint16_t *tap_slab, *streams, *collapsed, *normed, *partial, *q_c, *q, *query, *kv, *gathered, *latent, *value, *o_gate, *woa_part, *woa_all, *woa_gated;
	uint16_t *idx_q, *idx_k, *gate_up, *inter, *moe_latent, *latent_part, *latent_slice, *expert_act, *expert_out, *shared_gu, *shared_act, *shared_out;
	uint16_t *replay_kv;
	float *hc_partials, *hc_pre, *hc_post, *hc_comb, *vha_z, *c_kv_f32, *c_score_f32, *replay_c_kv, *replay_c_score;
	float *send, *received, *idx_weights, *fi_scores, *idx_scores, *router_logits_f32, *route_weight, *packed_weight;
	uint32_t *idx_positions, *idx_bitmaps, *selected, *merged_sel, *split_positions, *split_offsets, *gather_seq, *gather_offset, *gather_context;
	uint32_t *route_expert, *route_global, *packed_expert, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView kv_views[E55_LAYERS], idx_views[E55_DSA_LAYERS];
} E55State;

typedef struct E55Frame { const SparkStageRunnerStep *step; SparkGpuStream stream; } E55Frame;

static inline CudaStageState *E55Base(E55State *s) { return &s->pack.base; }
static inline const CudaStageState *E55BaseC(const E55State *s) { return &s->pack.base; }
static inline uint32_t E55RowExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline int32_t E55Fp8Linear(const E55Fp8 *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = E55RowExact(step);
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= 2048u)));
	const LmScaleTensor sc = LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_dim, in_dim, 1u, E55_FP8_BLOCK);
	return LmLinearDispatchC(LM_FMT_FP8, w->weight, sc, src, dst, 0, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline int32_t E55Bf16Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = E55RowExact(step);
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (dst_f32 == 0 && rows > 8u && out_dim >= 4096u)));
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline SparkStatus E55HcPre(E55State *s, const E55Hc *hc, const uint16_t *norm_w, uint32_t rows, SparkGpuStream stream)
{
	if ( Ernie55Skl2_hc_sinkhorn_partial_4_256(8u, (rows + 15u) / 16u, 1u, 0u, 1u, stream, s->streams, hc->fn, s->hc_partials, E55_HIDDEN, rows) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_e55_hc_sinkhorn_row_4_32(rows, 1u, 1u, 0u, 1u, stream, s->hc_partials, hc->scale, hc->base, s->hc_pre, s->hc_post, s->hc_comb, E55_HIDDEN, E55_EPS, E55_HC_ITERS, E55_HC_EPS) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_hc_collapse_4_256(LmVecBlocksC(E55_HIDDEN, E55_THREADS), rows, 1u, 0u, 1u, stream, s->streams, s->hc_pre, s->collapsed, E55_HIDDEN) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->collapsed, norm_w, s->normed, E55_HIDDEN, E55_HIDDEN, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55HcPost(E55State *s, const uint16_t *sublayer, uint32_t rows, SparkGpuStream stream)
{
	if ( Ernie55Skl2_draft_ds41_hc_post_256((E55_HIDDEN + E55_THREADS - 1u) / E55_THREADS, rows, 1u, 0u, 1u, stream, sublayer, s->streams, s->hc_post, s->hc_comb, s->streams, E55_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55RunVha(E55State *s, const E55Layer *L, uint16_t *o_buf, uint32_t rows, uint32_t head_dim, uint32_t nope_dim, uint32_t mode,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const CudaStageState *base = E55BaseC(s);
	const uint32_t deg = base->tp_degree, units_per_row = 2u * E55_VHA_RANK * head_dim / E55_HIDDEN;
	if ( mode == 1u && step->positions == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t first = 0u; first < rows; first += E55_SELECT_CHUNK )
	{
		const uint32_t chunk = rows - first < E55_SELECT_CHUNK ? rows - first : E55_SELECT_CHUNK;
		uint16_t *o_ptr = o_buf + (uint64_t)first * E55_LOCAL_HEADS * head_dim;
		const uint16_t *g_ptr = mode == 2u ? s->o_gate + (uint64_t)first * E55_LOCAL_HEADS * head_dim : s->o_gate;
		const uint32_t *pos_ptr = step->positions != 0 ? step->positions + first : 0;
		const float *z_src = deg > 1u ? (const float *)s->gathered : s->vha_z;
		SparkStatus status;
		if ( Ernie55Skl2_e55_vha_u_proj_256(E55_VHA_RANK, chunk, 1u, 0u, 1u, stream, o_ptr, L->vha_u, s->vha_z, chunk, E55_LOCAL_HEADS, head_dim, E55_VHA_RANK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( deg > 1u && (status = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, chunk * units_per_row, 0u, s->vha_z, s->gathered)) != SPARK_STATUS_OK )
			return status;
		if ( Ernie55Skl2_e55_vha_v_post_256(E55_LOCAL_HEADS, chunk, 1u, 0u, 1u, stream, o_ptr, L->vha_v, z_src, g_ptr, s->hca_inv_freq, pos_ptr, chunk, E55_LOCAL_HEADS, head_dim, E55_VHA_RANK, nope_dim, mode, deg) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55HcaAttention(E55State *s, const E55Frame *f, const E55Layer *L, uint32_t layer_idx)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree;
	const uint64_t unit_bytes = (uint64_t)E55_HIDDEN * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * E55_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(E55_HCA_DIM) + record_unit - 1u) / record_unit * record_unit;
	const uint64_t layer_off = (uint64_t)L->hca_slot * E55_REC_LAYER_BYTES;
	const LmKvShardView *kv_view = &s->kv_views[layer_idx];
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > s->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( E55Fp8Linear(&L->q_a, s->normed, s->q_c, rows, E55_HIDDEN, E55_Q_LORA, step, stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->q_c, L->q_a_norm, s->q_c, E55_Q_LORA, E55_Q_LORA, E55_EPS) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->q_b, s->q_c, s->q, rows, E55_Q_LORA, E55_LOCAL_HEADS * E55_HCA_DIM, step, stream) != LM_LAUNCH_OK ||
		E55Fp8Linear(&L->o_gate, s->q_c, s->o_gate, rows, E55_Q_LORA, E55_O_SLICE, step, stream) != LM_LAUNCH_OK ||
		E55Fp8Linear(&L->hca_kv_a, s->normed, s->kv, rows, E55_HIDDEN, E55_HCA_DIM, step, stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->kv, L->kv_norm, s->kv, E55_HCA_DIM, E55_HCA_DIM, E55_EPS) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_e55_hca_q_kv_rope_256(rows, 1u, 1u, 0u, 1u, stream, s->q, s->kv, s->hca_inv_freq, step->positions, rows, E55_LOCAL_HEADS, E55_HCA_DIM, E55_HCA_NOPE) != SPARK_GPU_SUCCESS ||
		E55Bf16Linear(L->comp_wkv, s->normed, 0, s->c_kv_f32, rows, E55_HIDDEN, E55_HCA_DIM, step, stream) != LM_LAUNCH_OK ||
		E55Bf16Linear(L->comp_wgate, s->normed, 0, s->c_score_f32, rows, E55_HIDDEN, E55_HCA_DIM, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( step->commit == 0u )
	{
		const uint64_t r_off = (uint64_t)L->hca_slot * E55_VERIFY_ROWS * E55_HCA_DIM;
		if ( rows > E55_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if ( SparkGpuMemcpyAsync(s->replay_kv + r_off, s->kv, (uint64_t)rows * E55_HCA_DIM * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->replay_c_kv + r_off, s->c_kv_f32, (uint64_t)rows * E55_HCA_DIM * sizeof(float), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->replay_c_score + r_off, s->c_score_f32, (uint64_t)rows * E55_HCA_DIM * sizeof(float), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Ernie55Skl2_e55_hca_ring_compress_256(step->sequences, 1u, 1u, 0u, 1u, stream, s->kv, s->c_kv_f32, s->c_score_f32, L->comp_ape, L->comp_norm, s->hca_inv_freq,
			step->positions, step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, 0, s->hca_rec, kv_view,
			E55_REC_SLOT_BYTES, layer_off, step->sequences, step->commit != 0u ? 1u : 0u, 0u, E55_PAGE_SLOTS, E55_KV_SLOT_BYTES, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, E55_LOCAL_HEADS * E55_HCA_DIM, s->q, s->gathered)) != SPARK_STATUS_OK )
		return status;
	if ( Ernie55Skl2_e55_hca_attend_shard_256(rows, E55_HEADS, 1u, 0u, 1u, stream, s->gathered, s->kv, s->hca_rec, L->attn_sink, kv_view, step->positions, step->sequence_of_row,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, s->send, partial_stride, E55_REC_SLOT_BYTES, layer_off,
			rows, step->sequences, E55_LOCAL_HEADS, degree, base->tp_rank, E55_PAGE_SLOTS, E55_KV_SLOT_BYTES, E55_HCA_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, s->send, s->received)) != SPARK_STATUS_OK )
		return status;
	if ( LmLatentShardMergeLaunchC(E55_HCA_DIM, s->received, partial_stride, degree, E55_LOCAL_HEADS, s->latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = E55RunVha(s, L, s->latent, rows, E55_HCA_DIM, E55_HCA_NOPE, 1u, step, stream)) != SPARK_STATUS_OK )
		return status;
	if ( E55Fp8Linear(&L->wo_a, s->latent, s->woa_part, rows, E55_LOCAL_HEADS * E55_HCA_DIM, E55_O_LORA, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, E55_O_LORA, s->woa_part, s->woa_all)) != SPARK_STATUS_OK )
		return status;
	if ( Ernie55Skl2_e55_hca_woa_gate_256(rows, 1u, 1u, 0u, 1u, stream, s->woa_all, s->o_gate, s->woa_gated, rows, base->tp_rank, E55_O_SLICE, E55_O_LORA) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->wo_b, s->woa_gated, s->partial, rows, E55_O_SLICE, E55_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55MergeChunked(E55State *s, SparkKvShard shard, const void *cands, uint64_t rank_stride, uint32_t keep,
	const SparkStageRunnerStep *step, const uint32_t *idx_pos, uint32_t row_off, uint32_t row_cnt, uint32_t *dst_sel, SparkGpuStream stream)
{
	for ( uint32_t first = 0u; first < row_cnt; first += E55_SELECT_CHUNK )
	{
		const uint32_t count = row_cnt - first < E55_SELECT_CHUNK ? row_cnt - first : E55_SELECT_CHUNK;
		if ( LmIndexSelectMergeLaunchC((const uint8_t *)cands + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES, rank_stride, shard, keep,
				step->sequence_of_row + row_off + first, step->context_length, idx_pos + row_off + first, E55_IDX_TOPK, E55_IDX_TOPK, count,
				s->bitmap_words, s->idx_bitmaps, dst_sel + (uint64_t)first * E55_IDX_TOPK, E55Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55RunIndexerProj(E55State *s, const E55Layer *L, const SparkStageRunnerStep *step, SparkGpuStream stream, bool host_dense)
{
	const uint32_t rows = step->rows;
	if ( E55Bf16Linear(L->idx_k, s->normed, s->idx_k, 0, rows, E55_HIDDEN, E55_IDX_DIM, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( host_dense ) return SPARK_STATUS_OK;
	if ( E55Fp8Linear(&L->idx_q, s->q_c, s->idx_q, rows, E55_Q_LORA, E55_IDX_WIDTH, step, stream) != LM_LAUNCH_OK ||
		E55Bf16Linear(L->idx_weights, s->normed, 0, s->idx_weights, rows, E55_HIDDEN, E55_IDX_HEADS, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->has_flashindexer != 0u )
	{
		if ( E55Bf16Linear(L->fi_gate, s->normed, 0, s->fi_scores, rows, E55_HIDDEN, E55_IDX_HEADS, step, stream) != LM_LAUNCH_OK ||
			Ernie55Skl2_e55_flashindexer_select_128(rows, 1u, 1u, 0u, 1u, stream, s->fi_scores, L->fi_bias, s->idx_weights, rows, E55_IDX_HEADS, E55_FI_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DsaAttention(E55State *s, const E55Frame *f, const E55Layer *L, uint32_t layer_idx)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = E55RowExact(step);
	const bool prefill = CudaStagePrefillUnified(step);
	const bool host_dense = step->gather_context != 0u && step->gather_context <= E55_IDX_MERGED, run_idx = !host_dense;
	const uint64_t unit_bytes = (uint64_t)E55_HIDDEN * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * E55_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(E55_KV_LORA) + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *kv_view = &s->kv_views[layer_idx], *iv = &s->idx_views[L->dsa_slot];
	const uint32_t *store_pos = step->positions;
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > s->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( E55Fp8Linear(&L->q_a, s->normed, s->q_c, rows, E55_HIDDEN, E55_Q_LORA, step, stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->q_c, L->q_a_norm, s->q_c, E55_Q_LORA, E55_Q_LORA, E55_EPS) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->q_b, s->q_c, s->q, rows, E55_Q_LORA, E55_LOCAL_HEADS * E55_MLA_QK, step, stream) != LM_LAUNCH_OK ||
		E55Fp8Linear(&L->o_gate, s->q_c, s->o_gate, rows, E55_Q_LORA, E55_LOCAL_HEADS * E55_MLA_V, step, stream) != LM_LAUNCH_OK ||
		E55Bf16Linear(L->dsa_kv_a, s->normed, s->kv, 0, rows, E55_HIDDEN, E55_SLOT, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Ernie55Skl2_m4_kv_prep_store_256(rows, 1u, 1u, 0u, 1u, stream, s->kv, L->kv_norm, s->dsa_inv_freq, step->positions, store_pos, step->sequence_of_row, kv_view, 0u, E55_SLOT, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( (status = E55RunIndexerProj(s, L, step, stream, host_dense)) != SPARK_STATUS_OK ) return status;
	if ( Ernie55Skl2_e55_dsa_idx_prep_wht_128(host_dense ? rows : E55_IDX_HEADS + 1u, host_dense ? 1u : rows, 1u, 0u, 1u, stream,
			s->idx_q, s->idx_k, L->idx_k_norm, L->idx_k_bias, s->idx_weights, s->dsa_inv_freq, step->positions, store_pos,
			step->sequence_of_row, iv, (uint32_t)(host_dense ? 1u : 0u), E55_IDX_HEADS, E55_IDX_WSCALE, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows == 1u && !prefill )
	{
		if ( Ernie55Skl2_glm52_kv_b_key_rope_b1_32(E55_KV_LORA / 16u, E55_LOCAL_HEADS, 1u, 0u, 1u, stream, s->q, L->uk, step->positions, s->dsa_inv_freq, s->query, E55_MLA_NOPE, E55_KV_LORA, E55_MLA_QK, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmPerHeadProjectChainLaunchC(E55_MLA_NOPE, E55_KV_LORA, E55_MLA_QK, 0u, E55_SLOT, s->q, L->uk, s->query, E55_LOCAL_HEADS, rows, stream, exact, prefill ? 1u : 0u) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_glm52_prefill_extract_rope_256((rows + 1u) / 2u, 1u, 1u, 0u, 1u, stream, s->q, s->query, step->positions, s->dsa_inv_freq, rows, E55_MLA_QK, E55_MLA_NOPE, E55_SLOT, E55_KV_LORA, 0.0f, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t gather_ctx = step->gather_context != 0u && step->gather_context <= s->context_capacity ? step->gather_context : 0u;
	uint64_t query_stride = (uint64_t)rows * E55_LOCAL_HEADS * E55_SLOT;
	if ( run_idx )
	{
		const uint32_t ctx = gather_ctx != 0u ? gather_ctx : s->context_capacity;
		const uint32_t local_keys = SparkKvShardGatherKeys(iv->shard, ctx);
		const uint32_t score_stride = local_keys > 0u && local_keys <= s->local_capacity ? local_keys : s->local_capacity;
		const uint32_t keep = score_stride < E55_IDX_TOPK ? score_stride : E55_IDX_TOPK;
		const uint64_t cand_offset = query_stride * sizeof(uint16_t);
		const uint32_t gather_units = (uint32_t)((cand_offset + (uint64_t)rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
		if ( Ernie55Skl2_e55_sub_clamp_u32_256((rows + E55_THREADS - 1u) / E55_THREADS, 1u, 1u, 0u, 1u, stream, step->positions, s->idx_positions, rows, E55_SWA) != SPARK_GPU_SUCCESS ||
			LmWeightedSparseScoreLaunchC(E55_PAGE_SLOTS, E55_INDEX_SLOT_BYTES, E55_IDX_HEADS, E55_IDX_DIM, 0u, 1u, 0, *iv, s->idx_q, s->idx_weights, step->sequence_of_row, step->context_length, s->idx_positions, rows, score_stride, 1.0f, s->idx_scores, stream, 0, 0, E55_IDX_TOPK) != SPARK_GPU_SUCCESS ||
			LmIndexSelectLocalLaunchC(iv->shard, s->idx_scores, score_stride, step->sequence_of_row, step->context_length, s->idx_positions, keep, E55_IDX_TOPK, rows, (uint8_t *)s->query + cand_offset, E55Base(s)->kv_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gather_units, 0u, s->query, s->gathered)) != SPARK_STATUS_OK ) return status;
		query_stride = (uint64_t)gather_units * E55_HIDDEN;
		if ( (status = E55MergeChunked(s, iv->shard, (const uint8_t *)s->gathered + cand_offset, (uint64_t)gather_units * (unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES), keep, step, s->idx_positions, 0u, rows, s->selected, stream)) != SPARK_STATUS_OK ) return status;
		if ( Ernie55Skl2_e55_dsa_merge_swa_topk_256(rows, 1u, 1u, 0u, 1u, stream, s->selected, step->positions, s->merged_sel, rows, E55_IDX_TOPK, E55_SWA, E55_IDX_MERGED) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, iv->shard.degree, iv->shard.rank, iv->shard.grain, s->merged_sel, step->sequence_of_row, step->context_length, step->positions, E55_IDX_MERGED, s->split_positions, s->split_offsets) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, E55_LOCAL_HEADS * E55_SLOT, s->query, s->gathered)) != SPARK_STATUS_OK ) return status;
	if ( LmLatentShardAttendHeadsLaunchC(E55_PAGE_SLOTS, E55_KV_PAGE_BYTES, E55_KV_SLOT_BYTES, E55_KV_LORA, E55_ROPE, LmKvShardToAnyView(*kv_view), s->gathered, query_stride, E55_LOCAL_HEADS, E55_HEADS, step->sequence_of_row, step->context_length, step->positions, host_dense ? 0 : s->merged_sel, E55_IDX_MERGED, E55_IDX_MERGED, E55_MLA_SCALE, s->send, partial_stride, E55_LOCAL_HEADS, 1u, rows, stream, host_dense ? 0 : s->split_positions, host_dense ? 0 : s->split_offsets, 4u, 0, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, s->send, s->received)) != SPARK_STATUS_OK ) return status;
	if ( LmLatentShardMergeLaunchC(E55_KV_LORA, s->received, partial_stride, degree, E55_LOCAL_HEADS, s->latent, rows, stream, L->attn_sink) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkGpuError uv_err = SPARK_GPU_SUCCESS;
	if ( rows == 1u && !prefill )
		uv_err = Ernie55Skl2_glm52_kv_b_value_b1_gate_32(E55_MLA_V / 16u, E55_LOCAL_HEADS, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, E55_KV_LORA, E55_MLA_V, E55_MLA_V, 0u, 0u);
	else if ( exact == 0u )
		uv_err = Ernie55Skl2_glm52_kv_b_value_mma_gate_128(E55_MLA_V / LM_PROJECT_MMA_OUTPUTS, E55_LOCAL_HEADS, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, stream, s->latent, L->uv, 0, s->value, E55_LOCAL_HEADS, rows, E55_KV_LORA, E55_MLA_V, E55_MLA_V, 0u, 0u);
	else
		uv_err = LmPerHeadProjectChainLaunchC(E55_KV_LORA, E55_MLA_V, E55_KV_LORA, 0u, E55_MLA_V, s->latent, L->uv, s->value, E55_LOCAL_HEADS, rows, stream, exact, prefill ? 1u : 0u);
	if ( uv_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = E55RunVha(s, L, s->value, rows, E55_MLA_V, 0u, 2u, step, stream)) != SPARK_STATUS_OK ) return status;
	if ( E55Fp8Linear(&L->wo_b, s->value, s->partial, rows, E55_LOCAL_HEADS * E55_MLA_V, E55_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55DenseFfn(E55State *s, const E55Frame *f, const E55Layer *L)
{
	if ( E55Fp8Linear(&L->ffn_gate_up, s->normed, s->gate_up, f->step->rows, E55_HIDDEN, 2u * s->dense_rows, f->step, f->stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_e55_situ_mul_256(f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->gate_up, s->inter, f->step->rows, s->dense_rows, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->ffn_down, s->inter, s->partial, f->step->rows, s->dense_rows, E55_HIDDEN, f->step, f->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55MoeFfn(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const CudaStageState *base = E55BaseC(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, routes = rows * E55_TOP_K, sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, E55_TOP_K, E55_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (E55_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (E55_MOE_LATENT + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	SparkStatus status;
	if ( E55Bf16Linear(L->router, s->normed, 0, s->router_logits_f32, rows, E55_HIDDEN, 2u * E55_EXPERTS, step, stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_e55_moe_split_route_256(rows, 1u, 1u, 0u, 1u, stream, s->router_logits_f32, L->router_bias, L->router_scale, s->route_expert, s->route_weight, s->route_global, rows, E55_EXPERTS, E55_TOP_K, s->expert_first, E55_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, s->route_weight, routes, E55_TOP_K, E55_LOCAL_EXPERTS + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->fc1_latent, s->normed, s->moe_latent, rows, E55_HIDDEN, E55_MOE_LATENT, step, stream) != LM_LAUNCH_OK ||
		E55Fp8Linear(&L->shared_gate_up, s->normed, s->shared_gu, rows, E55_HIDDEN, 2u * s->shared_rows, step, stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_e55_situ_mul_256(rows, 1u, 1u, 0u, 1u, stream, s->shared_gu, s->shared_act, rows, s->shared_rows, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->shared_down, s->shared_act, s->shared_out, rows, s->shared_rows, E55_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->expert_codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
	{
		if ( Ernie55Skl2_e55_moe_mxfp4_w1w3_situ_128(sms * 4u, 1u, 1u, 0u, 1u, stream, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, s->moe_latent, s->route_source_token, s->group_row_offset, s->expert_act, E55_LOCAL_EXPERTS, E55_MOE_LATENT, E55_MOE_INTER, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_mimo_moe_fast_w2_128(sms * 4u, 1u, 1u, 0u, 1u, stream, L->moe_w2.weight, L->moe_w2.scale, s->expert_act, s->group_row_offset, s->expert_out, E55_MOE_INTER, E55_MOE_LATENT, E55_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( Ernie55Skl2_e55_moe_fp8_b128_w1w3_situ_128(sms * 4u, 1u, 1u, 0u, 1u, stream, L->moe_w1.weight, L->moe_w1.scale, L->moe_w3.weight, L->moe_w3.scale, s->moe_latent, s->route_source_token, s->group_row_offset, s->expert_act, E55_LOCAL_EXPERTS, E55_MOE_LATENT, E55_MOE_INTER, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_moe_fp8_b128_w2_128(sms * 4u, 1u, 1u, 0u, 1u, stream, L->moe_w2.weight, L->moe_w2.scale, s->expert_act, s->group_row_offset, s->expert_out, E55_LOCAL_EXPERTS, E55_MOE_INTER, E55_MOE_LATENT) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( Ernie55Skl2_e55_moe_latent_reduce_256((E55_MOE_LATENT + E55_THREADS - 1u) / E55_THREADS, rows, 1u, 0u, 1u, stream, s->expert_out, s->route_packed_row, s->route_expert, s->route_weight, s->latent_part, rows, E55_TOP_K, E55_LOCAL_EXPERTS, E55_MOE_LATENT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, E55_MOE_LATENT, s->latent_part, s->latent_part)) != SPARK_STATUS_OK )
		return status;
	if ( Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->latent_part, L->latent_norm, s->latent_part, E55_MOE_LATENT, E55_MOE_LATENT, E55_EPS) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_e55_slice_cols_256(rows, 1u, 1u, 0u, 1u, stream, s->latent_part, s->latent_slice, rows, E55_MOE_LATENT, base->tp_rank * s->latent_rows, s->latent_rows) != SPARK_GPU_SUCCESS ||
		E55Fp8Linear(&L->fc2_latent, s->latent_slice, s->partial, rows, s->latent_rows, E55_HIDDEN, step, stream) != LM_LAUNCH_OK ||
		Ernie55Skl2_e55_bf16_add_256(((rows * E55_HIDDEN) / 2u + E55_THREADS - 1u) / E55_THREADS, 1u, 1u, 0u, 1u, stream, s->partial, s->shared_out, s->partial, rows * E55_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	E55State *s = (E55State *)model;
	E55Frame *f = (E55Frame *)frame_void;
	const CudaStageState *base = E55BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( !s || !step || !step->hidden_bf16 || !step->positions || !step->sequence_of_row || !step->context_length )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	f->step = step; f->stream = stream;
	if ( Ernie55Skl2_hc_expand_streams_256(LmVecBlocksC(E55_HIDDEN, E55_THREADS), step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, s->streams, E55_HC_MULT, E55_HIDDEN, step->rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus E55StepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	E55State *s = (E55State *)model;
	const E55Frame *f = (const E55Frame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const E55Layer *L = &s->layers[index];
	SparkStatus status;
	(void)queue;
	if ( index >= E55_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = E55HcPre(s, &L->attn_hc, L->input_norm, step->rows, stream)) != SPARK_STATUS_OK ) return status;
	if ( (status = (L->is_dsa != 0u ? E55DsaAttention(s, f, L, index) : E55HcaAttention(s, f, L, index))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(E55BaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( (status = E55HcPost(s, s->partial, step->rows, stream)) != SPARK_STATUS_OK ) return status;
	if ( (status = E55HcPre(s, &L->ffn_hc, L->post_norm, step->rows, stream)) != SPARK_STATUS_OK ) return status;
	if ( (status = (index == 0u ? E55DenseFfn(s, f, L) : E55MoeFfn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(E55BaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( (status = E55HcPost(s, s->partial, step->rows, stream)) != SPARK_STATUS_OK ) return status;
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * E55_HIDDEN;
		if ( Ernie55Skl2_hc_streams_mean_256(step->rows, 1u, 1u, 0u, 1u, stream, s->streams, s->collapsed, E55_HIDDEN, step->rows) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_m4_tap_copy_bf16_256(((E55_HIDDEN >> 3u) + E55_THREADS - 1u) / E55_THREADS, step->rows, 1u, 0u, 1u, stream, s->collapsed, dst, step->rows, E55_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(E55BaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus E55StepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	E55State *s = (E55State *)model;
	const E55Frame *f = (const E55Frame *)frame_void;
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( Ernie55Skl2_e55_hc_head_contract_256(f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->streams, s->hc_head_fn, s->hc_head_scale, s->hc_head_base, f->step->hidden_bf16, f->step->rows, E55_HIDDEN, E55_EPS, E55_HC_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(E55Step, E55StepBegin, E55StepLayer, E55StepEnd, E55Frame, E55_LAYERS)

static inline SparkStatus E55PostLogits(void *model, float *logits, uint64_t count, SparkDeviceQueue *stream_void)
{
	const E55State *s = (const E55State *)model;
	const uint32_t blocks = (uint32_t)((count + E55_THREADS - 1u) / E55_THREADS);
	if ( count == 0u ) return SPARK_STATUS_OK;
	if ( Ernie55Skl2_e55_multimax_f32_256(blocks > 1024u ? 1024u : blocks, 1u, 1u, 0u, 1u, (SparkGpuStream)stream_void, logits, s->multimax_ranges, s->multimax_ts, count) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	E55State *s = (E55State *)model;
	const CudaStageState *base = E55BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	if ( !s || !step || !kept || !step->positions || !step->sequence_of_row || step->commit != 0u || step->tree != 0u || step->rows == 0u || step->rows > E55_VERIFY_ROWS || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < E55_LAYERS; ++i )
	{
		const E55Layer *L = &s->layers[i];
		if ( L->is_dsa != 0u ) continue;
		const uint64_t r_off = (uint64_t)L->hca_slot * E55_VERIFY_ROWS * E55_HCA_DIM;
		const uint64_t layer_off = (uint64_t)L->hca_slot * E55_REC_LAYER_BYTES;
		CudaStageRowState(base, i, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( Ernie55Skl2_e55_hca_ring_compress_256(step->sequences, 1u, 1u, 0u, 1u, stream, s->replay_kv + r_off, s->replay_c_kv + r_off, s->replay_c_score + r_off,
				L->comp_ape, L->comp_norm, s->hca_inv_freq, step->positions, step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices,
				step->recurrent_index, kept, s->hca_rec, &s->kv_views[i], E55_REC_SLOT_BYTES, layer_off, step->sequences, 1u, 1u, E55_PAGE_SLOTS, E55_KV_SLOT_BYTES, E55_EPS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, i, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	}
	return CudaStageLaunched();
}

static inline SparkStatus E55TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	E55State *s = (E55State *)model;
	return CudaStageTapPlanApplyC(E55_TAG, "layer outputs are the mean of the 4 hyper-connection streams after ffn mhc post", plan, s->tap_output, E55_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t E55Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus E55ConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	E55State *s = (E55State *)model;
	if ( !s || !cfg || cfg->tp_degree == 0u || cfg->tp_rank >= cfg->tp_degree || (E55_VOCAB % cfg->tp_degree) != 0u || (E55_DENSE_INTER % cfg->tp_degree) != 0u || (E55_SHARED_INTER % cfg->tp_degree) != 0u || (E55_MOE_LATENT % cfg->tp_degree) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = cfg->tp_rank * E55_LOCAL_EXPERTS;
	SparkNamedPackEntry entry;
	uint32_t fi_flag = 0u;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", E55_HIDDEN }, { "layers", E55_LAYERS },
		{ "hca_layers", E55_HCA_LAYERS }, { "dsa_layers", E55_DSA_LAYERS }, { "vocab_rows", E55_VOCAB / cfg->tp_degree },
		{ "dense_rows", E55_DENSE_INTER / cfg->tp_degree }, { "shared_rows", E55_SHARED_INTER / cfg->tp_degree },
		{ "latent_rows", E55_MOE_LATENT / cfg->tp_degree }, { "experts", E55_EXPERTS }, { "local_experts", E55_LOCAL_EXPERTS },
		{ "expert_first", expected_first }, { "top_k", E55_TOP_K }, { "moe_intermediate", E55_MOE_INTER }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(E55_TAG, &s->pack.pack, checks);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( SparkNamedPackEntryLoad(&s->pack.pack, "layers.1.moe_w1", &entry) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( strcmp(entry.kind, "mxfp4_e2m1") == 0 ) s->expert_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	else if ( strcmp(entry.kind, "fp8_e4m3") == 0 ) s->expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	else SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if ( SparkNamedPackConfigU32(&s->pack.pack, "has_flashindexer", &fi_flag) == SPARK_STATUS_OK ) s->has_flashindexer = fi_flag != 0u ? 1u : 0u;
	s->dense_rows = E55_DENSE_INTER / cfg->tp_degree;
	s->shared_rows = E55_SHARED_INTER / cfg->tp_degree;
	s->latent_rows = E55_MOE_LATENT / cfg->tp_degree;
	s->expert_first = expected_first;
	s->context_capacity = cfg->kv_pages_per_sequence * E55_PAGE_SLOTS;
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55ShapeFn(void *model)
{
	E55State *s = (E55State *)model;
	const CudaStageState *st = E55BaseC(s);
	const uint64_t unit_bytes = (uint64_t)E55_HIDDEN * sizeof(uint16_t);
	s->local_capacity = ((s->context_capacity + st->tp_degree - 1u) / st->tp_degree + 63u) / 64u * 64u;
	s->context_capacity = (s->context_capacity + 63u) / 64u * 64u;
	if ( s->local_capacity < E55_IDX_TOPK ) s->local_capacity = E55_IDX_TOPK;
	if ( s->context_capacity < E55_IDX_TOPK ) s->context_capacity = E55_IDX_TOPK;
	s->bitmap_words = LmIndexSelectBitmapWords(s->context_capacity);
	s->indexing_units_max = (uint32_t)(((uint64_t)st->max_rows * E55_LOCAL_HEADS * E55_SLOT * sizeof(uint16_t) + (uint64_t)st->max_rows * E55_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
	s->partial_stride = CudaStageRecordStride(st->max_rows, (uint64_t)E55_LOCAL_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(E55_HCA_DIM), E55_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t E55Plan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	E55State *s = (E55State *)model;
	const CudaStageState *st = E55BaseC(s);
	const uint64_t rows = st->max_rows, b2 = sizeof(uint16_t), b4 = sizeof(float), width = rows * E55_HIDDEN * b2, routes = rows * E55_TOP_K;
	const uint64_t deg = st->tp_degree, groups = E55_LOCAL_EXPERTS + 2u;
	const uint64_t comm_min = deg * s->partial_stride * b4;
	const uint64_t cand_min = ((rows + deg - 1u) / deg) * deg * E55_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t comm = comm_min > cand_min ? comm_min : cand_min;
	const uint64_t q_bytes = rows * E55_LOCAL_HEADS * E55_SLOT * b2 + rows * E55_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t hca_q_all = deg * rows * E55_LOCAL_HEADS * E55_HCA_DIM * b2;
	const uint64_t gather_bytes = (uint64_t)s->indexing_units_max * E55_HIDDEN * b2;
	uint64_t gathered_sz = deg * q_bytes > gather_bytes ? deg * q_bytes : gather_bytes;
	const uint64_t vha_all = deg * (rows < E55_SELECT_CHUNK ? rows : E55_SELECT_CHUNK) * E55_VHA_RANK * E55_HCA_DIM * b4;
	if ( hca_q_all > gathered_sz ) gathered_sz = hca_q_all;
	if ( vha_all > gathered_sz ) gathered_sz = vha_all;
	const uint64_t rep_elems = (uint64_t)E55_HCA_LAYERS * E55_VERIFY_ROWS * E55_HCA_DIM;
	const uint64_t rec_bytes = lane == 0u ? (uint64_t)st->slots * E55_REC_SLOT_BYTES : 0u;
	const CudaStageSlice plan[] = {
		{ (void **)&s->hca_rec, rec_bytes },
		{ (void **)&s->streams, rows * E55_HC_FLAT * b2 }, { (void **)&s->collapsed, width },
		{ (void **)&s->normed, width }, { (void **)&s->partial, width },
		{ (void **)&s->hc_partials, rows * LM_HC_SINKHORN_PARTIALS(E55_HC_MULT) * b4 },
		{ (void **)&s->hc_pre, rows * E55_HC_MULT * b4 }, { (void **)&s->hc_post, rows * E55_HC_MULT * b4 },
		{ (void **)&s->hc_comb, rows * E55_HC_MULT * E55_HC_MULT * b4 },
		{ (void **)&s->q_c, rows * E55_Q_LORA * b2 }, { (void **)&s->q, rows * E55_LOCAL_HEADS * E55_HCA_DIM * b2 },
		{ (void **)&s->query, q_bytes }, { (void **)&s->kv, rows * E55_SLOT * b2 },
		{ (void **)&s->gathered, gathered_sz }, { (void **)&s->latent, rows * E55_LOCAL_HEADS * E55_HCA_DIM * b2 },
		{ (void **)&s->value, rows * E55_LOCAL_HEADS * E55_MLA_V * b2 },
		{ (void **)&s->vha_z, rows * E55_VHA_RANK * E55_HCA_DIM * b4 },
		{ (void **)&s->o_gate, rows * E55_LOCAL_HEADS * E55_MLA_V * b2 },
		{ (void **)&s->woa_part, rows * E55_O_LORA * b2 }, { (void **)&s->woa_all, deg * rows * E55_O_LORA * b2 },
		{ (void **)&s->woa_gated, rows * E55_O_SLICE * b2 },
		{ (void **)&s->c_kv_f32, rows * E55_HCA_DIM * b4 }, { (void **)&s->c_score_f32, rows * E55_HCA_DIM * b4 },
		{ (void **)&s->replay_kv, lane == 0u ? rep_elems * b2 : 0u },
		{ (void **)&s->replay_c_kv, lane == 0u ? rep_elems * b4 : 0u },
		{ (void **)&s->replay_c_score, lane == 0u ? rep_elems * b4 : 0u },
		{ (void **)&s->idx_q, rows * E55_IDX_WIDTH * b2 }, { (void **)&s->idx_k, rows * E55_IDX_DIM * b2 },
		{ (void **)&s->idx_weights, rows * E55_IDX_HEADS * b4 }, { (void **)&s->fi_scores, rows * E55_IDX_HEADS * b4 },
		{ (void **)&s->idx_scores, rows * s->local_capacity * b4 },
		{ (void **)&s->idx_positions, rows * sizeof(uint32_t) },
		{ (void **)&s->idx_bitmaps, (uint64_t)E55_SELECT_CHUNK * s->bitmap_words * sizeof(uint32_t) },
		{ (void **)&s->selected, ((rows + deg - 1u) / deg) * deg * E55_IDX_TOPK * sizeof(uint32_t) },
		{ (void **)&s->merged_sel, rows * E55_IDX_MERGED * sizeof(uint32_t) },
		{ (void **)&s->split_positions, rows * E55_IDX_MERGED * sizeof(uint32_t) },
		{ (void **)&s->split_offsets, rows * (deg + 1u) * sizeof(uint32_t) },
		{ (void **)&s->gather_seq, sizeof(uint32_t) }, { (void **)&s->gather_offset, (uint64_t)st->slots * sizeof(uint32_t) }, { (void **)&s->gather_context, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&s->send, comm }, { (void **)&s->received, comm },
		{ (void **)&s->gate_up, rows * 2u * s->dense_rows * b2 }, { (void **)&s->inter, rows * s->dense_rows * b2 },
		{ (void **)&s->router_logits_f32, rows * 2u * E55_EXPERTS * b4 },
		{ (void **)&s->moe_latent, rows * E55_MOE_LATENT * b2 }, { (void **)&s->latent_part, rows * E55_MOE_LATENT * b2 },
		{ (void **)&s->latent_slice, rows * s->latent_rows * b2 },
		{ (void **)&s->route_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_global, routes * sizeof(uint32_t) },
		{ (void **)&s->packed_expert, routes * sizeof(uint32_t) }, { (void **)&s->route_weight, routes * b4 },
		{ (void **)&s->packed_weight, routes * b4 }, { (void **)&s->group_row_offset, groups * sizeof(uint32_t) },
		{ (void **)&s->route_packed_row, routes * sizeof(uint32_t) }, { (void **)&s->route_source_token, routes * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_up, groups * sizeof(uint32_t) }, { (void **)&s->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&s->expert_act, routes * E55_MOE_INTER * b2 }, { (void **)&s->expert_out, routes * E55_MOE_LATENT * b2 },
		{ (void **)&s->shared_gu, rows * 2u * s->shared_rows * b2 }, { (void **)&s->shared_act, rows * s->shared_rows * b2 },
		{ (void **)&s->shared_out, width },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus E55Head(void *model, SparkStageRunnerModelGeometry *geometry)
{
	E55State *s = (E55State *)model;
	geometry->tree_verify = 0u;
	geometry->logit_softcap = 0.0f;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(E55_TAG, &s->pack.pack, E55BaseC(s)->tp_degree, E55_VOCAB, E55_HIDDEN, geometry, false, false, true);
}

static inline SparkStatus E55GlobalTensors(void *model, CudaStageTensors *t)
{
	E55State *s = (E55State *)model;
	CudaStageTensorsAdd(t, "hca_inv_freq", "f32", (uint64_t)(E55_ROPE / 2u) * sizeof(float), (const void **)&s->hca_inv_freq, 0u);
	CudaStageTensorsAdd(t, "dsa_inv_freq", "f32", (uint64_t)(E55_ROPE / 2u) * sizeof(float), (const void **)&s->dsa_inv_freq, 0u);
	CudaStageTensorsAdd(t, "mhc_contract_fn", "f32", (uint64_t)E55_HC_MULT * E55_HC_FLAT * sizeof(float), (const void **)&s->hc_head_fn, 0u);
	CudaStageTensorsAdd(t, "mhc_contract_base", "f32", (uint64_t)E55_HC_MULT * sizeof(float), (const void **)&s->hc_head_base, 0u);
	CudaStageTensorsAdd(t, "mhc_contract_scale", "f32", sizeof(float), (const void **)&s->hc_head_scale, 0u);
	CudaStageTensorsAdd(t, "multimax_ranges", "f32", 4u * sizeof(float), (const void **)&s->multimax_ranges, 0u);
	CudaStageTensorsAdd(t, "multimax_ts", "f32", 4u * sizeof(float), (const void **)&s->multimax_ts, 0u);
	return SPARK_STATUS_OK;
}

static inline void E55AddHc(CudaStageTensors *t, const char *p, E55Hc *hc)
{
	CudaStageTensorsAddScaled(t, p, "_fn", "f32", (uint64_t)E55_HC_MIX * E55_HC_FLAT * sizeof(float), (const void **)&hc->fn, 0u);
	CudaStageTensorsAddScaled(t, p, "_base", "f32", (uint64_t)E55_HC_MIX * sizeof(float), (const void **)&hc->base, 0u);
	CudaStageTensorsAddScaled(t, p, "_scale", "f32", 3u * sizeof(float), (const void **)&hc->scale, 0u);
}

static inline void E55AddExpert(const E55State *s, CudaStageTensors *t, const char *name, E55Exp *f, uint32_t rows, uint32_t cols)
{
	if ( s->expert_codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
	{
		CudaStageTensorsAdd(t, name, "mxfp4_e2m1", SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, (uint64_t)E55_LOCAL_EXPERTS * rows, cols), (const void **)&f->weight, E55_LOCAL_EXPERTS);
		CudaStageTensorsAddScaled(t, name, ".scale", "e8m0", SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, E55_LOCAL_EXPERTS, rows, cols), &f->scale, E55_LOCAL_EXPERTS);
	}
	else
	{
		CudaStageTensorsAdd(t, name, "fp8_e4m3", (uint64_t)E55_LOCAL_EXPERTS * rows * cols, (const void **)&f->weight, E55_LOCAL_EXPERTS);
		CudaStageTensorsAddScaled(t, name, ".scale", "f32", (uint64_t)E55_LOCAL_EXPERTS * (rows / E55_FP8_BLOCK) * (cols / E55_FP8_BLOCK) * sizeof(float), &f->scale, E55_LOCAL_EXPERTS);
	}
}

static inline SparkStatus E55LayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	E55State *s = (E55State *)model;
	E55Layer *L = &s->layers[index];
	const uint32_t is_dsa = SparkErnie55IsDsa(index);
	const uint64_t H = E55_HIDDEN, b2 = sizeof(uint16_t), b4 = sizeof(float);
	CudaStageTensorsAdd(t, "input_norm", "bf16", H * b2, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", H * b2, (const void **)&L->post_norm, 0u);
	E55AddHc(t, "attn_hc", &L->attn_hc);
	E55AddHc(t, "ffn_hc", &L->ffn_hc);
	CudaStageTensorsAddFp8Block(t, "q_a", E55_Q_LORA, E55_HIDDEN, E55_FP8_BLOCK, &L->q_a.weight, &L->q_a.scale, 0u);
	CudaStageTensorsAdd(t, "q_a_norm", "bf16", E55_Q_LORA * b2, (const void **)&L->q_a_norm, 0u);
	CudaStageTensorsAdd(t, "vha_u", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_VHA_RANK * b2, (const void **)&L->vha_u, 0u);
	CudaStageTensorsAdd(t, "vha_v", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_VHA_RANK * b2, (const void **)&L->vha_v, 0u);
	CudaStageTensorsAdd(t, "attn_sink", "f32", (uint64_t)E55_LOCAL_HEADS * b4, (const void **)&L->attn_sink, 0u);
	if ( is_dsa == 0u )
	{
		CudaStageTensorsAddFp8Block(t, "q_b", (uint64_t)E55_LOCAL_HEADS * E55_HCA_DIM, E55_Q_LORA, E55_FP8_BLOCK, &L->q_b.weight, &L->q_b.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "kv_a", E55_HCA_DIM, E55_HIDDEN, E55_FP8_BLOCK, &L->hca_kv_a.weight, &L->hca_kv_a.scale, 0u);
		CudaStageTensorsAdd(t, "kv_norm", "bf16", E55_HCA_DIM * b2, (const void **)&L->kv_norm, 0u);
		CudaStageTensorsAdd(t, "comp_wkv", "bf16", (uint64_t)E55_HCA_DIM * H * b2, (const void **)&L->comp_wkv, 0u);
		CudaStageTensorsAdd(t, "comp_wgate", "bf16", (uint64_t)E55_HCA_DIM * H * b2, (const void **)&L->comp_wgate, 0u);
		CudaStageTensorsAdd(t, "comp_ape", "f32", (uint64_t)E55_SWA * E55_HCA_DIM * b4, (const void **)&L->comp_ape, 0u);
		CudaStageTensorsAdd(t, "comp_norm", "bf16", E55_HCA_DIM * b2, (const void **)&L->comp_norm, 0u);
		CudaStageTensorsAddFp8Block(t, "wo_a", E55_O_LORA, E55_LOCAL_HEADS * E55_HCA_DIM, E55_FP8_BLOCK, &L->wo_a.weight, &L->wo_a.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "o_gate", E55_O_SLICE, E55_Q_LORA, E55_FP8_BLOCK, &L->o_gate.weight, &L->o_gate.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "wo_b", E55_HIDDEN, E55_O_SLICE, E55_FP8_BLOCK, &L->wo_b.weight, &L->wo_b.scale, 0u);
	}
	else
	{
		CudaStageTensorsAddFp8Block(t, "q_b", (uint64_t)E55_LOCAL_HEADS * E55_MLA_QK, E55_Q_LORA, E55_FP8_BLOCK, &L->q_b.weight, &L->q_b.scale, 0u);
		CudaStageTensorsAdd(t, "kv_a", "bf16", (uint64_t)E55_SLOT * H * b2, (const void **)&L->dsa_kv_a, 0u);
		CudaStageTensorsAdd(t, "kv_norm", "bf16", E55_KV_LORA * b2, (const void **)&L->kv_norm, 0u);
		CudaStageTensorsAdd(t, "uk", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_KV_LORA * E55_MLA_NOPE * b2, (const void **)&L->uk, 0u);
		CudaStageTensorsAdd(t, "uv", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_MLA_V * E55_KV_LORA * b2, (const void **)&L->uv, 0u);
		CudaStageTensorsAddFp8Block(t, "o_gate", (uint64_t)E55_LOCAL_HEADS * E55_MLA_V, E55_Q_LORA, E55_FP8_BLOCK, &L->o_gate.weight, &L->o_gate.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "wo_b", E55_HIDDEN, E55_LOCAL_HEADS * E55_MLA_V, E55_FP8_BLOCK, &L->wo_b.weight, &L->wo_b.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "index_q", E55_IDX_WIDTH, E55_Q_LORA, E55_FP8_BLOCK, &L->idx_q.weight, &L->idx_q.scale, 0u);
		CudaStageTensorsAdd(t, "index_k", "bf16", (uint64_t)E55_IDX_DIM * H * b2, (const void **)&L->idx_k, 0u);
		CudaStageTensorsAdd(t, "index_k_norm", "f32", E55_IDX_DIM * b4, (const void **)&L->idx_k_norm, 0u);
		CudaStageTensorsAdd(t, "index_k_bias", "f32", E55_IDX_DIM * b4, (const void **)&L->idx_k_bias, 0u);
		CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)E55_IDX_HEADS * H * b2, (const void **)&L->idx_weights, 0u);
		if ( s->has_flashindexer != 0u )
		{
			CudaStageTensorsAdd(t, "fi_gate", "bf16", (uint64_t)E55_IDX_HEADS * H * b2, (const void **)&L->fi_gate, 0u);
			CudaStageTensorsAdd(t, "fi_bias", "f32", E55_IDX_HEADS * b4, (const void **)&L->fi_bias, 0u);
		}
	}
	if ( index == 0u )
	{
		CudaStageTensorsAddFp8Block(t, "ffn_gate_up", 2u * (uint64_t)s->dense_rows, E55_HIDDEN, E55_FP8_BLOCK, &L->ffn_gate_up.weight, &L->ffn_gate_up.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "ffn_down", E55_HIDDEN, s->dense_rows, E55_FP8_BLOCK, &L->ffn_down.weight, &L->ffn_down.scale, 0u);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", 2u * (uint64_t)E55_EXPERTS * H * b2, (const void **)&L->router, 0u);
		CudaStageTensorsAdd(t, "router_bias", "f32", E55_EXPERTS * b4, (const void **)&L->router_bias, 0u);
		CudaStageTensorsAdd(t, "router_scale", "f32", E55_EXPERTS * b4, (const void **)&L->router_scale, 0u);
		CudaStageTensorsAddFp8Block(t, "fc1_latent", E55_MOE_LATENT, E55_HIDDEN, E55_FP8_BLOCK, &L->fc1_latent.weight, &L->fc1_latent.scale, 0u);
		CudaStageTensorsAdd(t, "latent_norm", "bf16", E55_MOE_LATENT * b2, (const void **)&L->latent_norm, 0u);
		CudaStageTensorsAddFp8Block(t, "fc2_latent", E55_HIDDEN, s->latent_rows, E55_FP8_BLOCK, &L->fc2_latent.weight, &L->fc2_latent.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "shared_gate_up", 2u * (uint64_t)s->shared_rows, E55_HIDDEN, E55_FP8_BLOCK, &L->shared_gate_up.weight, &L->shared_gate_up.scale, 0u);
		CudaStageTensorsAddFp8Block(t, "shared_down", E55_HIDDEN, s->shared_rows, E55_FP8_BLOCK, &L->shared_down.weight, &L->shared_down.scale, 0u);
		E55AddExpert(s, t, "moe_w1", &L->moe_w1, E55_MOE_INTER, E55_MOE_LATENT);
		E55AddExpert(s, t, "moe_w3", &L->moe_w3, E55_MOE_INTER, E55_MOE_LATENT);
		E55AddExpert(s, t, "moe_w2", &L->moe_w2, E55_MOE_LATENT, E55_MOE_INTER);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55BindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus E55Arrange(void *model)
{
	E55State *s = (E55State *)model;
	uint32_t hca_n = 0u, dsa_n = 0u;
	for ( uint32_t i = 0u; i < E55_LAYERS; ++i )
	{
		E55Layer *L = &s->layers[i];
		L->is_dsa = SparkErnie55IsDsa(i);
		L->hca_slot = L->is_dsa == 0u ? hca_n++ : 0u;
		L->dsa_slot = L->is_dsa != 0u ? dsa_n++ : 0u;
		s->tap_output[i] = -1;
	}
	if ( hca_n != E55_HCA_LAYERS || dsa_n != E55_DSA_LAYERS ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t E55RecurrentParts(const void *model, CudaStageRecurrent *parts)
{
	const E55State *s = (const E55State *)model;
	parts[0] = (CudaStageRecurrent){ s->hca_rec, E55_REC_LAYER_BYTES, E55_HCA_LAYERS };
	return 1u;
}

static inline uint32_t E55ReportFields(const void *model, CudaStageReportField *fields)
{
	const E55State *s = (const E55State *)model;
	const CudaStageState *st = E55BaseC(s);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "expert_codec", s->expert_codec }, { "has_flashindexer", s->has_flashindexer }, { "partial_stride", s->partial_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void E55LaneSharedCopy(void *to_void, const void *from_void)
{
	E55State *to = (E55State *)to_void;
	const E55State *from = (const E55State *)from_void;
	to->hca_rec = from->hca_rec;
	to->replay_kv = from->replay_kv;
	to->replay_c_kv = from->replay_c_kv;
	to->replay_c_score = from->replay_c_score;
	to->tap_slab = from->tap_slab;
	to->tap_stride = from->tap_stride;
	memcpy(to->tap_output, from->tap_output, sizeof(to->tap_output));
	E55Base(to)->kv_error = E55BaseC(from)->kv_error;
}

static const CudaStageKvViewDesc kE55Kv[2] = {
	{ 0u, E55_LAYERS, 0u, E55_PAGE_SLOTS, E55_KV_PAGE_BYTES, E55_KV_SLOT_BYTES, 0u, offsetof(E55State, kv_views), 0 },
	{ 1u, E55_DSA_LAYERS, 0u, E55_PAGE_SLOTS, E55_INDEX_PAGE_BYTES, E55_INDEX_SLOT_BYTES, 0u, offsetof(E55State, idx_views), 0 }
};

static const SparkGpuStageSpec kE55Spec = {
	E55_TAG, E55_REPORT_TAG, 0, E55_TP, E55_HIDDEN, E55_VOCAB, E55_LAYERS, E55_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(E55State), SPARK_STATUS_UNSUPPORTED, kE55Kv, 2u,
	E55Accepts, 0, E55ConfigCheck, E55ShapeFn, E55Plan, E55Head, E55GlobalTensors, E55LayerTensors, 0, E55BindRefusal,
	E55Arrange, 0, 0, E55RecurrentParts, E55ReportFields, 0, 0, E55LaneSharedCopy, 0, 0
};

static inline SparkStatus E55Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kE55Spec, request, model, geometry);
}
