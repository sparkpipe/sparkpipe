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
#include "inference/kernels/head_skl2.h"
#include "inference/kernels/kv_shard.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_step5_preview_stage_model.h"
#include "skl2_step5_embedded.h"

#define STEP5_TP SPARK_STEP5_PREVIEW_STAGE_TP_DEGREE
#define STEP5_HIDDEN SPARK_STEP5_PREVIEW_STAGE_HIDDEN
#define STEP5_LAYERS SPARK_STEP5_PREVIEW_STAGE_LAYERS
#define STEP5_MTP_LAYERS SPARK_STEP5_PREVIEW_STAGE_MTP_LAYERS
#define STEP5_VOCAB SPARK_STEP5_PREVIEW_STAGE_VOCAB
#define STEP5_LOCAL_VOCAB (STEP5_VOCAB / STEP5_TP)
#define STEP5_HEADS SPARK_STEP5_PREVIEW_STAGE_HEADS
#define STEP5_LOCAL_Q_HEADS (STEP5_HEADS / STEP5_TP)
#define STEP5_KV_HEADS SPARK_STEP5_PREVIEW_STAGE_KV_HEADS
#define STEP5_LOCAL_KV_HEADS SPARK_STEP5_PREVIEW_STAGE_LOCAL_KV_HEADS
#define STEP5_HEAD_DIM SPARK_STEP5_PREVIEW_STAGE_HEAD_DIM
#define STEP5_Q_WIDTH (STEP5_LOCAL_Q_HEADS * STEP5_HEAD_DIM)
#define STEP5_KV_WIDTH (STEP5_LOCAL_KV_HEADS * STEP5_HEAD_DIM)
#define STEP5_DENSE_INTER 13824u
#define STEP5_LOCAL_DENSE_INTER (STEP5_DENSE_INTER / STEP5_TP)
#define STEP5_EXPERTS 352u
#define STEP5_LOCAL_EXPERTS (STEP5_EXPERTS / STEP5_TP)
#define STEP5_TOP_K 8u
#define STEP5_MOE_INTER 1536u
#define STEP5_LOCAL_SHARE_INTER (STEP5_MOE_INTER / STEP5_TP)
#define STEP5_SLIDING_WINDOW SPARK_STEP5_PREVIEW_STAGE_SLIDING_WINDOW
#define STEP5_PERIOD 4u
#define STEP5_CSA_LAYERS 23u
#define STEP5_PROXY_DIM 256u
#define STEP5_INDEX_HEADS_PER_GROUP 4u
#define STEP5_LOCAL_INDEX_HEADS (STEP5_LOCAL_KV_HEADS * STEP5_INDEX_HEADS_PER_GROUP)
#define STEP5_CSA_REGION_SIZE 8u
#define STEP5_CSA_TOPK 512u
#define STEP5_CSA_MAX_SEL (STEP5_CSA_TOPK + 1u)
#define STEP5_CSA_TAIL_RING_CAP 16u
#define STEP5_PAGE_SLOTS SPARK_STEP5_PREVIEW_STAGE_PAGE_SLOTS
#define STEP5_KV_SLOT_BYTES SPARK_STEP5_PREVIEW_STAGE_SLOT_BYTES
#define STEP5_KV_PAGE_BYTES (STEP5_KV_SLOT_BYTES * STEP5_PAGE_SLOTS)
#define STEP5_VERIFY_ROWS 256u
#define STEP5_ROPE_SLIDING_HALF 96u
#define STEP5_ROPE_FULL_HALF 32u
#define STEP5_ROPE_INDEX_HALF 16u
#define STEP5_EPSILON 1.0e-5f
#define STEP5_SWIGLU_LIMIT 7.0f
#define STEP5_ROUTE_SCALE 3.0f
#define STEP5_QK_SCALE 0.07216878364870323f
#define STEP5_INDEX_W_SCALE 0.5f
#define STEP5_TAG "sparkpipe_step5_preview"
#define STEP5_NAME "step5-preview"
#define STEP5_REPORT_TAG "STEP5_PREVIEW-STATE"

static inline bool Step5IsCsa(uint32_t layer) { return (layer % STEP5_PERIOD) == 3u; }
static inline uint32_t Step5CsaIndex(uint32_t layer) { return layer / STEP5_PERIOD; }
static inline bool Step5IsDenseMlp(uint32_t layer) { return layer < 3u || layer == 91u; }
static inline bool Step5IsFp8Moe(uint32_t layer) { return layer >= 3u && layer <= 87u; }

typedef struct Step5AttnWeights {
	const float *attn_norm, *mlp_norm, *q_norm, *k_norm, *ssmax_s;
	const uint16_t *q_proj, *k_proj, *v_proj, *g_proj, *o_proj;
	const uint16_t *indexer_q, *indexer_k, *indexer_z, *indexer_w;
	const float *indexer_q_norm, *indexer_k_norm_w, *indexer_k_norm_b;
} Step5AttnWeights;

typedef struct Step5Layer {
	Step5AttnWeights attn;
	const uint16_t *dense_gate, *dense_up, *dense_down;
	const uint16_t *moe_gate, *share_gate, *share_up, *share_down;
	const float *moe_router_bias;
	const uint8_t *moe_w1, *moe_w3, *moe_w2;
	const float *moe_w1_scale, *moe_w3_scale, *moe_w2_scale;
	uint32_t is_dense, is_fp8_moe, is_csa;
} Step5Layer;

typedef struct Step5MtpLayer {
	const float *enorm, *hnorm, *head_norm;
	const uint16_t *eh_proj, *head_output;
	Step5AttnWeights attn;
	const uint16_t *dense_gate, *dense_up, *dense_down;
} Step5MtpLayer;

typedef struct Step5State {
	CudaStagePackState pack_state;
	uint32_t mtp_layers, csa_max_regions, mtp_anchor_rows;
	const uint16_t *embed_tokens;
	const float *head_norm;
	Step5Layer layers[STEP5_LAYERS];
	Step5MtpLayer mtp[STEP5_MTP_LAYERS];
	LmKvShardView kv_views[STEP5_LAYERS];
	float *inv_freq_sliding, *inv_freq_full, *inv_freq_index;
	float h_sl[STEP5_ROPE_SLIDING_HALF], h_fu[STEP5_ROPE_FULL_HALF], h_ix[STEP5_ROPE_INDEX_HALF];
	uint32_t rope_uploaded;
	float *hidden_f32, *mtp_anchor_f32, *mtp_h_f32, *router_logits_f32, *route_wt, *indexer_w_f32, *csa_scores_f32, *mtp_logits_f32, *mtp_val_f32;
	uint16_t *norm_bf16, *q_bf16, *k_bf16, *v_bf16, *gate_bf16, *attn_out_bf16, *proj_bf16;
	uint16_t *dense_g_bf16, *dense_u_bf16, *share_g_bf16, *share_u_bf16, *share_out_bf16, *moe_inter_bf16;
	uint16_t *indexer_q_bf16, *indexer_k_bf16, *indexer_z_bf16, *csa_tail_ring;
	uint16_t *mtp_ring_kv, *mtp_kv_backup, *mtp_emb_bf16, *mtp_eh_in_bf16;
	uint8_t *csa_summary_fp8;
	uint32_t *route_idx, *csa_sel_regions, *csa_sel_counts, *mtp_tok_u32, *mtp_seq_u32, *mtp_pos_u32, *mtp_ctx_u32;
	uint32_t *mtp_ring_tags, *mtp_tag_backup, *mtp_ring_pos, *mtp_restore_mask, *mtp_backup_slot;
	uint64_t *mtp_maxloc_u64;
	uint32_t h_mtp_seq, h_mtp_tok, h_mtp_pos, h_mtp_ctx;
} Step5State;

typedef struct Step5Frame { const SparkStageRunnerStep *step; } Step5Frame;

static inline const CudaStageState *Step5BaseC(const Step5State *s) { return &s->pack_state.base; }

static inline SparkStatus Step5Linear(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N, uint32_t sms, SparkGpuStream stream)
{ return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, rows > 8u, 0u, sms, stream) == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR; }

static inline SparkStatus Step5LinearF32(const uint16_t *w, const uint16_t *src, float *dst, uint32_t rows, uint32_t K, uint32_t N, uint32_t sms, SparkGpuStream stream)
{ return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, (uint16_t *)0, dst, rows, K, N, rows > 8u, 0u, sms, stream) == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR; }

static inline SparkStatus Step5MaybeAllReduce(const CudaStageState *b, uint16_t *buf, uint32_t rows, SparkGpuStream stream)
{ return STEP5_TP <= 1u ? SPARK_STATUS_OK : CudaStageAllReduceSum(b, stream, buf, rows); }

static inline void Step5BuildInvFreq(float *out, uint32_t half_dim, double theta, bool llama3)
{
	const double pi2 = 6.283185307179586476925286766559, low_wl = 1048576.0, high_wl = 1048576.0 / 32.0, factor = 1.0;
	for ( uint32_t i = 0u; i < half_dim; ++i )
	{
		double f = 1.0 / pow(theta, (double)(2u * i) / (double)(2u * half_dim));
		if ( llama3 )
		{
			const double wl = pi2 / f;
			if ( wl > low_wl ) f /= factor;
			else if ( wl >= high_wl ) { const double sm = (1048576.0 / wl - 1.0) / 31.0; f = (1.0 - sm) * (f / factor) + sm * f; }
		}
		out[i] = (float)f;
	}
}

static inline SparkStatus Step5RunCsaIndexer(Step5State *s, const Step5Layer *L, const SparkStageRunnerStep *step, uint32_t layer, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, csa_l = Step5CsaIndex(layer);
	const uint32_t rg_total = rows * STEP5_LOCAL_KV_HEADS, iq_w = STEP5_LOCAL_INDEX_HEADS * STEP5_PROXY_DIM;
	const uint64_t ring_stride = (uint64_t)Step5BaseC(s)->slots * STEP5_CSA_TAIL_RING_CAP * 2u * STEP5_PROXY_DIM;
	const uint64_t sum_stride = (uint64_t)Step5BaseC(s)->slots * s->csa_max_regions * STEP5_PROXY_DIM;
	uint16_t *tail_ring = s->csa_tail_ring + (uint64_t)csa_l * ring_stride;
	uint8_t *summary_fp8 = s->csa_summary_fp8 + (uint64_t)csa_l * sum_stride;
	if ( Step5Linear(L->attn.indexer_q, s->norm_bf16, s->indexer_q_bf16, rows, STEP5_HIDDEN, iq_w, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(L->attn.indexer_k, s->norm_bf16, s->indexer_k_bf16, rows, STEP5_HIDDEN, STEP5_PROXY_DIM, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(L->attn.indexer_z, s->norm_bf16, s->indexer_z_bf16, rows, STEP5_HIDDEN, STEP5_PROXY_DIM, sms, stream) != SPARK_STATUS_OK ||
		Step5LinearF32(L->attn.indexer_w, s->norm_bf16, s->indexer_w_f32, rows, STEP5_HIDDEN, STEP5_LOCAL_INDEX_HEADS, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_indexer_q_norm_rope(rows, STEP5_LOCAL_INDEX_HEADS, 1u, 0u, 1u, stream, s->indexer_q_bf16, L->attn.indexer_q_norm, s->inv_freq_index, step->positions, rows, STEP5_LOCAL_INDEX_HEADS, STEP5_ROPE_INDEX_HALF, STEP5_EPSILON) != SPARK_GPU_SUCCESS ||
		Step5Skl2_step5_indexer_k_ln_rope(rows, 1u, 1u, 0u, 1u, stream, s->indexer_k_bf16, L->attn.indexer_k_norm_w, L->attn.indexer_k_norm_b, s->inv_freq_index, step->positions, rows, 1u, STEP5_ROPE_INDEX_HALF, STEP5_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( step->commit != 0u && Step5Skl2_step5_csa_tail_update(step->sequences, 1u, 1u, 0u, 1u, stream, s->indexer_k_bf16, s->indexer_z_bf16, step->sequence_row_begin, step->sequence_row_indices, step->positions, tail_ring, summary_fp8, step->sequences, STEP5_CSA_TAIL_RING_CAP, s->csa_max_regions) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t max_hist = (step->context + STEP5_CSA_REGION_SIZE - 1u) / STEP5_CSA_REGION_SIZE, score_grid_y = max_hist > 0u ? (max_hist + 7u) / 8u : 1u;
	if ( Step5Skl2_step5_indexer_score_regions(rg_total, score_grid_y, 1u, 0u, 1u, stream, s->indexer_q_bf16, s->indexer_w_f32, summary_fp8, step->sequence_of_row, step->positions, s->csa_scores_f32, rows, STEP5_LOCAL_KV_HEADS, STEP5_INDEX_HEADS_PER_GROUP, s->csa_max_regions, s->csa_max_regions, STEP5_INDEX_W_SCALE) != SPARK_GPU_SUCCESS ||
		Step5Skl2_step5_indexer_topk_regions(rg_total, 1u, 1u, 0u, 1u, stream, s->csa_scores_f32, step->positions, s->csa_sel_regions, s->csa_sel_counts, rows, STEP5_LOCAL_KV_HEADS, s->csa_max_regions, STEP5_CSA_TOPK) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5RunAttention(Step5State *s, const Step5Layer *L, const SparkStageRunnerStep *step, uint32_t layer, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors;
	const bool is_csa = L->is_csa != 0u;
	const float *inv_f = is_csa ? s->inv_freq_full : s->inv_freq_sliding;
	const uint32_t rot_half = is_csa ? STEP5_ROPE_FULL_HALF : STEP5_ROPE_SLIDING_HALF;
	if ( Step5Linear(L->attn.q_proj, s->norm_bf16, s->q_bf16, rows, STEP5_HIDDEN, STEP5_Q_WIDTH, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(L->attn.k_proj, s->norm_bf16, s->k_bf16, rows, STEP5_HIDDEN, STEP5_KV_WIDTH, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(L->attn.v_proj, s->norm_bf16, s->v_bf16, rows, STEP5_HIDDEN, STEP5_KV_WIDTH, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(L->attn.g_proj, s->norm_bf16, s->gate_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_Q_HEADS, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_qknorm_rope_192(rows, STEP5_LOCAL_Q_HEADS + STEP5_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, s->q_bf16, s->k_bf16, L->attn.q_norm, L->attn.k_norm, inv_f, step->positions, rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, rot_half, STEP5_EPSILON) != SPARK_GPU_SUCCESS ||
		Step5Skl2_step5_kv_store_192(rows, 1u, 1u, 0u, 1u, stream, &s->kv_views[layer], s->k_bf16, s->v_bf16, step->sequence_of_row, step->positions, rows, STEP5_LOCAL_KV_HEADS, STEP5_PAGE_SLOTS, STEP5_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( is_csa ) {
		const SparkStatus st = Step5RunCsaIndexer(s, L, step, layer, stream);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( Step5Skl2_step5_csa_sparse_attn_192(rows, STEP5_LOCAL_Q_HEADS, 1u, 0u, 1u, stream, &s->kv_views[layer], s->q_bf16, s->gate_bf16, L->attn.ssmax_s, s->csa_sel_regions, s->csa_sel_counts, step->sequence_of_row, step->context_length, step->positions, s->attn_out_bf16, rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, STEP5_CSA_MAX_SEL, STEP5_PAGE_SLOTS, STEP5_KV_SLOT_BYTES, STEP5_QK_SCALE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	} else if ( Step5Skl2_step5_swa_attn_192(rows, STEP5_LOCAL_Q_HEADS, 1u, 0u, 1u, stream, &s->kv_views[layer], s->q_bf16, s->gate_bf16, (const float *)0, step->sequence_of_row, step->context_length, step->positions, s->attn_out_bf16, rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, STEP5_SLIDING_WINDOW, STEP5_PAGE_SLOTS, STEP5_KV_SLOT_BYTES, STEP5_QK_SCALE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Step5Linear(L->attn.o_proj, s->attn_out_bf16, s->proj_bf16, rows, STEP5_Q_WIDTH, STEP5_HIDDEN, sms, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5MaybeAllReduce(Step5BaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkStatus Step5RunDenseMlp(Step5State *s, const uint16_t *w_gate, const uint16_t *w_up, const uint16_t *w_down, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t elems = rows * STEP5_LOCAL_DENSE_INTER;
	if ( Step5Linear(w_gate, s->norm_bf16, s->dense_g_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_DENSE_INTER, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(w_up, s->norm_bf16, s->dense_u_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_DENSE_INTER, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_clamped_swiglu_bf16((elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->dense_g_bf16, s->dense_u_bf16, s->dense_g_bf16, elems, STEP5_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
		Step5Linear(w_down, s->dense_g_bf16, s->proj_bf16, rows, STEP5_LOCAL_DENSE_INTER, STEP5_HIDDEN, sms, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5MaybeAllReduce(Step5BaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkStatus Step5RunMoeMlp(Step5State *s, const Step5Layer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const CudaStageState *b = Step5BaseC(s);
	const uint32_t first_exp = b->tp_rank * STEP5_LOCAL_EXPERTS, sh_elems = rows * STEP5_LOCAL_SHARE_INTER;
	if ( Step5LinearF32(L->moe_gate, s->norm_bf16, s->router_logits_f32, rows, STEP5_HIDDEN, STEP5_EXPERTS, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_moe_route_f32(rows, 1u, 1u, 0u, 1u, stream, s->router_logits_f32, L->moe_router_bias, s->route_idx, s->route_wt, rows, STEP5_EXPERTS, STEP5_TOP_K, STEP5_ROUTE_SCALE, first_exp, STEP5_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
		Step5Linear(L->share_gate, s->norm_bf16, s->share_g_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_SHARE_INTER, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(L->share_up, s->norm_bf16, s->share_u_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_SHARE_INTER, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_clamped_swiglu_bf16((sh_elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->share_g_bf16, s->share_u_bf16, s->share_g_bf16, sh_elems, STEP5_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
		Step5Linear(L->share_down, s->share_g_bf16, s->share_out_bf16, rows, STEP5_LOCAL_SHARE_INTER, STEP5_HIDDEN, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkGpuError w13_err = L->is_fp8_moe != 0u
		? Step5Skl2_step5_moe_fp8_b128_w1w3(rows * STEP5_TOP_K, (STEP5_MOE_INTER + 31u) / 32u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale, s->norm_bf16, s->route_idx, s->moe_inter_bf16, rows, STEP5_LOCAL_EXPERTS, STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER, STEP5_SWIGLU_LIMIT)
		: Step5Skl2_step5_moe_bf16_w1w3(rows * STEP5_TOP_K, (STEP5_MOE_INTER + 31u) / 32u, 1u, 0u, 1u, stream, L->moe_w1, L->moe_w3, s->norm_bf16, s->route_idx, s->moe_inter_bf16, rows, STEP5_LOCAL_EXPERTS, STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER, STEP5_SWIGLU_LIMIT);
	const SparkGpuError w2_err = w13_err != SPARK_GPU_SUCCESS ? w13_err : (L->is_fp8_moe != 0u
		? Step5Skl2_step5_moe_fp8_b128_w2_acc(rows, (STEP5_HIDDEN + 15u) / 16u, 1u, 0u, 1u, stream, L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx, s->route_wt, s->share_out_bf16, s->proj_bf16, rows, STEP5_LOCAL_EXPERTS, STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER)
		: Step5Skl2_step5_moe_bf16_w2_acc(rows, (STEP5_HIDDEN + 15u) / 16u, 1u, 0u, 1u, stream, L->moe_w2, s->moe_inter_bf16, s->route_idx, s->route_wt, s->share_out_bf16, s->proj_bf16, rows, STEP5_LOCAL_EXPERTS, STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER));
	if ( w2_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5MaybeAllReduce(b, s->proj_bf16, rows, stream);
}

static inline SparkStatus Step5StepBegin(void *model, const SparkStageRunnerStep *step, void *frame_ptr, void *stream_ptr)
{
	Step5State *s = (Step5State *)model; Step5Frame *f = (Step5Frame *)frame_ptr;
	const CudaStageState *b = Step5BaseC(s); SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !step || !step->hidden_bf16 || !step->positions || !step->context_length || !step->sequence_of_row ||
		step->rows == 0u || step->rows > b->max_rows || step->sequences == 0u || step->sequences > b->slots || b->kv_attached == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( s->rope_uploaded == 0u ) {
		if ( SparkGpuMemcpyAsync(s->inv_freq_sliding, s->h_sl, sizeof(s->h_sl), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->inv_freq_full, s->h_fu, sizeof(s->h_fu), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->inv_freq_index, s->h_ix, sizeof(s->h_ix), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->rope_uploaded = 1u; }
	f->step = step; const uint32_t elems = step->rows * STEP5_HIDDEN;
	if ( Step5Skl2_step5_bf16_to_f32(((elems >> 2u) + 255u) / 256u, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->hidden_f32, elems) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5StepLayer(void *model, void *frame_ptr, uint32_t layer, void *stream_ptr)
{
	Step5State *s = (Step5State *)model; const SparkStageRunnerStep *step = ((Step5Frame *)frame_ptr)->step;
	const Step5Layer *L = &s->layers[layer]; SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = step->rows, elems = rows * STEP5_HIDDEN;
	if ( Step5Skl2_step5_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, s->hidden_f32, L->attn.attn_norm, s->norm_bf16, rows, STEP5_HIDDEN, STEP5_EPSILON, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = Step5RunAttention(s, L, step, layer, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( Step5Skl2_step5_add_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->proj_bf16, L->attn.mlp_norm, s->hidden_f32, s->norm_bf16, rows, STEP5_HIDDEN, STEP5_EPSILON) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = L->is_dense != 0u ? Step5RunDenseMlp(s, L->dense_gate, L->dense_up, L->dense_down, rows, step->multiprocessors, stream) : Step5RunMoeMlp(s, L, rows, step->multiprocessors, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( Step5Skl2_step5_add_f32_bf16(((elems >> 2u) + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->proj_bf16, s->hidden_f32, elems) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpRingResetTags(const Step5State *s, uint32_t seq_slot, SparkGpuStream stream)
{
	if ( !s->mtp_ring_tags ) return SPARK_STATUS_OK;
	const uint64_t layer_tags = (uint64_t)Step5BaseC(s)->slots * STEP5_SLIDING_WINDOW;
	for ( uint32_t m = 0u; m < s->mtp_layers; ++m )
		if ( SparkGpuMemsetAsync(s->mtp_ring_tags + (uint64_t)m * layer_tags + (uint64_t)seq_slot * STEP5_SLIDING_WINDOW, 0, (size_t)STEP5_SLIDING_WINDOW * sizeof(uint32_t), stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpRestoreRejected(Step5State *s, uint32_t seq_slot, SparkGpuStream stream)
{
	if ( !s->mtp_restore_mask || s->mtp_restore_mask[seq_slot] == 0u ) return SPARK_STATUS_OK;
	const uint64_t slots = Step5BaseC(s)->slots, slot_elems = (uint64_t)STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM;
	const uint64_t kv_layer = slots * STEP5_SLIDING_WINDOW * slot_elems, tag_layer = slots * STEP5_SLIDING_WINDOW;
	for ( uint32_t m = 0u; m < s->mtp_layers; ++m )
	{
		if ( (s->mtp_restore_mask[seq_slot] & (1u << m)) == 0u ) continue;
		const uint32_t rslot = s->mtp_backup_slot[seq_slot * STEP5_MTP_LAYERS + m];
		const uint64_t bidx = (uint64_t)seq_slot * s->mtp_layers + m;
		const uint64_t t_off = (uint64_t)m * tag_layer + (uint64_t)seq_slot * STEP5_SLIDING_WINDOW + rslot;
		const uint64_t k_off = (uint64_t)m * kv_layer + ((uint64_t)seq_slot * STEP5_SLIDING_WINDOW + rslot) * slot_elems;
		if ( SparkGpuMemcpyAsync(s->mtp_ring_kv + k_off, s->mtp_kv_backup + bidx * slot_elems, (size_t)(slot_elems * sizeof(uint16_t)), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->mtp_ring_tags + t_off, s->mtp_tag_backup + bidx, sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	s->mtp_restore_mask[seq_slot] = 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5RunMtpLayer(Step5State *s, uint32_t m_idx, uint32_t rows, const float *prev_h, const uint32_t *tok_u32,
	const uint32_t *seq_u32, const uint32_t *pos_u32, const uint32_t *ctx_u32, uint32_t sms, SparkGpuStream stream)
{
	const CudaStageState *b = Step5BaseC(s);
	const Step5MtpLayer *M = &s->mtp[m_idx];
	const uint32_t vocab_off = b->tp_rank * STEP5_LOCAL_VOCAB, elems = rows * STEP5_HIDDEN;
	const uint64_t ring_layer_stride = (uint64_t)b->slots * STEP5_SLIDING_WINDOW * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM;
	const uint64_t tag_layer_stride = (uint64_t)b->slots * STEP5_SLIDING_WINDOW;
	uint16_t *ring_kv = s->mtp_ring_kv + (uint64_t)m_idx * ring_layer_stride;
	uint32_t *ring_tags = s->mtp_ring_tags != 0 ? s->mtp_ring_tags + (uint64_t)m_idx * tag_layer_stride : 0;
	if ( Step5Skl2_step5_embed_gather_shard(rows, 1u, 1u, 0u, 1u, stream, s->embed_tokens, tok_u32, s->mtp_emb_bf16, rows, STEP5_HIDDEN, vocab_off, STEP5_LOCAL_VOCAB) != SPARK_GPU_SUCCESS ||
		Step5MaybeAllReduce(b, s->mtp_emb_bf16, rows, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_mtp_norm_concat_bf16(rows, 1u, 1u, 0u, 1u, stream, s->mtp_emb_bf16, prev_h, M->enorm, M->hnorm, s->mtp_eh_in_bf16, rows, STEP5_HIDDEN, STEP5_EPSILON) != SPARK_GPU_SUCCESS ||
		Step5Linear(M->eh_proj, s->mtp_eh_in_bf16, s->proj_bf16, rows, 2u * STEP5_HIDDEN, STEP5_HIDDEN, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_bf16_to_f32(((elems >> 2u) + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->proj_bf16, s->mtp_h_f32, elems) != SPARK_GPU_SUCCESS ||
		Step5Skl2_step5_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, s->mtp_h_f32, M->attn.attn_norm, s->norm_bf16, rows, STEP5_HIDDEN, STEP5_EPSILON, 0u) != SPARK_GPU_SUCCESS ||
		Step5Linear(M->attn.q_proj, s->norm_bf16, s->q_bf16, rows, STEP5_HIDDEN, STEP5_Q_WIDTH, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(M->attn.k_proj, s->norm_bf16, s->k_bf16, rows, STEP5_HIDDEN, STEP5_KV_WIDTH, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(M->attn.v_proj, s->norm_bf16, s->v_bf16, rows, STEP5_HIDDEN, STEP5_KV_WIDTH, sms, stream) != SPARK_STATUS_OK ||
		Step5Linear(M->attn.g_proj, s->norm_bf16, s->gate_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_Q_HEADS, sms, stream) != SPARK_STATUS_OK ||
		Step5Skl2_step5_qknorm_rope_192(rows, STEP5_LOCAL_Q_HEADS + STEP5_LOCAL_KV_HEADS, 1u, 0u, 1u, stream, s->q_bf16, s->k_bf16, M->attn.q_norm, M->attn.k_norm, s->inv_freq_sliding, pos_u32, rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, STEP5_ROPE_SLIDING_HALF, STEP5_EPSILON) != SPARK_GPU_SUCCESS ||
		Step5Skl2_step5_kv_ring_store_192(rows, 1u, 1u, 0u, 1u, stream, ring_kv, ring_tags, s->k_bf16, s->v_bf16, seq_u32, pos_u32, rows, STEP5_LOCAL_KV_HEADS, STEP5_SLIDING_WINDOW) != SPARK_GPU_SUCCESS ||
		Step5Skl2_step5_ring_swa_attn_192(rows, STEP5_LOCAL_Q_HEADS, 1u, 0u, 1u, stream, ring_kv, ring_tags, s->q_bf16, s->gate_bf16, seq_u32, ctx_u32, pos_u32, s->attn_out_bf16, rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, STEP5_SLIDING_WINDOW, STEP5_QK_SCALE) != SPARK_GPU_SUCCESS ||
		Step5Linear(M->attn.o_proj, s->attn_out_bf16, s->proj_bf16, rows, STEP5_Q_WIDTH, STEP5_HIDDEN, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = Step5MaybeAllReduce(b, s->proj_bf16, rows, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( Step5Skl2_step5_add_rmsnorm_f32_to_bf16(rows, 1u, 1u, 0u, 1u, stream, s->mtp_h_f32, s->proj_bf16, M->attn.mlp_norm, s->mtp_h_f32, s->norm_bf16, rows, STEP5_HIDDEN, STEP5_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = Step5RunDenseMlp(s, M->dense_gate, M->dense_up, M->dense_down, rows, sms, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( Step5Skl2_step5_add_f32_bf16(((elems >> 2u) + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->mtp_h_f32, s->proj_bf16, s->mtp_h_f32, elems) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5StepEnd(void *model, void *frame_ptr, SparkStatus status, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const SparkStageRunnerStep *step = ((Step5Frame *)frame_ptr)->step;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( s->mtp_layers > 0u ) {
		if ( SparkGpuMemcpyAsync(s->mtp_anchor_f32, s->hidden_f32, (size_t)((uint64_t)step->rows * STEP5_HIDDEN * sizeof(float)), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s->mtp_anchor_rows = step->rows;
		if ( step->commit != 0u && step->tree == 0u && step->sequences == 1u && step->token_ids != 0 && step->rows > 1u ) {
			const uint32_t seq_slot = step->host_sequence_of_row != 0 ? step->host_sequence_of_row[0] : step->gather_sequence;
			if ( seq_slot < Step5BaseC(s)->slots && (status = Step5MtpRestoreRejected(s, seq_slot, stream)) != SPARK_STATUS_OK ) return status;
			const float *prev_h = s->mtp_anchor_f32;
			for ( uint32_t m = 0u; m < s->mtp_layers && step->rows > m + 1u; ++m ) {
				status = Step5RunMtpLayer(s, m, step->rows - (m + 1u), prev_h, step->token_ids + m + 1u, step->sequence_of_row + m, step->positions + m, step->context_length, step->multiprocessors, stream);
				if ( status != SPARK_STATUS_OK ) return status;
				prev_h = s->mtp_h_f32; } } }
	if ( Step5Skl2_step5_rmsnorm_f32_to_bf16(step->rows, 1u, 1u, 0u, 1u, stream, s->hidden_f32, s->head_norm, step->hidden_bf16, step->rows, STEP5_HIDDEN, STEP5_EPSILON, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus Step5Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream_ptr)
{
	Step5Frame frame;
	SparkStatus st = Step5StepBegin(model, step, &frame, stream_ptr);
	for ( uint32_t l = 0u; st == SPARK_STATUS_OK && l < STEP5_LAYERS; ++l ) st = Step5StepLayer(model, &frame, l, stream_ptr);
	return Step5StepEnd(model, &frame, st, stream_ptr);
}

static inline SparkStatus Step5KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const CudaStageState *b = Step5BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const SparkStatus st = CudaStageKeepRowsCheck(b, step, kept);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( step->tree != 0u )
		return CudaStageKeepMoveViewsC(STEP5_PAGE_SLOTS, STEP5_KV_PAGE_BYTES, STEP5_KV_SLOT_BYTES, b, s->kv_views, STEP5_LAYERS, 2u * STEP5_KV_WIDTH, STEP5_VERIFY_ROWS, step, kept, stream, false);
	return CudaStageLaunched();
}

static inline SparkStatus Step5MtpDraftImpl(void *model, const SparkStep5MtpDraftRequest *req, SparkStep5MtpDraftResult *out, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const CudaStageState *b = Step5BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !req || !out || s->mtp_layers == 0u || req->sequence_slot >= b->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	const uint32_t count = req->draft_count < s->mtp_layers ? req->draft_count : s->mtp_layers;
	if ( count == 0u ) return SPARK_STATUS_OK;
	const uint32_t vocab_off = b->tp_rank * STEP5_LOCAL_VOCAB, anc_row = s->mtp_anchor_rows > 0u ? s->mtp_anchor_rows - 1u : 0u;
	const float *prev_h = req->anchor_hidden_f32 != 0 ? req->anchor_hidden_f32 : (s->mtp_anchor_f32 != 0 ? s->mtp_anchor_f32 + (uint64_t)anc_row * STEP5_HIDDEN : 0);
	if ( !prev_h ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = SPARK_STATUS_OK;
	if ( s->mtp_ring_pos != 0 && req->anchor_position < s->mtp_ring_pos[req->sequence_slot] )
	{ if ( s->mtp_restore_mask != 0 ) s->mtp_restore_mask[req->sequence_slot] = 0u; s->mtp_ring_pos[req->sequence_slot] = 0u; st = Step5MtpRingResetTags(s, req->sequence_slot, stream); }
	else st = Step5MtpRestoreRejected(s, req->sequence_slot, stream);
	const uint64_t slots = b->slots, slot_elems = (uint64_t)STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM;
	const uint64_t kv_layer = slots * STEP5_SLIDING_WINDOW * slot_elems, tag_layer = slots * STEP5_SLIDING_WINDOW;
	uint32_t cur_tok = req->anchor_token, cur_pos = req->anchor_position;
	s->h_mtp_seq = req->sequence_slot;
	if ( st == SPARK_STATUS_OK && SparkGpuMemcpyAsync(s->mtp_seq_u32, &s->h_mtp_seq, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t m = 0u; m < count && st == SPARK_STATUS_OK; ++m )
	{
		const Step5MtpLayer *M = &s->mtp[m];
		const uint32_t rslot = cur_pos % STEP5_SLIDING_WINDOW;
		const uint64_t bidx = (uint64_t)req->sequence_slot * s->mtp_layers + m;
		const uint64_t t_off = (uint64_t)m * tag_layer + (uint64_t)req->sequence_slot * STEP5_SLIDING_WINDOW + rslot;
		const uint64_t k_off = (uint64_t)m * kv_layer + ((uint64_t)req->sequence_slot * STEP5_SLIDING_WINDOW + rslot) * slot_elems;
		s->h_mtp_tok = cur_tok; s->h_mtp_pos = cur_pos; s->h_mtp_ctx = cur_pos + 1u;
		if ( s->mtp_restore_mask != 0 && s->mtp_kv_backup != 0 && s->mtp_tag_backup != 0 )
		{
			if ( SparkGpuMemcpyAsync(s->mtp_kv_backup + bidx * slot_elems, s->mtp_ring_kv + k_off, (size_t)(slot_elems * sizeof(uint16_t)), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(s->mtp_tag_backup + bidx, s->mtp_ring_tags + t_off, sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) { st = SPARK_STATUS_INTERNAL_ERROR; break; }
			s->mtp_backup_slot[req->sequence_slot * STEP5_MTP_LAYERS + m] = rslot;
			s->mtp_restore_mask[req->sequence_slot] |= (1u << m);
		}
		if ( SparkGpuMemcpyAsync(s->mtp_tok_u32, &s->h_mtp_tok, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->mtp_pos_u32, &s->h_mtp_pos, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->mtp_ctx_u32 + req->sequence_slot, &s->h_mtp_ctx, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) { st = SPARK_STATUS_INTERNAL_ERROR; break; }
		if ( (st = Step5RunMtpLayer(s, m, 1u, prev_h, s->mtp_tok_u32, s->mtp_seq_u32, s->mtp_pos_u32, s->mtp_ctx_u32, req->multiprocessors, stream)) != SPARK_STATUS_OK ) break;
		if ( Step5Skl2_step5_rmsnorm_f32_to_bf16(1u, 1u, 1u, 0u, 1u, stream, s->mtp_h_f32, M->head_norm, s->norm_bf16, 1u, STEP5_HIDDEN, STEP5_EPSILON, 1u) != SPARK_GPU_SUCCESS ||
			Step5LinearF32(M->head_output, s->norm_bf16, s->mtp_logits_f32, 1u, STEP5_HIDDEN, STEP5_LOCAL_VOCAB, req->multiprocessors, stream) != SPARK_STATUS_OK ||
			Step5Skl2_step5_argmax_f32(1u, 1u, 1u, 0u, 1u, stream, s->mtp_logits_f32, s->mtp_tok_u32, s->mtp_val_f32, 1u, STEP5_LOCAL_VOCAB, vocab_off) != SPARK_GPU_SUCCESS )
			{ st = SPARK_STATUS_INTERNAL_ERROR; break; }
		if ( STEP5_TP > 1u )
		{
			if ( HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_pack_pdl_f32_u32, 1u, 1u, 256u, 0u, stream, SG_P(s->mtp_val_f32), SG_P(s->mtp_tok_u32), SG_P(s->mtp_maxloc_u64), SG_U32(1u)) != SPARK_GPU_SUCCESS ||
				(st = CudaStageRound(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64, 1u, 0u, s->mtp_maxloc_u64, s->mtp_maxloc_u64)) != SPARK_STATUS_OK ||
				HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_unpack_pdl_u64, 1u, 1u, 256u, 0u, stream, SG_P(s->mtp_maxloc_u64), SG_P(s->mtp_tok_u32), SG_P(s->mtp_val_f32), SG_U32(1u)) != SPARK_GPU_SUCCESS )
				{ if ( st == SPARK_STATUS_OK ) st = SPARK_STATUS_INTERNAL_ERROR; break; }
		}
		if ( SparkGpuMemcpyAsync(&out->draft_tokens[m], s->mtp_tok_u32, sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(&out->draft_scores[m], s->mtp_val_f32, sizeof(float), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
			{ st = SPARK_STATUS_INTERNAL_ERROR; break; }
		out->drafted_count = m + 1u;
		cur_tok = out->draft_tokens[m]; cur_pos += 1u; prev_h = s->mtp_h_f32;
	}
	if ( st != SPARK_STATUS_OK ) { (void)SparkGpuStreamSynchronize(stream); return st; }
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpVerifyImpl(void *model, uint32_t seq_slot, uint32_t anchor_pos, const uint32_t *draft_tokens,
	const uint32_t *target_tokens, uint32_t draft_count, SparkStep5MtpVerifyResult *out)
{
	Step5State *s = (Step5State *)model;
	if ( !s || !draft_tokens || !target_tokens || !out || seq_slot >= Step5BaseC(s)->slots || draft_count > STEP5_MTP_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t accepted = 0u;
	while ( accepted < draft_count && draft_tokens[accepted] == target_tokens[accepted] ) ++accepted;
	out->accepted_count = accepted; out->bonus_token = target_tokens[accepted]; out->next_position = anchor_pos + accepted + 1u;
	if ( s->mtp_ring_pos != 0 ) s->mtp_ring_pos[seq_slot] = out->next_position;
	if ( s->mtp_restore_mask != 0 && draft_count > 0u ) s->mtp_restore_mask[seq_slot] &= ~((1u << (accepted + 1u)) - 1u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpResetImpl(void *model, uint32_t seq_slot, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const CudaStageState *b = Step5BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || seq_slot >= b->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( s->mtp_ring_pos != 0 ) s->mtp_ring_pos[seq_slot] = 0u;
	if ( s->mtp_restore_mask != 0 ) s->mtp_restore_mask[seq_slot] = 0u;
	if ( s->mtp_layers == 0u || !s->mtp_ring_kv ) return SPARK_STATUS_OK;
	const uint64_t slot_elems = (uint64_t)STEP5_SLIDING_WINDOW * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM, layer_elems = (uint64_t)b->slots * slot_elems;
	for ( uint32_t m = 0u; m < s->mtp_layers; ++m )
		if ( SparkGpuMemsetAsync(s->mtp_ring_kv + (uint64_t)m * layer_elems + (uint64_t)seq_slot * slot_elems, 0, (size_t)(slot_elems * sizeof(uint16_t)), stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5MtpRingResetTags(s, seq_slot, stream);
}

static inline uint32_t Step5Accepts(const SparkStageRunnerConfiguration *cfg)
{ return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u; }

static inline SparkStatus Step5ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Step5State *s = (Step5State *)model;
	const CudaStagePackCheck checks[] = { { "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", STEP5_HIDDEN },
		{ "layers", STEP5_LAYERS }, { "vocab", STEP5_VOCAB }, { "experts", STEP5_EXPERTS }, { "top_k", STEP5_TOP_K },
		{ "intermediate", STEP5_DENSE_INTER }, { "moe_intermediate", STEP5_MOE_INTER } };
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(STEP5_TAG, &s->pack_state.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	s->mtp_layers = 0u; (void)SparkNamedPackConfigU32(&s->pack_state.pack, "mtp_layers", &s->mtp_layers);
	if ( s->mtp_layers > STEP5_MTP_LAYERS ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const uint32_t slots = Step5BaseC(s)->slots;
	s->csa_max_regions = slots <= 4u ? 16384u : (slots <= 16u ? 4096u : 1024u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5HeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	Step5State *s = (Step5State *)model;
	geometry->tree_verify = 1u; geometry->head_prenormed = 1u; geometry->logit_softcap = 0.0f; geometry->logit_scale = 1.0f; geometry->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	return CudaStageHeadCheckC(STEP5_TAG, &s->pack_state.pack, STEP5_TP, STEP5_VOCAB, STEP5_HIDDEN, geometry, false, false, true);
}

static inline uint32_t Step5RecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const Step5State *s = (const Step5State *)model;
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->csa_tail_ring, (uint64_t)STEP5_CSA_TAIL_RING_CAP * 2u * STEP5_PROXY_DIM * sizeof(uint16_t), STEP5_CSA_LAYERS };
	parts[1] = (CudaStageRecurrent){ s->csa_summary_fp8, (uint64_t)s->csa_max_regions * STEP5_PROXY_DIM, STEP5_CSA_LAYERS };
	if ( s->mtp_layers == 0u ) return 2u;
	parts[2] = (CudaStageRecurrent){ (uint8_t *)s->mtp_ring_kv, (uint64_t)STEP5_SLIDING_WINDOW * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM * sizeof(uint16_t), s->mtp_layers };
	parts[3] = (CudaStageRecurrent){ (uint8_t *)s->mtp_ring_tags, (uint64_t)STEP5_SLIDING_WINDOW * sizeof(uint32_t), s->mtp_layers };
	return 4u;
}

static inline uint64_t Step5PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Step5State *s = (Step5State *)model;
	const uint64_t rows = Step5BaseC(s)->max_rows, slots = Step5BaseC(s)->slots, H = STEP5_HIDDEN, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t rf = rows * H * b4, rb = rows * H * b2, rtk = rows * STEP5_TOP_K, rg = rows * STEP5_LOCAL_KV_HEADS;
	const uint64_t tail_b = lane == 0u ? (uint64_t)STEP5_CSA_LAYERS * slots * STEP5_CSA_TAIL_RING_CAP * 2u * STEP5_PROXY_DIM * b2 : 0u;
	const uint64_t sum_b = lane == 0u ? (uint64_t)STEP5_CSA_LAYERS * slots * s->csa_max_regions * STEP5_PROXY_DIM : 0u;
	const uint64_t mtp_kv_b = (lane == 0u && s->mtp_layers > 0u) ? (uint64_t)s->mtp_layers * slots * STEP5_SLIDING_WINDOW * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM * b2 : 0u;
	const uint64_t mtp_tag_b = (lane == 0u && s->mtp_layers > 0u) ? (uint64_t)s->mtp_layers * slots * STEP5_SLIDING_WINDOW * sizeof(uint32_t) : 0u;
	const uint64_t mtp_bkv_b = (lane == 0u && s->mtp_layers > 0u) ? (uint64_t)slots * s->mtp_layers * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM * b2 : 0u;
	const uint64_t mtp_btag_b = (lane == 0u && s->mtp_layers > 0u) ? (uint64_t)slots * s->mtp_layers * sizeof(uint32_t) : 0u;
	const uint64_t mtp_anc_b = (lane == 0u && s->mtp_layers > 0u) ? rf : 0u, mtp_h_b = s->mtp_layers > 0u ? rf : 0u;
	const uint64_t mtp_log_b = s->mtp_layers > 0u ? (uint64_t)STEP5_LOCAL_VOCAB * b4 : 0u;
	const CudaStageSlice plan[] = {
		{ (void **)&s->inv_freq_sliding, STEP5_ROPE_SLIDING_HALF * b4 }, { (void **)&s->inv_freq_full, STEP5_ROPE_FULL_HALF * b4 },
		{ (void **)&s->inv_freq_index, STEP5_ROPE_INDEX_HALF * b4 }, { (void **)&s->csa_tail_ring, tail_b },
		{ (void **)&s->csa_summary_fp8, sum_b }, { (void **)&s->mtp_ring_kv, mtp_kv_b }, { (void **)&s->mtp_ring_tags, mtp_tag_b },
		{ (void **)&s->mtp_kv_backup, mtp_bkv_b }, { (void **)&s->mtp_tag_backup, mtp_btag_b },
		{ (void **)&s->hidden_f32, rf }, { (void **)&s->mtp_anchor_f32, mtp_anc_b }, { (void **)&s->mtp_h_f32, mtp_h_b },
		{ (void **)&s->norm_bf16, rb }, { (void **)&s->q_bf16, rows * STEP5_Q_WIDTH * b2 },
		{ (void **)&s->k_bf16, rows * STEP5_KV_WIDTH * b2 }, { (void **)&s->v_bf16, rows * STEP5_KV_WIDTH * b2 },
		{ (void **)&s->gate_bf16, rows * STEP5_LOCAL_Q_HEADS * b2 }, { (void **)&s->attn_out_bf16, rows * STEP5_Q_WIDTH * b2 },
		{ (void **)&s->proj_bf16, rb }, { (void **)&s->dense_g_bf16, rows * STEP5_LOCAL_DENSE_INTER * b2 },
		{ (void **)&s->dense_u_bf16, rows * STEP5_LOCAL_DENSE_INTER * b2 }, { (void **)&s->share_g_bf16, rows * STEP5_LOCAL_SHARE_INTER * b2 },
		{ (void **)&s->share_u_bf16, rows * STEP5_LOCAL_SHARE_INTER * b2 }, { (void **)&s->share_out_bf16, rb },
		{ (void **)&s->router_logits_f32, rows * STEP5_EXPERTS * b4 }, { (void **)&s->route_idx, rtk * sizeof(uint32_t) },
		{ (void **)&s->route_wt, rtk * b4 }, { (void **)&s->moe_inter_bf16, rtk * STEP5_MOE_INTER * b2 },
		{ (void **)&s->indexer_q_bf16, rows * STEP5_LOCAL_INDEX_HEADS * STEP5_PROXY_DIM * b2 },
		{ (void **)&s->indexer_k_bf16, rows * STEP5_PROXY_DIM * b2 }, { (void **)&s->indexer_z_bf16, rows * STEP5_PROXY_DIM * b2 },
		{ (void **)&s->indexer_w_f32, rows * STEP5_LOCAL_INDEX_HEADS * b4 }, { (void **)&s->csa_scores_f32, rg * s->csa_max_regions * b4 },
		{ (void **)&s->csa_sel_regions, rg * STEP5_CSA_MAX_SEL * sizeof(uint32_t) }, { (void **)&s->csa_sel_counts, rg * sizeof(uint32_t) },
		{ (void **)&s->mtp_emb_bf16, s->mtp_layers > 0u ? rb : 0u }, { (void **)&s->mtp_eh_in_bf16, s->mtp_layers > 0u ? 2u * rb : 0u },
		{ (void **)&s->mtp_logits_f32, mtp_log_b }, { (void **)&s->mtp_val_f32, s->mtp_layers > 0u ? b4 : 0u },
		{ (void **)&s->mtp_maxloc_u64, s->mtp_layers > 0u ? sizeof(uint64_t) : 0u },
		{ (void **)&s->mtp_tok_u32, s->mtp_layers > 0u ? sizeof(uint32_t) : 0u }, { (void **)&s->mtp_seq_u32, s->mtp_layers > 0u ? sizeof(uint32_t) : 0u },
		{ (void **)&s->mtp_pos_u32, s->mtp_layers > 0u ? sizeof(uint32_t) : 0u }, { (void **)&s->mtp_ctx_u32, s->mtp_layers > 0u ? slots * sizeof(uint32_t) : 0u }
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus Step5UploadFn(void *model)
{
	Step5State *s = (Step5State *)model;
	Step5BuildInvFreq(s->h_sl, STEP5_ROPE_SLIDING_HALF, 10000.0, false);
	Step5BuildInvFreq(s->h_fu, STEP5_ROPE_FULL_HALF, 10000000.0, true);
	Step5BuildInvFreq(s->h_ix, STEP5_ROPE_INDEX_HALF, 10000000.0, true);
	s->rope_uploaded = 0u;
	if ( s->mtp_layers > 0u ) {
		const uint32_t slots = Step5BaseC(s)->slots;
		s->mtp_ring_pos = (uint32_t *)calloc((size_t)slots * (2u + STEP5_MTP_LAYERS), sizeof(uint32_t));
		if ( !s->mtp_ring_pos ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		s->mtp_restore_mask = s->mtp_ring_pos + slots; s->mtp_backup_slot = s->mtp_restore_mask + slots; }
	return SPARK_STATUS_OK;
}

static inline void Step5ReleaseFn(void *model)
{
	Step5State *s = (Step5State *)model;
	free(s->mtp_ring_pos); s->mtp_ring_pos = 0; s->mtp_restore_mask = 0; s->mtp_backup_slot = 0;
}

static inline void Step5AddAttnTensors(CudaStageTensors *t, Step5AttnWeights *a, bool is_csa)
{
	const uint64_t H = STEP5_HIDDEN, b2 = sizeof(uint16_t), b4 = sizeof(float);
	CudaStageTensorsAdd(t, "attn_norm", "f32", H * b4, (const void **)&a->attn_norm, 0u);
	CudaStageTensorsAdd(t, "mlp_norm", "f32", H * b4, (const void **)&a->mlp_norm, 0u);
	CudaStageTensorsAdd(t, "attn.q_proj", "bf16", (uint64_t)STEP5_Q_WIDTH * H * b2, (const void **)&a->q_proj, 0u);
	CudaStageTensorsAdd(t, "attn.k_proj", "bf16", (uint64_t)STEP5_KV_WIDTH * H * b2, (const void **)&a->k_proj, 0u);
	CudaStageTensorsAdd(t, "attn.v_proj", "bf16", (uint64_t)STEP5_KV_WIDTH * H * b2, (const void **)&a->v_proj, 0u);
	CudaStageTensorsAdd(t, "attn.g_proj", "bf16", (uint64_t)STEP5_LOCAL_Q_HEADS * H * b2, (const void **)&a->g_proj, 0u);
	CudaStageTensorsAdd(t, "attn.o_proj", "bf16", H * (uint64_t)STEP5_Q_WIDTH * b2, (const void **)&a->o_proj, 0u);
	CudaStageTensorsAdd(t, "attn.q_norm", "f32", STEP5_HEAD_DIM * b4, (const void **)&a->q_norm, 0u);
	CudaStageTensorsAdd(t, "attn.k_norm", "f32", STEP5_HEAD_DIM * b4, (const void **)&a->k_norm, 0u);
	if ( !is_csa ) return;
	CudaStageTensorsAdd(t, "attn.ssmax_s", "f32", STEP5_LOCAL_Q_HEADS * b4, (const void **)&a->ssmax_s, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_q", "bf16", (uint64_t)STEP5_LOCAL_INDEX_HEADS * STEP5_PROXY_DIM * H * b2, (const void **)&a->indexer_q, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_q_norm", "f32", STEP5_PROXY_DIM * b4, (const void **)&a->indexer_q_norm, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_k", "bf16", (uint64_t)STEP5_PROXY_DIM * H * b2, (const void **)&a->indexer_k, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_k_norm_w", "f32", STEP5_PROXY_DIM * b4, (const void **)&a->indexer_k_norm_w, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_k_norm_b", "f32", STEP5_PROXY_DIM * b4, (const void **)&a->indexer_k_norm_b, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_z", "bf16", (uint64_t)STEP5_PROXY_DIM * H * b2, (const void **)&a->indexer_z, 0u);
	CudaStageTensorsAdd(t, "attn.indexer_w", "bf16", (uint64_t)STEP5_LOCAL_INDEX_HEADS * H * b2, (const void **)&a->indexer_w, 0u);
}

static inline SparkStatus Step5GlobalTensorsFn(void *model, CudaStageTensors *t)
{
	Step5State *s = (Step5State *)model;
	CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)STEP5_HIDDEN * sizeof(float), (const void **)&s->head_norm, 0u);
	if ( s->mtp_layers > 0u ) CudaStageTensorsAdd(t, "embed", "bf16", (uint64_t)STEP5_LOCAL_VOCAB * STEP5_HIDDEN * sizeof(uint16_t), (const void **)&s->embed_tokens, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5LayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	Step5State *s = (Step5State *)model; Step5Layer *L = &s->layers[index];
	const uint64_t H = STEP5_HIDDEN, b2 = sizeof(uint16_t), b4 = sizeof(float);
	L->is_csa = Step5IsCsa(index) ? 1u : 0u; L->is_dense = Step5IsDenseMlp(index) ? 1u : 0u; L->is_fp8_moe = Step5IsFp8Moe(index) ? 1u : 0u;
	Step5AddAttnTensors(t, &L->attn, L->is_csa != 0u);
	if ( L->is_dense != 0u ) {
		CudaStageTensorsAdd(t, "mlp.gate_proj", "bf16", (uint64_t)STEP5_LOCAL_DENSE_INTER * H * b2, (const void **)&L->dense_gate, 0u);
		CudaStageTensorsAdd(t, "mlp.up_proj", "bf16", (uint64_t)STEP5_LOCAL_DENSE_INTER * H * b2, (const void **)&L->dense_up, 0u);
		CudaStageTensorsAdd(t, "mlp.down_proj", "bf16", H * (uint64_t)STEP5_LOCAL_DENSE_INTER * b2, (const void **)&L->dense_down, 0u);
		return SPARK_STATUS_OK; }
	CudaStageTensorsAdd(t, "moe.gate", "bf16", (uint64_t)STEP5_EXPERTS * H * b2, (const void **)&L->moe_gate, 0u);
	CudaStageTensorsAdd(t, "moe.router_bias", "f32", (uint64_t)STEP5_EXPERTS * b4, (const void **)&L->moe_router_bias, 0u);
	CudaStageTensorsAdd(t, "share.gate_proj", "bf16", (uint64_t)STEP5_LOCAL_SHARE_INTER * H * b2, (const void **)&L->share_gate, 0u);
	CudaStageTensorsAdd(t, "share.up_proj", "bf16", (uint64_t)STEP5_LOCAL_SHARE_INTER * H * b2, (const void **)&L->share_up, 0u);
	CudaStageTensorsAdd(t, "share.down_proj", "bf16", H * (uint64_t)STEP5_LOCAL_SHARE_INTER * b2, (const void **)&L->share_down, 0u);
	const uint64_t e13_rows = (uint64_t)STEP5_LOCAL_EXPERTS * STEP5_MOE_INTER, e2_rows = (uint64_t)STEP5_LOCAL_EXPERTS * H;
	if ( L->is_fp8_moe != 0u ) {
		const uint64_t s13_b = (uint64_t)STEP5_LOCAL_EXPERTS * (STEP5_MOE_INTER / 128u) * (H / 128u) * b4;
		const uint64_t s2_b = (uint64_t)STEP5_LOCAL_EXPERTS * (H / 128u) * (STEP5_MOE_INTER / 128u) * b4;
		CudaStageTensorsAdd(t, "moe.w1", "fp8_e4m3", e13_rows * H, (const void **)&L->moe_w1, 0u);
		CudaStageTensorsAdd(t, "moe.w1.scale", "f32", s13_b, (const void **)&L->moe_w1_scale, 0u);
		CudaStageTensorsAdd(t, "moe.w3", "fp8_e4m3", e13_rows * H, (const void **)&L->moe_w3, 0u);
		CudaStageTensorsAdd(t, "moe.w3.scale", "f32", s13_b, (const void **)&L->moe_w3_scale, 0u);
		CudaStageTensorsAdd(t, "moe.w2", "fp8_e4m3", e2_rows * STEP5_MOE_INTER, (const void **)&L->moe_w2, 0u);
		CudaStageTensorsAdd(t, "moe.w2.scale", "f32", s2_b, (const void **)&L->moe_w2_scale, 0u);
	} else {
		CudaStageTensorsAdd(t, "moe.w1", "bf16", e13_rows * H * b2, (const void **)&L->moe_w1, 0u);
		CudaStageTensorsAdd(t, "moe.w3", "bf16", e13_rows * H * b2, (const void **)&L->moe_w3, 0u);
		CudaStageTensorsAdd(t, "moe.w2", "bf16", e2_rows * STEP5_MOE_INTER * b2, (const void **)&L->moe_w2, 0u); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5Bind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
{
	const SparkStatus st = SparkGpuStageBind(model, lazy_pack, geometry);
	if ( st != SPARK_STATUS_OK ) return st;
	Step5State *s = (Step5State *)model; CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
	const uint64_t H = STEP5_HIDDEN, b2 = sizeof(uint16_t), b4 = sizeof(float);
	for ( uint32_t m = 0u; m < s->mtp_layers; ++m ) {
		Step5MtpLayer *M = &s->mtp[m]; CudaStageTensors t; char prefix[32];
		memset(&t, 0, sizeof(t)); snprintf(prefix, sizeof(prefix), "layers.%u.", STEP5_LAYERS + m);
		CudaStageTensorsAdd(&t, "mtp.enorm", "f32", H * b4, (const void **)&M->enorm, 0u);
		CudaStageTensorsAdd(&t, "mtp.hnorm", "f32", H * b4, (const void **)&M->hnorm, 0u);
		CudaStageTensorsAdd(&t, "mtp.eh_proj", "bf16", H * (2u * H) * b2, (const void **)&M->eh_proj, 0u);
		CudaStageTensorsAdd(&t, "mtp.head_norm", "f32", H * b4, (const void **)&M->head_norm, 0u);
		CudaStageTensorsAdd(&t, "mtp.head_output", "bf16", (uint64_t)STEP5_LOCAL_VOCAB * H * b2, (const void **)&M->head_output, 0u);
		Step5AddAttnTensors(&t, &M->attn, false);
		CudaStageTensorsAdd(&t, "mlp.gate_proj", "bf16", (uint64_t)STEP5_LOCAL_DENSE_INTER * H * b2, (const void **)&M->dense_gate, 0u);
		CudaStageTensorsAdd(&t, "mlp.up_proj", "bf16", (uint64_t)STEP5_LOCAL_DENSE_INTER * H * b2, (const void **)&M->dense_up, 0u);
		CudaStageTensorsAdd(&t, "mlp.down_proj", "bf16", H * (uint64_t)STEP5_LOCAL_DENSE_INTER * b2, (const void **)&M->dense_down, 0u);
		const SparkStatus mst = CudaStageBindTensorsC(STEP5_TAG, &ps->pack, lazy_pack, prefix, &t);
		if ( mst != SPARK_STATUS_OK ) return mst; }
	return SPARK_STATUS_OK;
}

static inline uint32_t Step5ReportFieldsFn(const void *model, CudaStageReportField *fields)
{ return CudaStageStandardReport(Step5BaseC((const Step5State *)model), fields, STEP5_MOE_INTER, 0u); }

static const CudaStageKvViewDesc kStep5Kv[] = {
	{ 0u, STEP5_LAYERS, 0u, STEP5_PAGE_SLOTS, STEP5_KV_PAGE_BYTES, STEP5_KV_SLOT_BYTES, 0u, offsetof(Step5State, kv_views), 0 }
};

static const SparkGpuStageSpec kStep5Spec = {
	STEP5_TAG, STEP5_REPORT_TAG, 0, STEP5_TP, STEP5_HIDDEN, STEP5_VOCAB, STEP5_LAYERS, STEP5_EPSILON, SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(Step5State),
	SPARK_STATUS_UNSUPPORTED, kStep5Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kStep5Kv),
	Step5Accepts, 0, Step5ConfigFn, 0, Step5PlanFn, Step5HeadFn, Step5GlobalTensorsFn, Step5LayerTensorsFn, 0, 0, 0, Step5UploadFn, Step5ReleaseFn, Step5RecurrentPartsFn,
	Step5ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Step5Open(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{ return SparkGpuStageOpen(&kStep5Spec, request, model, geometry); }
