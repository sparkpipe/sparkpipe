#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "inference/kernels/head_skl2.h"
#include "inference/kernels/kv_shard.h"
#include "inference/runner/stage_model_gpu.h"
#include "runtime/launch.h"
#include "skl2_step5_embedded.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_gpu_stage_ext.h"
#include "sparkpipe/spark_step5_preview_stage_model.h"
#include "sparkpipe/spark_weight_codec.h"

#define STEP5_TP SPARK_STEP5_PREVIEW_STAGE_TP_DEGREE
#define STEP5_HIDDEN SPARK_STEP5_PREVIEW_STAGE_HIDDEN
#define STEP5_LAYERS SPARK_STEP5_PREVIEW_STAGE_LAYERS
#define STEP5_MTP_LAYERS SPARK_STEP5_PREVIEW_STAGE_MTP_LAYERS
#define STEP5_VOCAB SPARK_STEP5_PREVIEW_STAGE_VOCAB
#define STEP5_LOCAL_VOCAB (STEP5_VOCAB / STEP5_TP)
#define STEP5_LOCAL_Q_HEADS (SPARK_STEP5_PREVIEW_STAGE_HEADS / STEP5_TP)
#define STEP5_LOCAL_KV_HEADS SPARK_STEP5_PREVIEW_STAGE_LOCAL_KV_HEADS
#define STEP5_HEAD_DIM SPARK_STEP5_PREVIEW_STAGE_HEAD_DIM
#define STEP5_Q_WIDTH (STEP5_LOCAL_Q_HEADS * STEP5_HEAD_DIM)
#define STEP5_KV_WIDTH (STEP5_LOCAL_KV_HEADS * STEP5_HEAD_DIM)
#define STEP5_DENSE_INTER 13824u
#define STEP5_LOCAL_DENSE (STEP5_DENSE_INTER / STEP5_TP)
#define STEP5_EXPERTS 352u
#define STEP5_LOCAL_EXPERTS (STEP5_EXPERTS / STEP5_TP)
#define STEP5_TOP_K 8u
#define STEP5_MOE_INTER 1536u
#define STEP5_LOCAL_SHARE (STEP5_MOE_INTER / STEP5_TP)
#define STEP5_WIN SPARK_STEP5_PREVIEW_STAGE_SLIDING_WINDOW
#define STEP5_CSA_LAYERS 23u
#define STEP5_PROXY_DIM 256u
#define STEP5_LOCAL_IDX_HEADS (STEP5_LOCAL_KV_HEADS * 4u)
#define STEP5_CSA_TOPK 512u
#define STEP5_CSA_TAIL_CAP 16u
#define STEP5_PAGE_SLOTS SPARK_STEP5_PREVIEW_STAGE_PAGE_SLOTS
#define STEP5_KV_SLOT_BYTES SPARK_STEP5_PREVIEW_STAGE_SLOT_BYTES
#define STEP5_KV_PAGE_BYTES (STEP5_KV_SLOT_BYTES * STEP5_PAGE_SLOTS)
#define STEP5_MAX_SLOTS 4096u
#define STEP5_EPS 1.0e-5f
#define STEP5_SWIGLU_LIM 7.0f
#define STEP5_QK_SCALE 0.07216878364870323f
#define STEP5_TAG "sparkpipe_step5_preview"
#define STEP5_NAME "step5-preview"
#define STEP5_REPORT_TAG "STEP5_PREVIEW-STATE"

typedef struct Step5AttnWeights
{
	const float *attn_norm, *mlp_norm, *q_norm, *k_norm, *ssmax_s;
	const uint16_t *q_proj, *k_proj, *v_proj, *g_proj, *o_proj;
	const uint16_t *indexer_q, *indexer_k, *indexer_z, *indexer_w;
	const float *indexer_q_norm, *indexer_k_norm_w, *indexer_k_norm_b;
} Step5AttnWeights;

typedef struct Step5Layer
{
	Step5AttnWeights attn;
	const uint16_t *dense_gate, *dense_up, *dense_down;
	const uint16_t *moe_gate, *share_gate, *share_up, *share_down;
	const float *moe_router_bias;
	const uint8_t *moe_w1, *moe_w3, *moe_w2;
	const float *moe_w1_scale, *moe_w3_scale, *moe_w2_scale;
	uint32_t is_dense, is_fp8_moe, is_csa;
} Step5Layer;

typedef struct Step5MtpLayer
{
	const float *enorm, *hnorm, *head_norm;
	const uint16_t *eh_proj, *head_output;
	Step5AttnWeights attn;
	const uint16_t *dense_gate, *dense_up, *dense_down;
} Step5MtpLayer;

typedef struct Step5State
{
	CudaStagePackState pack_state;
	uint32_t mtp_layers, csa_max_regions, mtp_anchor_rows, rope_uploaded;
	const uint16_t *embed_tokens;
	const float *head_norm;
	Step5Layer layers[STEP5_LAYERS];
	Step5MtpLayer mtp[STEP5_MTP_LAYERS];
	LmKvShardView kv_views[STEP5_LAYERS];
	float *inv_freq_sliding, *inv_freq_full, *inv_freq_index;
	float h_sl[96u], h_fu[32u], h_ix[16u];
	float *hidden_f32, *mtp_anchor_f32, *mtp_h_f32, *router_logits_f32, *route_wt;
	float *indexer_w_f32, *csa_scores_f32, *mtp_logits_f32, *mtp_val_f32;
	uint16_t *norm_bf16, *q_bf16, *k_bf16, *v_bf16, *gate_bf16, *attn_out_bf16, *proj_bf16;
	uint16_t *dense_g_bf16, *dense_u_bf16, *share_g_bf16, *share_u_bf16, *share_out_bf16, *moe_inter_bf16;
	uint16_t *indexer_q_bf16, *indexer_k_bf16, *indexer_z_bf16, *csa_tail_ring;
	uint16_t *mtp_ring_kv, *mtp_kv_backup, *mtp_emb_bf16, *mtp_eh_in_bf16;
	uint8_t *csa_summary_fp8;
	uint32_t *route_idx, *csa_sel_regions, *csa_sel_counts;
	uint32_t *mtp_tok_u32, *mtp_seq_u32, *mtp_pos_u32, *mtp_ctx_u32, *mtp_ring_tags, *mtp_tag_backup;
	uint32_t mtp_ring_pos[STEP5_MAX_SLOTS], mtp_restore_mask[STEP5_MAX_SLOTS];
	uint32_t mtp_backup_slot[STEP5_MAX_SLOTS * STEP5_MTP_LAYERS];
	uint64_t *mtp_maxloc_u64;
	uint32_t h_mtp_seq, h_mtp_tok, h_mtp_pos, h_mtp_ctx;
} Step5State;

typedef struct Step5Frame
{
	const SparkStageRunnerStep *step;
} Step5Frame;

typedef struct Step5MtpCall
{
	uint32_t m_idx, rows, sms;
	const float *prev_h;
	const uint32_t *tok_u32, *seq_u32, *pos_u32, *ctx_u32;
} Step5MtpCall;

static inline const CudaStageState *Step5BaseC(const Step5State *s)
{
	return &s->pack_state.base;
}

#define S5_K(FN, GX, GY, ...) \
	(Step5Skl2_step5_##FN((GX), (GY), 1u, 0u, 1u, stream, __VA_ARGS__) == SPARK_GPU_SUCCESS)

#define S5_L(W, SRC, DST, R, K_DIM, N_DIM) \
	(SgsLinear((W), (SRC), (DST), &(const SgsGemm){ (R), (K_DIM), (N_DIM), 0u, sms }, stream) == SPARK_STATUS_OK)

#define S5_LF(W, SRC, DST, R, K_DIM, N_DIM) \
	(SgsLinearOut((W), (SRC), (DST), &(const SgsGemm){ (R), (K_DIM), (N_DIM), 0u, sms }, stream) == SPARK_STATUS_OK)

static inline SparkStatus Step5AllReduce(const CudaStageState *b, uint16_t *buf, uint32_t rows, SparkGpuStream stream)
{
	return STEP5_TP <= 1u ? SPARK_STATUS_OK : CudaStageAllReduceSum(b, stream, buf, rows);
}

static inline SparkStatus Step5CsaPrep(
	Step5State *s, const Step5Layer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors;
	const uint32_t iq_w = STEP5_LOCAL_IDX_HEADS * STEP5_PROXY_DIM;
	if ( !S5_L(L->attn.indexer_q, s->norm_bf16, s->indexer_q_bf16, rows, STEP5_HIDDEN, iq_w) ||
	     !S5_L(L->attn.indexer_k, s->norm_bf16, s->indexer_k_bf16, rows, STEP5_HIDDEN, STEP5_PROXY_DIM) ||
	     !S5_L(L->attn.indexer_z, s->norm_bf16, s->indexer_z_bf16, rows, STEP5_HIDDEN, STEP5_PROXY_DIM) ||
	     !S5_LF(L->attn.indexer_w, s->norm_bf16, s->indexer_w_f32, rows, STEP5_HIDDEN, STEP5_LOCAL_IDX_HEADS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !S5_K(indexer_q_norm_rope, rows, STEP5_LOCAL_IDX_HEADS, s->indexer_q_bf16, L->attn.indexer_q_norm,
			s->inv_freq_index, step->positions, rows, STEP5_LOCAL_IDX_HEADS, 16u, STEP5_EPS) ||
	     !S5_K(indexer_k_ln_rope, rows, 1u, s->indexer_k_bf16, L->attn.indexer_k_norm_w, L->attn.indexer_k_norm_b,
			s->inv_freq_index, step->positions, rows, 1u, 16u, STEP5_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5CsaIndexer(
	Step5State *s, const Step5Layer *L, const SparkStageRunnerStep *step, uint32_t layer, SparkGpuStream stream)
{
	const SparkStatus st = Step5CsaPrep(s, L, step, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint32_t rows = step->rows, csa_l = layer / 4u, rg_total = rows * STEP5_LOCAL_KV_HEADS;
	const uint64_t slots = Step5BaseC(s)->slots;
	uint16_t *tail_ring = s->csa_tail_ring + (uint64_t)csa_l * slots * STEP5_CSA_TAIL_CAP * 2u * STEP5_PROXY_DIM;
	uint8_t *summary_fp8 = s->csa_summary_fp8 + (uint64_t)csa_l * slots * s->csa_max_regions * STEP5_PROXY_DIM;
	if ( step->commit != 0u &&
	     !S5_K(csa_tail_update, step->sequences, 1u, s->indexer_k_bf16, s->indexer_z_bf16,
			step->sequence_row_begin, step->sequence_row_indices, step->positions, tail_ring, summary_fp8,
			step->sequences, STEP5_CSA_TAIL_CAP, s->csa_max_regions) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t max_hist = (step->context + 7u) / 8u;
	const uint32_t score_gy = max_hist > 0u ? (max_hist + 7u) / 8u : 1u;
	if ( !S5_K(indexer_score_regions, rg_total, score_gy, s->indexer_q_bf16, s->indexer_w_f32, summary_fp8,
			step->sequence_of_row, step->positions, s->csa_scores_f32, rows, STEP5_LOCAL_KV_HEADS, 4u,
			s->csa_max_regions, s->csa_max_regions, 0.5f) ||
	     !S5_K(indexer_topk_regions, rg_total, 1u, s->csa_scores_f32, step->positions,
			s->csa_sel_regions, s->csa_sel_counts, rows, STEP5_LOCAL_KV_HEADS, s->csa_max_regions, STEP5_CSA_TOPK) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5AttnQkv(
	Step5State *s, const Step5AttnWeights *a, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( !S5_L(a->q_proj, s->norm_bf16, s->q_bf16, rows, STEP5_HIDDEN, STEP5_Q_WIDTH) ||
	     !S5_L(a->k_proj, s->norm_bf16, s->k_bf16, rows, STEP5_HIDDEN, STEP5_KV_WIDTH) ||
	     !S5_L(a->v_proj, s->norm_bf16, s->v_bf16, rows, STEP5_HIDDEN, STEP5_KV_WIDTH) ||
	     !S5_L(a->g_proj, s->norm_bf16, s->gate_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_Q_HEADS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5RunAttn(
	Step5State *s, const Step5Layer *L, const SparkStageRunnerStep *step, uint32_t layer, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors;
	const bool is_csa = L->is_csa != 0u;
	SparkStatus st = Step5AttnQkv(s, &L->attn, rows, sms, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !S5_K(qknorm_rope_192, rows, STEP5_LOCAL_Q_HEADS + STEP5_LOCAL_KV_HEADS, s->q_bf16, s->k_bf16,
			L->attn.q_norm, L->attn.k_norm, is_csa ? s->inv_freq_full : s->inv_freq_sliding, step->positions,
			rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, is_csa ? 32u : 96u, STEP5_EPS) ||
	     !S5_K(kv_store_192, rows, 1u, &s->kv_views[layer], s->k_bf16, s->v_bf16, step->sequence_of_row,
			step->positions, rows, STEP5_LOCAL_KV_HEADS, STEP5_PAGE_SLOTS, STEP5_KV_SLOT_BYTES) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( is_csa )
	{
		st = Step5CsaIndexer(s, L, step, layer, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		if ( !S5_K(csa_sparse_attn_192, rows, STEP5_LOCAL_Q_HEADS, &s->kv_views[layer], s->q_bf16, s->gate_bf16,
				L->attn.ssmax_s, s->csa_sel_regions, s->csa_sel_counts, step->sequence_of_row, step->context_length,
				step->positions, s->attn_out_bf16, rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS,
				STEP5_CSA_TOPK + 1u, STEP5_PAGE_SLOTS, STEP5_KV_SLOT_BYTES, STEP5_QK_SCALE) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( !S5_K(swa_attn_192, rows, STEP5_LOCAL_Q_HEADS, &s->kv_views[layer], s->q_bf16, s->gate_bf16,
			(const float *)0, step->sequence_of_row, step->context_length, step->positions, s->attn_out_bf16,
			rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, STEP5_WIN, STEP5_PAGE_SLOTS,
			STEP5_KV_SLOT_BYTES, STEP5_QK_SCALE) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !S5_L(L->attn.o_proj, s->attn_out_bf16, s->proj_bf16, rows, STEP5_Q_WIDTH, STEP5_HIDDEN) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5AllReduce(Step5BaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkStatus Step5DenseBody(
	Step5State *s, const uint16_t * const w[3], uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t elems = rows * STEP5_LOCAL_DENSE;
	if ( !S5_L(w[0], s->norm_bf16, s->dense_g_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_DENSE) ||
	     !S5_L(w[1], s->norm_bf16, s->dense_u_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_DENSE) ||
	     !S5_K(clamped_swiglu_bf16, (elems + 255u) / 256u, 1u, s->dense_g_bf16, s->dense_u_bf16,
			s->dense_g_bf16, elems, STEP5_SWIGLU_LIM) ||
	     !S5_L(w[2], s->dense_g_bf16, s->proj_bf16, rows, STEP5_LOCAL_DENSE, STEP5_HIDDEN) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5AllReduce(Step5BaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkStatus Step5MoeExperts(Step5State *s, const Step5Layer *L, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t gy13 = STEP5_MOE_INTER / 32u, gy2 = STEP5_HIDDEN / 16u;
	if ( L->is_fp8_moe != 0u )
	{
		if ( !S5_K(moe_fp8_b128_w1w3, rows * STEP5_TOP_K, gy13, L->moe_w1, L->moe_w1_scale, L->moe_w3,
				L->moe_w3_scale, s->norm_bf16, s->route_idx, s->moe_inter_bf16, rows, STEP5_LOCAL_EXPERTS,
				STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER, STEP5_SWIGLU_LIM) ||
		     !S5_K(moe_fp8_b128_w2_acc, rows, gy2, L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx,
				s->route_wt, s->share_out_bf16, s->proj_bf16, rows, STEP5_LOCAL_EXPERTS,
				STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !S5_K(moe_bf16_w1w3, rows * STEP5_TOP_K, gy13, L->moe_w1, L->moe_w3, s->norm_bf16, s->route_idx,
			s->moe_inter_bf16, rows, STEP5_LOCAL_EXPERTS, STEP5_TOP_K, STEP5_HIDDEN,
			STEP5_MOE_INTER, STEP5_SWIGLU_LIM) ||
	     !S5_K(moe_bf16_w2_acc, rows, gy2, L->moe_w2, s->moe_inter_bf16, s->route_idx, s->route_wt,
			s->share_out_bf16, s->proj_bf16, rows, STEP5_LOCAL_EXPERTS, STEP5_TOP_K, STEP5_HIDDEN, STEP5_MOE_INTER) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MoeMlp(
	Step5State *s, const Step5Layer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const CudaStageState *b = Step5BaseC(s);
	const uint32_t first_exp = b->tp_rank * STEP5_LOCAL_EXPERTS, sh_elems = rows * STEP5_LOCAL_SHARE;
	if ( !S5_LF(L->moe_gate, s->norm_bf16, s->router_logits_f32, rows, STEP5_HIDDEN, STEP5_EXPERTS) ||
	     !S5_K(moe_route_f32, rows, 1u, s->router_logits_f32, L->moe_router_bias, s->route_idx, s->route_wt,
			rows, STEP5_EXPERTS, STEP5_TOP_K, 3.0f, first_exp, STEP5_LOCAL_EXPERTS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !S5_L(L->share_gate, s->norm_bf16, s->share_g_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_SHARE) ||
	     !S5_L(L->share_up, s->norm_bf16, s->share_u_bf16, rows, STEP5_HIDDEN, STEP5_LOCAL_SHARE) ||
	     !S5_K(clamped_swiglu_bf16, (sh_elems + 255u) / 256u, 1u, s->share_g_bf16, s->share_u_bf16,
			s->share_g_bf16, sh_elems, STEP5_SWIGLU_LIM) ||
	     !S5_L(L->share_down, s->share_g_bf16, s->share_out_bf16, rows, STEP5_LOCAL_SHARE, STEP5_HIDDEN) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = Step5MoeExperts(s, L, rows, stream);
	return st == SPARK_STATUS_OK ? Step5AllReduce(b, s->proj_bf16, rows, stream) : st;
}

static inline SparkStatus Step5StepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_ptr, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	Step5Frame *f = (Step5Frame *)frame_ptr;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !f || !SgsValidStep(Step5BaseC(s), step, true, true) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( s->rope_uploaded == 0u )
	{
		if ( !SgsCopyH2D(s->inv_freq_sliding, s->h_sl, sizeof(s->h_sl), stream) ||
		     !SgsCopyH2D(s->inv_freq_full, s->h_fu, sizeof(s->h_fu), stream) ||
		     !SgsCopyH2D(s->inv_freq_index, s->h_ix, sizeof(s->h_ix), stream) )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->rope_uploaded = 1u;
	}
	f->step = step;
	const uint32_t elems = step->rows * STEP5_HIDDEN;
	if ( !S5_K(bf16_to_f32, ((elems >> 2u) + 255u) / 256u, 1u, step->hidden_bf16, s->hidden_f32, elems) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5StepLayer(void *model, void *frame_ptr, uint32_t layer, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const SparkStageRunnerStep *step = ((Step5Frame *)frame_ptr)->step;
	const Step5Layer *L = &s->layers[layer];
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = step->rows, elems = rows * STEP5_HIDDEN;
	if ( !S5_K(rmsnorm_f32_to_bf16, rows, 1u, s->hidden_f32, L->attn.attn_norm, s->norm_bf16,
			rows, STEP5_HIDDEN, STEP5_EPS, 0u) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = Step5RunAttn(s, L, step, layer, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !S5_K(add_rmsnorm_f32_to_bf16, rows, 1u, s->hidden_f32, s->proj_bf16, L->attn.mlp_norm,
			s->hidden_f32, s->norm_bf16, rows, STEP5_HIDDEN, STEP5_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint16_t * const dw[3] = { L->dense_gate, L->dense_up, L->dense_down };
	st = L->is_dense != 0u
		? Step5DenseBody(s, dw, rows, step->multiprocessors, stream)
		: Step5MoeMlp(s, L, rows, step->multiprocessors, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !S5_K(add_f32_bf16, ((elems >> 2u) + 255u) / 256u, 1u, s->hidden_f32, s->proj_bf16, s->hidden_f32, elems) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5ResetTags(const Step5State *s, uint32_t seq_slot, SparkGpuStream stream)
{
	if ( !s->mtp_ring_tags || s->mtp_layers == 0u )
		return SPARK_STATUS_OK;
	const size_t sb = (size_t)STEP5_WIN * sizeof(uint32_t);
	return SgsZeroRingLayers((uint8_t *)(s->mtp_ring_tags + (uint64_t)seq_slot * STEP5_WIN),
		(uint64_t)Step5BaseC(s)->slots * sb, sb, s->mtp_layers, stream);
}

static inline SparkStatus Step5CopyRingSlot(
	Step5State *s, uint32_t seq_slot, uint32_t m, bool restore, SparkGpuStream stream)
{
	const uint32_t rslot = s->mtp_backup_slot[seq_slot * STEP5_MTP_LAYERS + m];
	const uint64_t slots = Step5BaseC(s)->slots, se = (uint64_t)STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM;
	const uint64_t bidx = (uint64_t)seq_slot * s->mtp_layers + m;
	uint32_t *rt = s->mtp_ring_tags + ((uint64_t)m * slots + seq_slot) * STEP5_WIN + rslot;
	uint16_t *rk = s->mtp_ring_kv + (((uint64_t)m * slots + seq_slot) * STEP5_WIN + rslot) * se;
	uint32_t *bt = s->mtp_tag_backup + bidx;
	uint16_t *bk = s->mtp_kv_backup + bidx * se;
	if ( !SgsCopyD2D(restore ? rk : bk, restore ? bk : rk, (size_t)(se * sizeof(uint16_t)), stream) ||
	     !SgsCopyD2D(restore ? rt : bt, restore ? bt : rt, sizeof(uint32_t), stream) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5RestoreSlot(Step5State *s, uint32_t seq_slot, SparkGpuStream stream)
{
	if ( s->mtp_restore_mask[seq_slot] == 0u )
		return SPARK_STATUS_OK;
	for ( uint32_t m = 0u; m < s->mtp_layers; ++m )
	{
		if ( (s->mtp_restore_mask[seq_slot] & (1u << m)) == 0u )
			continue;
		const SparkStatus st = Step5CopyRingSlot(s, seq_slot, m, true, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	s->mtp_restore_mask[seq_slot] = 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpAttn(Step5State *s, const Step5MtpCall *c, SparkGpuStream stream)
{
	const CudaStageState *b = Step5BaseC(s);
	const Step5MtpLayer *M = &s->mtp[c->m_idx];
	const uint32_t rows = c->rows, sms = c->sms;
	const uint64_t tag_str = (uint64_t)b->slots * STEP5_WIN;
	uint16_t *ring_kv = s->mtp_ring_kv + (uint64_t)c->m_idx * tag_str * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM;
	uint32_t *ring_tags = s->mtp_ring_tags != 0 ? s->mtp_ring_tags + (uint64_t)c->m_idx * tag_str : 0;
	const SparkStatus st = Step5AttnQkv(s, &M->attn, rows, sms, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !S5_K(qknorm_rope_192, rows, STEP5_LOCAL_Q_HEADS + STEP5_LOCAL_KV_HEADS, s->q_bf16, s->k_bf16,
			M->attn.q_norm, M->attn.k_norm, s->inv_freq_sliding, c->pos_u32,
			rows, STEP5_LOCAL_Q_HEADS, STEP5_LOCAL_KV_HEADS, 96u, STEP5_EPS) ||
	     !S5_K(kv_ring_store_192, rows, 1u, ring_kv, ring_tags, s->k_bf16, s->v_bf16, c->seq_u32, c->pos_u32,
			rows, STEP5_LOCAL_KV_HEADS, STEP5_WIN) ||
	     !S5_K(ring_swa_attn_192, rows, STEP5_LOCAL_Q_HEADS, ring_kv, ring_tags, s->q_bf16, s->gate_bf16,
			c->seq_u32, c->ctx_u32, c->pos_u32, s->attn_out_bf16, rows, STEP5_LOCAL_Q_HEADS,
			STEP5_LOCAL_KV_HEADS, STEP5_WIN, STEP5_QK_SCALE) ||
	     !S5_L(M->attn.o_proj, s->attn_out_bf16, s->proj_bf16, rows, STEP5_Q_WIDTH, STEP5_HIDDEN) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return Step5AllReduce(b, s->proj_bf16, rows, stream);
}

static inline SparkStatus Step5RunMtp(Step5State *s, const Step5MtpCall *c, SparkGpuStream stream)
{
	const CudaStageState *b = Step5BaseC(s);
	const Step5MtpLayer *M = &s->mtp[c->m_idx];
	const uint32_t rows = c->rows, sms = c->sms, elems = rows * STEP5_HIDDEN;
	if ( !S5_K(embed_gather_shard, rows, 1u, s->embed_tokens, c->tok_u32, s->mtp_emb_bf16, rows, STEP5_HIDDEN,
			b->tp_rank * STEP5_LOCAL_VOCAB, STEP5_LOCAL_VOCAB) ||
	     Step5AllReduce(b, s->mtp_emb_bf16, rows, stream) != SPARK_STATUS_OK ||
	     !S5_K(mtp_norm_concat_bf16, rows, 1u, s->mtp_emb_bf16, c->prev_h, M->enorm, M->hnorm, s->mtp_eh_in_bf16,
			rows, STEP5_HIDDEN, STEP5_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !S5_L(M->eh_proj, s->mtp_eh_in_bf16, s->proj_bf16, rows, 2u * STEP5_HIDDEN, STEP5_HIDDEN) ||
	     !S5_K(bf16_to_f32, ((elems >> 2u) + 255u) / 256u, 1u, s->proj_bf16, s->mtp_h_f32, elems) ||
	     !S5_K(rmsnorm_f32_to_bf16, rows, 1u, s->mtp_h_f32, M->attn.attn_norm, s->norm_bf16,
			rows, STEP5_HIDDEN, STEP5_EPS, 0u) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = Step5MtpAttn(s, c, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !S5_K(add_rmsnorm_f32_to_bf16, rows, 1u, s->mtp_h_f32, s->proj_bf16, M->attn.mlp_norm,
			s->mtp_h_f32, s->norm_bf16, rows, STEP5_HIDDEN, STEP5_EPS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint16_t * const dw[3] = { M->dense_gate, M->dense_up, M->dense_down };
	st = Step5DenseBody(s, dw, rows, sms, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !S5_K(add_f32_bf16, ((elems >> 2u) + 255u) / 256u, 1u, s->mtp_h_f32, s->proj_bf16, s->mtp_h_f32, elems) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpCommit(Step5State *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( !SgsCopyD2D(s->mtp_anchor_f32, s->hidden_f32, (size_t)step->rows * STEP5_HIDDEN * sizeof(float), stream) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->mtp_anchor_rows = step->rows;
	if ( step->commit == 0u || step->tree != 0u || step->sequences != 1u )
		return SPARK_STATUS_OK;
	if ( step->token_ids == 0 || step->rows <= 1u )
		return SPARK_STATUS_OK;
	const uint32_t seq_slot = step->host_sequence_of_row != 0 ? step->host_sequence_of_row[0] : step->gather_sequence;
	if ( seq_slot < Step5BaseC(s)->slots )
	{
		const SparkStatus rst = Step5RestoreSlot(s, seq_slot, stream);
		if ( rst != SPARK_STATUS_OK )
			return rst;
	}
	const float *prev_h = s->mtp_anchor_f32;
	for ( uint32_t m = 0u; m < s->mtp_layers && step->rows > m + 1u; ++m )
	{
		const Step5MtpCall mc = {
			m, step->rows - (m + 1u), step->multiprocessors, prev_h,
			step->token_ids + m + 1u, step->sequence_of_row + m, step->positions + m, step->context_length
		};
		const SparkStatus st = Step5RunMtp(s, &mc, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		prev_h = s->mtp_h_f32;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5StepEnd(void *model, void *frame_ptr, SparkStatus status, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const SparkStageRunnerStep *step = ((Step5Frame *)frame_ptr)->step;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( status == SPARK_STATUS_OK && s->mtp_layers > 0u )
		status = Step5MtpCommit(s, step, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( !S5_K(rmsnorm_f32_to_bf16, step->rows, 1u, s->hidden_f32, s->head_norm, step->hidden_bf16,
			step->rows, STEP5_HIDDEN, STEP5_EPS, 1u) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(Step5Step, Step5StepBegin, Step5StepLayer, Step5StepEnd, Step5Frame, STEP5_LAYERS)

static inline SparkStatus Step5KeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	const CudaStageState *b = Step5BaseC(s);
	const SparkStatus st = CudaStageKeepRowsCheck(b, step, kept);
	if ( st != SPARK_STATUS_OK || step->tree == 0u )
		return st == SPARK_STATUS_OK ? CudaStageLaunched() : st;
	return CudaStageKeepMoveViewsC(STEP5_PAGE_SLOTS, STEP5_KV_PAGE_BYTES, STEP5_KV_SLOT_BYTES,
		b, s->kv_views, STEP5_LAYERS, 2u * STEP5_KV_WIDTH, 256u, step, kept, (SparkGpuStream)stream_ptr, false);
}

static inline SparkStatus Step5MtpArgmax(Step5State *s, uint32_t m, uint32_t sms, SparkGpuStream stream)
{
	const CudaStageState *b = Step5BaseC(s);
	const Step5MtpLayer *M = &s->mtp[m];
	if ( !S5_K(rmsnorm_f32_to_bf16, 1u, 1u, s->mtp_h_f32, M->head_norm, s->norm_bf16,
			1u, STEP5_HIDDEN, STEP5_EPS, 1u) ||
	     !S5_LF(M->head_output, s->norm_bf16, s->mtp_logits_f32, 1u, STEP5_HIDDEN, STEP5_LOCAL_VOCAB) ||
	     !S5_K(argmax_f32, 1u, 1u, s->mtp_logits_f32, s->mtp_tok_u32, s->mtp_val_f32,
			1u, STEP5_LOCAL_VOCAB, b->tp_rank * STEP5_LOCAL_VOCAB) )
		return SPARK_STATUS_INTERNAL_ERROR;
	return STEP5_TP <= 1u
		? SPARK_STATUS_OK : SgsMaxlocAllReduce(b, s->mtp_val_f32, s->mtp_tok_u32, s->mtp_maxloc_u64, stream);
}

static inline SparkStatus Step5DraftOne(
	Step5State *s, const SparkStep5MtpDraftRequest *req, uint32_t m, SparkStep5MtpDraftResult *out, SparkGpuStream stream)
{
	const uint32_t arow = s->mtp_anchor_rows > 0u ? s->mtp_anchor_rows - 1u : 0u;
	const float *anc = req->anchor_hidden_f32 != 0
		? req->anchor_hidden_f32 : s->mtp_anchor_f32 + (uint64_t)arow * STEP5_HIDDEN;
	SparkStatus st = SPARK_STATUS_OK;
	if ( s->mtp_kv_backup != 0 && s->mtp_tag_backup != 0 )
	{
		s->mtp_backup_slot[req->sequence_slot * STEP5_MTP_LAYERS + m] = s->h_mtp_pos % STEP5_WIN;
		st = Step5CopyRingSlot(s, req->sequence_slot, m, false, stream);
		if ( st != SPARK_STATUS_OK )
			return st;
		s->mtp_restore_mask[req->sequence_slot] |= (1u << m);
	}
	if ( !SgsCopyH2D(s->mtp_tok_u32, &s->h_mtp_tok, 4u, stream) ||
	     !SgsCopyH2D(s->mtp_pos_u32, &s->h_mtp_pos, 4u, stream) ||
	     !SgsCopyH2D(s->mtp_ctx_u32 + req->sequence_slot, &s->h_mtp_ctx, 4u, stream) )
		return SPARK_STATUS_INTERNAL_ERROR;
	const Step5MtpCall mc = {
		m, 1u, req->multiprocessors, m == 0u ? anc : s->mtp_h_f32,
		s->mtp_tok_u32, s->mtp_seq_u32, s->mtp_pos_u32, s->mtp_ctx_u32
	};
	st = Step5RunMtp(s, &mc, stream);
	if ( st == SPARK_STATUS_OK )
		st = Step5MtpArgmax(s, m, req->multiprocessors, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( !SgsCopyD2H(&out->draft_tokens[m], s->mtp_tok_u32, 4u, stream) ||
	     !SgsCopyD2H(&out->draft_scores[m], s->mtp_val_f32, 4u, stream) ||
	     SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	out->drafted_count = m + 1u;
	s->h_mtp_tok = out->draft_tokens[m];
	s->h_mtp_pos += 1u;
	s->h_mtp_ctx = s->h_mtp_pos + 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5MtpDraftImpl(
	void *model, const SparkStep5MtpDraftRequest *req, SparkStep5MtpDraftResult *out, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !req || !out || s->mtp_layers == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( req->sequence_slot >= Step5BaseC(s)->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	const uint32_t count = req->draft_count < s->mtp_layers ? req->draft_count : s->mtp_layers;
	if ( count == 0u )
		return SPARK_STATUS_OK;
	if ( req->anchor_hidden_f32 == 0 && s->mtp_anchor_f32 == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = SPARK_STATUS_OK;
	if ( req->anchor_position < s->mtp_ring_pos[req->sequence_slot] )
	{
		s->mtp_restore_mask[req->sequence_slot] = 0u;
		s->mtp_ring_pos[req->sequence_slot] = 0u;
		st = Step5ResetTags(s, req->sequence_slot, stream);
	}
	else
		st = Step5RestoreSlot(s, req->sequence_slot, stream);
	s->h_mtp_seq = req->sequence_slot;
	s->h_mtp_tok = req->anchor_token;
	s->h_mtp_pos = req->anchor_position;
	s->h_mtp_ctx = req->anchor_position + 1u;
	if ( st == SPARK_STATUS_OK && !SgsCopyH2D(s->mtp_seq_u32, &s->h_mtp_seq, 4u, stream) )
		st = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t m = 0u; m < count && st == SPARK_STATUS_OK; ++m )
		st = Step5DraftOne(s, req, m, out, stream);
	if ( st != SPARK_STATUS_OK )
		(void)SparkGpuStreamSynchronize(stream);
	return st;
}

static inline SparkStatus Step5MtpVerifyReq(
	void *model, const SparkStep5MtpVerifyRequest *r, SparkStep5MtpVerifyResult *out)
{
	Step5State *s = (Step5State *)model;
	if ( !s || !r || !r->draft_tokens || !r->target_tokens )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !out || r->sequence_slot >= Step5BaseC(s)->slots || r->draft_count > STEP5_MTP_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t accepted = SgsGreedyAccept(r->draft_tokens, r->target_tokens, r->draft_count, &out->bonus_token);
	out->accepted_count = (uint16_t)accepted;
	out->next_position = r->anchor_position + accepted + 1u;
	s->mtp_ring_pos[r->sequence_slot] = out->next_position;
	if ( r->draft_count > 0u )
		s->mtp_restore_mask[r->sequence_slot] &= ~((1u << (accepted + 1u)) - 1u);
	return SPARK_STATUS_OK;
}

#define Step5MtpVerifyImpl(M, SEQ, POS, DT, TT, CNT, OUT) \
	Step5MtpVerifyReq((M), &(const SparkStep5MtpVerifyRequest){ (SEQ), (POS), (DT), (TT), (CNT) }, (OUT))

static inline SparkStatus Step5MtpResetImpl(void *model, uint32_t seq_slot, void *stream_ptr)
{
	Step5State *s = (Step5State *)model;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || seq_slot >= Step5BaseC(s)->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s->mtp_ring_pos[seq_slot] = 0u;
	s->mtp_restore_mask[seq_slot] = 0u;
	if ( s->mtp_layers == 0u || !s->mtp_ring_kv )
		return SPARK_STATUS_OK;
	const uint64_t se = (uint64_t)STEP5_WIN * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM;
	const size_t sb = (size_t)(se * sizeof(uint16_t));
	const SparkStatus st = SgsZeroRingLayers((uint8_t *)(s->mtp_ring_kv + (uint64_t)seq_slot * se),
		(uint64_t)Step5BaseC(s)->slots * sb, sb, s->mtp_layers, stream);
	return st == SPARK_STATUS_OK ? Step5ResetTags(s, seq_slot, stream) : st;
}

static inline uint32_t Step5Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus Step5ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Step5State *s = (Step5State *)model;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", STEP5_HIDDEN },
		{ "layers", STEP5_LAYERS }, { "vocab", STEP5_VOCAB }, { "experts", STEP5_EXPERTS },
		{ "top_k", STEP5_TOP_K }, { "intermediate", STEP5_DENSE_INTER }, { "moe_intermediate", STEP5_MOE_INTER }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(STEP5_TAG, &s->pack_state.pack, checks);
	if ( st != SPARK_STATUS_OK )
		return st;
	s->mtp_layers = 0u;
	(void)SparkNamedPackConfigU32(&s->pack_state.pack, "mtp_layers", &s->mtp_layers);
	if ( s->mtp_layers > STEP5_MTP_LAYERS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const uint32_t slots = Step5BaseC(s)->slots;
	if ( s->mtp_layers > 0u && slots > STEP5_MAX_SLOTS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->csa_max_regions = 1024u;
	if ( slots <= 4u )
		s->csa_max_regions = 16384u;
	else if ( slots <= 16u )
		s->csa_max_regions = 4096u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5HeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	Step5State *s = (Step5State *)model;
	const SgsHeadCfg cfg = { false, 0.0f, 1.0f, STEP5_TP, STEP5_VOCAB, STEP5_HIDDEN, 0u };
	return SgsPrenormedHead(STEP5_TAG, (CudaStagePackStateC *)&s->pack_state, &cfg, geometry);
}

static inline uint32_t Step5RecurrentFn(const void *model, CudaStageRecurrent *parts)
{
	const Step5State *s = (const Step5State *)model;
	parts[0] = (CudaStageRecurrent){
		(uint8_t *)s->csa_tail_ring, (uint64_t)STEP5_CSA_TAIL_CAP * 2u * STEP5_PROXY_DIM * 2u, STEP5_CSA_LAYERS
	};
	parts[1] = (CudaStageRecurrent){
		s->csa_summary_fp8, (uint64_t)s->csa_max_regions * STEP5_PROXY_DIM, STEP5_CSA_LAYERS
	};
	if ( s->mtp_layers == 0u )
		return 2u;
	parts[2] = (CudaStageRecurrent){
		(uint8_t *)s->mtp_ring_kv, (uint64_t)STEP5_WIN * STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM * 2u, s->mtp_layers
	};
	parts[3] = (CudaStageRecurrent){ (uint8_t *)s->mtp_ring_tags, (uint64_t)STEP5_WIN * 4u, s->mtp_layers };
	return 4u;
}

static inline uint64_t Step5PlanShared(Step5State *s, uint8_t *base, uint32_t lane)
{
	const uint64_t rows = Step5BaseC(s)->max_rows, slots = Step5BaseC(s)->slots;
	const uint64_t rf = rows * STEP5_HIDDEN * 4u;
	const uint64_t kv_el = (uint64_t)STEP5_LOCAL_KV_HEADS * 2u * STEP5_HEAD_DIM * 2u;
	const uint64_t mf = s->mtp_layers > 0u ? 1u : 0u;
	const uint64_t ms = (lane == 0u ? mf : 0u) * s->mtp_layers * slots;
	const uint64_t csa_s = lane == 0u ? (uint64_t)STEP5_CSA_LAYERS * slots : 0u;
	const CudaStageSlice p0[] = {
		SGS_S(s->inv_freq_sliding, 96u * 4u), SGS_S(s->inv_freq_full, 32u * 4u), SGS_S(s->inv_freq_index, 16u * 4u),
		SGS_S(s->csa_tail_ring, csa_s * STEP5_CSA_TAIL_CAP * 2u * STEP5_PROXY_DIM * 2u),
		SGS_S(s->csa_summary_fp8, csa_s * s->csa_max_regions * STEP5_PROXY_DIM),
		SGS_S(s->mtp_ring_kv, ms * STEP5_WIN * kv_el), SGS_S(s->mtp_ring_tags, ms * STEP5_WIN * 4u),
		SGS_S(s->mtp_kv_backup, ms * kv_el), SGS_S(s->mtp_tag_backup, ms * 4u),
		SGS_S(s->hidden_f32, rf), SGS_S(s->mtp_anchor_f32, lane == 0u ? mf * rf : 0u), SGS_S(s->mtp_h_f32, mf * rf)
	};
	return SGS_PLACE_AT(p0, base, 0u);
}

static inline uint64_t Step5PlanTail(Step5State *s, uint8_t *base, uint64_t cur)
{
	const uint64_t rows = Step5BaseC(s)->max_rows, slots = Step5BaseC(s)->slots;
	const uint64_t rb = rows * STEP5_HIDDEN * 2u, mf = s->mtp_layers > 0u ? 1u : 0u, mu = mf * 4u;
	const CudaStageSlice p2[] = {
		SGS_S(s->mtp_emb_bf16, mf * rb), SGS_S(s->mtp_eh_in_bf16, 2u * mf * rb),
		SGS_S(s->mtp_logits_f32, mf * STEP5_LOCAL_VOCAB * 4u), SGS_S(s->mtp_val_f32, mu),
		SGS_S(s->mtp_maxloc_u64, mf * 8u), SGS_S(s->mtp_tok_u32, mu),
		SGS_S(s->mtp_seq_u32, mu), SGS_S(s->mtp_pos_u32, mu), SGS_S(s->mtp_ctx_u32, mu * slots)
	};
	return SGS_PLACE_AT(p2, base, cur);
}

static inline uint64_t Step5PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Step5State *s = (Step5State *)model;
	const uint64_t cur = Step5PlanShared(s, base, lane);
	const uint64_t rows = Step5BaseC(s)->max_rows, rb2 = rows * 2u, rb = rb2 * STEP5_HIDDEN;
	const uint64_t rtk = rows * STEP5_TOP_K, rg = rows * STEP5_LOCAL_KV_HEADS;
	const CudaStageSlice p1[] = {
		SGS_S(s->norm_bf16, rb), SGS_S(s->q_bf16, rb2 * STEP5_Q_WIDTH),
		SGS_S(s->k_bf16, rb2 * STEP5_KV_WIDTH), SGS_S(s->v_bf16, rb2 * STEP5_KV_WIDTH),
		SGS_S(s->gate_bf16, rb2 * STEP5_LOCAL_Q_HEADS), SGS_S(s->attn_out_bf16, rb2 * STEP5_Q_WIDTH),
		SGS_S(s->proj_bf16, rb), SGS_S(s->dense_g_bf16, rb2 * STEP5_LOCAL_DENSE),
		SGS_S(s->dense_u_bf16, rb2 * STEP5_LOCAL_DENSE), SGS_S(s->share_g_bf16, rb2 * STEP5_LOCAL_SHARE),
		SGS_S(s->share_u_bf16, rb2 * STEP5_LOCAL_SHARE), SGS_S(s->share_out_bf16, rb),
		SGS_S(s->router_logits_f32, rows * STEP5_EXPERTS * 4u), SGS_S(s->route_idx, rtk * 4u),
		SGS_S(s->route_wt, rtk * 4u), SGS_S(s->moe_inter_bf16, rtk * STEP5_MOE_INTER * 2u),
		SGS_S(s->indexer_q_bf16, rb2 * STEP5_LOCAL_IDX_HEADS * STEP5_PROXY_DIM),
		SGS_S(s->indexer_k_bf16, rb2 * STEP5_PROXY_DIM), SGS_S(s->indexer_z_bf16, rb2 * STEP5_PROXY_DIM),
		SGS_S(s->indexer_w_f32, rows * STEP5_LOCAL_IDX_HEADS * 4u),
		SGS_S(s->csa_scores_f32, rg * s->csa_max_regions * 4u),
		SGS_S(s->csa_sel_regions, rg * (STEP5_CSA_TOPK + 1u) * 4u), SGS_S(s->csa_sel_counts, rg * 4u)
	};
	return Step5PlanTail(s, base, SGS_PLACE_AT(p1, base, cur));
}

static inline SparkStatus Step5UploadFn(void *model)
{
	Step5State *s = (Step5State *)model;
	SgsFillInvFreq(s->h_sl, 96u, 192u, 10000.0, 0.0);
	SgsFillInvFreq(s->h_fu, 32u, 64u, 10000000.0, 1.0);
	SgsFillInvFreq(s->h_ix, 16u, 32u, 10000000.0, 1.0);
	s->rope_uploaded = 0u;
	memset(s->mtp_ring_pos, 0, sizeof(s->mtp_ring_pos));
	memset(s->mtp_restore_mask, 0, sizeof(s->mtp_restore_mask));
	memset(s->mtp_backup_slot, 0, sizeof(s->mtp_backup_slot));
	return SPARK_STATUS_OK;
}

static inline void Step5AttnTensors(CudaStageTensors *t, Step5AttnWeights *a, bool is_csa)
{
	const uint64_t H = STEP5_HIDDEN, h2 = H * 2u, p2 = (uint64_t)STEP5_PROXY_DIM * h2;
	const SgsTensorSpec base[] = {
		SGS_T("attn_norm", "f32", H * 4u, a->attn_norm), SGS_T("mlp_norm", "f32", H * 4u, a->mlp_norm),
		SGS_T("attn.q_proj", "bf16", STEP5_Q_WIDTH * h2, a->q_proj),
		SGS_T("attn.k_proj", "bf16", STEP5_KV_WIDTH * h2, a->k_proj),
		SGS_T("attn.v_proj", "bf16", STEP5_KV_WIDTH * h2, a->v_proj),
		SGS_T("attn.g_proj", "bf16", STEP5_LOCAL_Q_HEADS * h2, a->g_proj),
		SGS_T("attn.o_proj", "bf16", STEP5_Q_WIDTH * h2, a->o_proj),
		SGS_T("attn.q_norm", "f32", STEP5_HEAD_DIM * 4u, a->q_norm),
		SGS_T("attn.k_norm", "f32", STEP5_HEAD_DIM * 4u, a->k_norm)
	};
	SGS_ADD_TENSORS(t, base);
	if ( !is_csa )
		return;
	const SgsTensorSpec csa[] = {
		SGS_T("attn.ssmax_s", "f32", STEP5_LOCAL_Q_HEADS * 4u, a->ssmax_s),
		SGS_T("attn.indexer_q", "bf16", STEP5_LOCAL_IDX_HEADS * p2, a->indexer_q),
		SGS_T("attn.indexer_q_norm", "f32", STEP5_PROXY_DIM * 4u, a->indexer_q_norm),
		SGS_T("attn.indexer_k", "bf16", p2, a->indexer_k),
		SGS_T("attn.indexer_k_norm_w", "f32", STEP5_PROXY_DIM * 4u, a->indexer_k_norm_w),
		SGS_T("attn.indexer_k_norm_b", "f32", STEP5_PROXY_DIM * 4u, a->indexer_k_norm_b),
		SGS_T("attn.indexer_z", "bf16", p2, a->indexer_z),
		SGS_T("attn.indexer_w", "bf16", STEP5_LOCAL_IDX_HEADS * h2, a->indexer_w)
	};
	SGS_ADD_TENSORS(t, csa);
}

static inline SparkStatus Step5GlobalFn(void *model, CudaStageTensors *t)
{
	Step5State *s = (Step5State *)model;
	CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)STEP5_HIDDEN * 4u, (const void **)&s->head_norm, 0u);
	if ( s->mtp_layers > 0u )
		CudaStageTensorsAdd(t, "embed", "bf16",
			(uint64_t)STEP5_LOCAL_VOCAB * STEP5_HIDDEN * 2u, (const void **)&s->embed_tokens, 0u);
	return SPARK_STATUS_OK;
}

static inline void Step5MoeTensors(CudaStageTensors *t, Step5Layer *L)
{
	const uint64_t H = STEP5_HIDDEN, eb = (uint64_t)STEP5_LOCAL_EXPERTS * STEP5_MOE_INTER * H;
	if ( L->is_fp8_moe != 0u )
	{
		const uint64_t sc = (uint64_t)STEP5_LOCAL_EXPERTS * (STEP5_MOE_INTER / 128u) * (H / 128u) * 4u;
		const SgsTensorSpec fp[] = {
			SGS_T("moe.w1", "fp8_e4m3", eb, L->moe_w1), SGS_T("moe.w1.scale", "f32", sc, L->moe_w1_scale),
			SGS_T("moe.w3", "fp8_e4m3", eb, L->moe_w3), SGS_T("moe.w3.scale", "f32", sc, L->moe_w3_scale),
			SGS_T("moe.w2", "fp8_e4m3", eb, L->moe_w2), SGS_T("moe.w2.scale", "f32", sc, L->moe_w2_scale)
		};
		SGS_ADD_TENSORS(t, fp);
		return;
	}
	const SgsTensorSpec bf[] = {
		SGS_T("moe.w1", "bf16", eb * 2u, L->moe_w1),
		SGS_T("moe.w3", "bf16", eb * 2u, L->moe_w3),
		SGS_T("moe.w2", "bf16", eb * 2u, L->moe_w2)
	};
	SGS_ADD_TENSORS(t, bf);
}

static inline SparkStatus Step5LayerFn(void *model, uint32_t index, CudaStageTensors *t)
{
	Step5State *s = (Step5State *)model;
	Step5Layer *L = &s->layers[index];
	const uint64_t H = STEP5_HIDDEN, h2 = H * 2u;
	L->is_csa = (index % 4u) == 3u ? 1u : 0u;
	L->is_dense = (index < 3u || index == 91u) ? 1u : 0u;
	L->is_fp8_moe = (index >= 3u && index <= 87u) ? 1u : 0u;
	Step5AttnTensors(t, &L->attn, L->is_csa != 0u);
	if ( L->is_dense != 0u )
	{
		const uint64_t db = STEP5_LOCAL_DENSE * h2;
		const SgsTensorSpec dt[] = {
			SGS_T("mlp.gate_proj", "bf16", db, L->dense_gate),
			SGS_T("mlp.up_proj", "bf16", db, L->dense_up),
			SGS_T("mlp.down_proj", "bf16", db, L->dense_down)
		};
		SGS_ADD_TENSORS(t, dt);
		return SPARK_STATUS_OK;
	}
	const uint64_t sb = STEP5_LOCAL_SHARE * h2;
	const SgsTensorSpec sh[] = {
		SGS_T("moe.gate", "bf16", STEP5_EXPERTS * h2, L->moe_gate),
		SGS_T("moe.router_bias", "f32", STEP5_EXPERTS * 4u, L->moe_router_bias),
		SGS_T("share.gate_proj", "bf16", sb, L->share_gate),
		SGS_T("share.up_proj", "bf16", sb, L->share_up),
		SGS_T("share.down_proj", "bf16", sb, L->share_down)
	};
	SGS_ADD_TENSORS(t, sh);
	Step5MoeTensors(t, L);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Step5Bind(
	void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
{
	const SparkStatus st = SparkGpuStageBind(model, lazy_pack, geometry);
	if ( st != SPARK_STATUS_OK )
		return st;
	Step5State *s = (Step5State *)model;
	CudaStagePackStateC *ps = (CudaStagePackStateC *)model;
	const uint64_t H = STEP5_HIDDEN, h2 = H * 2u, db = STEP5_LOCAL_DENSE * h2;
	for ( uint32_t m = 0u; m < s->mtp_layers; ++m )
	{
		Step5MtpLayer *M = &s->mtp[m];
		CudaStageTensors t = { 0 };
		const SgsTensorSpec ht[] = {
			SGS_T("mtp.enorm", "f32", H * 4u, M->enorm), SGS_T("mtp.hnorm", "f32", H * 4u, M->hnorm),
			SGS_T("mtp.eh_proj", "bf16", H * 2u * h2, M->eh_proj),
			SGS_T("mtp.head_norm", "f32", H * 4u, M->head_norm),
			SGS_T("mtp.head_output", "bf16", STEP5_LOCAL_VOCAB * h2, M->head_output)
		};
		const SgsTensorSpec mt[] = {
			SGS_T("mlp.gate_proj", "bf16", db, M->dense_gate),
			SGS_T("mlp.up_proj", "bf16", db, M->dense_up),
			SGS_T("mlp.down_proj", "bf16", db, M->dense_down)
		};
		SGS_ADD_TENSORS(&t, ht);
		Step5AttnTensors(&t, &M->attn, false);
		SGS_ADD_TENSORS(&t, mt);
		const SparkStatus mst = SgsBindLayerIndex(STEP5_TAG, ps, lazy_pack, STEP5_LAYERS + m, &t);
		if ( mst != SPARK_STATUS_OK )
			return mst;
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t Step5ReportFn(const void *model, CudaStageReportField *fields)
{
	return CudaStageStandardReport(Step5BaseC((const Step5State *)model), fields, STEP5_MOE_INTER, 0u);
}

static const CudaStageKvViewDesc kStep5Kv[] = {
	{ 0u, STEP5_LAYERS, 0u, STEP5_PAGE_SLOTS, STEP5_KV_PAGE_BYTES, STEP5_KV_SLOT_BYTES, 0u,
		offsetof(Step5State, kv_views), 0 }
};

static const SparkGpuStageSpec kStep5Spec = {
	STEP5_TAG, STEP5_REPORT_TAG, 0, STEP5_TP, STEP5_HIDDEN, STEP5_VOCAB, STEP5_LAYERS, STEP5_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(Step5State),
	SPARK_STATUS_UNSUPPORTED, kStep5Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kStep5Kv),
	Step5Accepts, 0, Step5ConfigFn, 0, Step5PlanFn, Step5HeadFn, Step5GlobalFn, Step5LayerFn,
	0, 0, 0, Step5UploadFn, 0, Step5RecurrentFn, Step5ReportFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Step5Open(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kStep5Spec, request, model, geometry);
}
