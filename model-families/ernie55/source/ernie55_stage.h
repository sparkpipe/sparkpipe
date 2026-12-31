#pragma once

#include "inference/kernels/hc.h"
#include "sparkpipe/spark_cuda_stage_common.h"
#include "sparkpipe/spark_ernie55_model.h"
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
#define E55_REC_LAYER_BYTES ((uint64_t)E55_SWA * E55_HCA_DIM * 2u + 3u * E55_HCA_DIM * 4u)
#define E55_REC_SLOT_BYTES ((uint64_t)E55_HCA_LAYERS * E55_REC_LAYER_BYTES)
#define E55_VERIFY_ROWS 256u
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

typedef CudaStageFrame E55Frame;

typedef struct E55Hc
{
	const float *fn, *base, *scale;
} E55Hc;

typedef struct E55Layer
{
	const uint16_t *input_norm, *post_norm, *q_a_norm, *kv_norm, *vha_u, *vha_v;
	const uint16_t *comp_wkv, *comp_wgate, *comp_norm;
	const uint16_t *dsa_kv_a, *uk, *uv, *idx_k, *idx_weights, *fi_gate;
	const uint16_t *router, *latent_norm;
	const float *comp_ape, *attn_sink, *idx_k_norm, *idx_k_bias, *fi_bias;
	const float *router_bias, *router_scale;
	E55Hc attn_hc, ffn_hc;
	CudaStageWeight q_a, q_b, hca_kv_a, wo_a, o_gate, wo_b, idx_q;
	CudaStageWeight ffn_gate_up, ffn_down, fc1_latent, fc2_latent, shared_gate_up, shared_down;
	CudaStageWeight moe_w1, moe_w3, moe_w2;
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
	uint16_t *tap_slab, *streams, *collapsed, *woa_part, *woa_all, *woa_gated;
	uint16_t *moe_latent, *latent_part, *latent_slice, *replay_kv;
	float *hc_partials, *hc_pre, *hc_post, *hc_comb, *vha_z, *c_kv_f32, *c_score_f32;
	float *replay_c_kv, *replay_c_score;
	CudaStageMlaBuf mla;
	CudaStageMoeBuf moe;
	LmKvShardView kv_views[E55_LAYERS], idx_views[E55_DSA_LAYERS];
} E55State;

static inline CudaStageState *E55Base(E55State *s)
{
	return &s->pack.base;
}

static inline const CudaStageState *E55BaseC(const E55State *s)
{
	return &s->pack.base;
}

static inline SparkStatus E55HcPre(E55State *s, const E55Frame *f, const E55Hc *hc, const uint16_t *norm_w)
{
	const uint32_t rows = f->step->rows;
	if ( Ernie55Skl2_hc_sinkhorn_partial_4_256(
			8u, (rows + 15u) / 16u, 1u, 0u, 1u, f->stream, s->streams, hc->fn,
			s->hc_partials, E55_HIDDEN, rows) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_hc_sinkhorn_row_4_32(
				rows, 1u, 1u, 0u, 1u, f->stream, s->hc_partials, hc->scale, hc->base,
				s->hc_pre, s->hc_post, s->hc_comb, E55_HIDDEN, E55_EPS, E55_HC_ITERS, E55_HC_EPS) !=
				SPARK_GPU_SUCCESS ||
			Ernie55Skl2_hc_collapse_4_256(
				LmVecBlocksC(E55_HIDDEN, E55_THREADS), rows, 1u, 0u, 1u, f->stream,
				s->streams, s->hc_pre, s->collapsed, E55_HIDDEN) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(
				rows, 1u, 1u, 0u, 1u, f->stream, s->collapsed, norm_w, s->mla.normed,
				E55_HIDDEN, E55_HIDDEN, E55_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55HcPost(E55State *s, const E55Frame *f, const uint16_t *sublayer)
{
	if ( Ernie55Skl2_draft_ds41_hc_post_256(
			(E55_HIDDEN + E55_THREADS - 1u) / E55_THREADS, f->step->rows, 1u, 0u, 1u, f->stream,
			sublayer, s->streams, s->hc_post, s->hc_comb, s->streams, E55_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#include "ernie55_stage_attn.h"

static inline SparkStatus E55DenseFfn(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const uint32_t rows = f->step->rows;
	if ( CUDA_STAGE_LIN(f, &L->ffn_gate_up, s->mla.normed, s->moe.gate_up, rows, E55_HIDDEN, 2u * s->dense_rows) !=
			LM_LAUNCH_OK ||
			Ernie55Skl2_e55_situ_mul_256(
				rows, 1u, 1u, 0u, 1u, f->stream, s->moe.gate_up, s->moe.inter, rows,
				s->dense_rows, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->ffn_down, s->moe.inter, s->mla.partial, rows, s->dense_rows, E55_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55MoeExp(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const uint32_t sms = f->step->multiprocessors != 0u ? f->step->multiprocessors : 48u;
	CudaStageMoeBuf *m = &s->moe;
	const uint8_t *w1 = (const uint8_t *)L->moe_w1.weight;
	const uint8_t *w3 = (const uint8_t *)L->moe_w3.weight;
	const uint8_t *w2 = (const uint8_t *)L->moe_w2.weight;
	if ( s->expert_codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
	{
		if ( Ernie55Skl2_e55_moe_mxfp4_w1w3_situ_128(
				sms * 4u, 1u, 1u, 0u, 1u, f->stream, w1, (const uint8_t *)L->moe_w1.scale,
				w3, (const uint8_t *)L->moe_w3.scale, s->moe_latent, m->route_source_token,
				m->group_row_offset, m->expert_act, E55_LOCAL_EXPERTS, E55_MOE_LATENT,
				E55_MOE_INTER, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
				Ernie55Skl2_mimo_moe_fast_w2_128(
					sms * 4u, 1u, 1u, 0u, 1u, f->stream, w2, (const uint8_t *)L->moe_w2.scale,
					m->expert_act, m->group_row_offset, m->expert_out, E55_MOE_INTER,
					E55_MOE_LATENT, E55_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( Ernie55Skl2_e55_moe_fp8_b128_w1w3_situ_128(
			sms * 4u, 1u, 1u, 0u, 1u, f->stream, w1, (const float *)L->moe_w1.scale,
			w3, (const float *)L->moe_w3.scale, s->moe_latent, m->route_source_token,
			m->group_row_offset, m->expert_act, E55_LOCAL_EXPERTS, E55_MOE_LATENT,
			E55_MOE_INTER, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_moe_fp8_b128_w2_128(
				sms * 4u, 1u, 1u, 0u, 1u, f->stream, w2, (const float *)L->moe_w2.scale,
				m->expert_act, m->group_row_offset, m->expert_out, E55_LOCAL_EXPERTS,
				E55_MOE_INTER, E55_MOE_LATENT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55MoePrep(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const uint32_t rows = f->step->rows;
	const uint32_t routes = rows * E55_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, E55_TOP_K, E55_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (E55_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (E55_MOE_LATENT + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const bool r_bad =
		CUDA_STAGE_BF16(f, L->router, s->mla.normed, 0, m->router_f32, rows, E55_HIDDEN, 2u * E55_EXPERTS) !=
			LM_LAUNCH_OK ||
		Ernie55Skl2_e55_moe_split_route_256(
			rows, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, L->router_scale,
			m->route_expert, m->route_weight, m->route_global, rows, E55_EXPERTS, E55_TOP_K,
			s->expert_first, E55_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
		Ernie55Skl2_moe_route_build_packed_256(
			1u, 1u, 1u, 0u, 1u, f->stream, m->route_expert, m->route_weight, routes, E55_TOP_K,
			E55_LOCAL_EXPERTS + 1u, m->group_row_offset, m->route_packed_row, m->route_source_token,
			m->packed_expert, m->packed_weight, tile_m, n_up, m->tile_prefix_up, n_down,
			m->tile_prefix_down) != SPARK_GPU_SUCCESS;
	const bool sh_bad =
		CUDA_STAGE_LIN(f, &L->fc1_latent, s->mla.normed, s->moe_latent, rows, E55_HIDDEN, E55_MOE_LATENT) !=
			LM_LAUNCH_OK ||
		CUDA_STAGE_LIN(f, &L->shared_gate_up, s->mla.normed, m->shared_gu, rows, E55_HIDDEN, 2u * s->shared_rows) !=
			LM_LAUNCH_OK ||
		Ernie55Skl2_e55_situ_mul_256(
			rows, 1u, 1u, 0u, 1u, f->stream, m->shared_gu, m->shared_act, rows,
			s->shared_rows, E55_SITU_BETA, E55_SITU_LIN) != SPARK_GPU_SUCCESS ||
		CUDA_STAGE_LIN(f, &L->shared_down, m->shared_act, m->shared_out, rows, s->shared_rows, E55_HIDDEN) !=
			LM_LAUNCH_OK;
	if ( r_bad || sh_bad )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55MoeFfn(E55State *s, const E55Frame *f, const E55Layer *L)
{
	const CudaStageState *base = E55BaseC(s);
	const uint32_t rows = f->step->rows;
	CudaStageMoeBuf *m = &s->moe;
	SparkStatus st = E55MoePrep(s, f, L);
	if ( st == SPARK_STATUS_OK )
		st = E55MoeExp(s, f, L);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Ernie55Skl2_e55_moe_latent_reduce_256(
			(E55_MOE_LATENT + E55_THREADS - 1u) / E55_THREADS, rows, 1u, 0u, 1u, f->stream,
			m->expert_out, m->route_packed_row, m->route_expert, m->route_weight,
			s->latent_part, rows, E55_TOP_K, E55_LOCAL_EXPERTS, E55_MOE_LATENT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		rows, E55_MOE_LATENT, s->latent_part, s->latent_part);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Ernie55Skl2_bf16_rmsnorm_pdl_bf16x8(
			rows, 1u, 1u, 0u, 1u, f->stream, s->latent_part, L->latent_norm, s->latent_part,
			E55_MOE_LATENT, E55_MOE_LATENT, E55_EPS) != SPARK_GPU_SUCCESS ||
			Ernie55Skl2_e55_slice_cols_256(
				rows, 1u, 1u, 0u, 1u, f->stream, s->latent_part, s->latent_slice, rows,
				E55_MOE_LATENT, base->tp_rank * s->latent_rows, s->latent_rows) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->fc2_latent, s->latent_slice, s->mla.partial, rows, s->latent_rows, E55_HIDDEN) !=
				LM_LAUNCH_OK ||
			Ernie55Skl2_e55_bf16_add_256(
				((rows * E55_HIDDEN) / 2u + E55_THREADS - 1u) / E55_THREADS, 1u, 1u, 0u, 1u, f->stream,
				s->mla.partial, m->shared_out, s->mla.partial, rows * E55_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55StepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	E55State *s = (E55State *)model;
	E55Frame *f = (E55Frame *)frame_void;
	const CudaStageState *base = E55BaseC(s);
	const bool bad_p = s == 0 || step == 0 || step->hidden_bf16 == 0 || step->positions == 0;
	if ( bad_p || step->sequence_of_row == 0 || step->context_length == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	f->step = step;
	f->stream = (SparkGpuStream)queue;
	if ( Ernie55Skl2_hc_expand_streams_256(
			LmVecBlocksC(E55_HIDDEN, E55_THREADS), step->rows, 1u, 0u, 1u, f->stream,
			step->hidden_bf16, s->streams, E55_HC_MULT, E55_HIDDEN, step->rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus E55TapOut(E55State *s, const E55Frame *f, uint32_t index)
{
	if ( s->tap_slab == 0 || s->tap_output[index] < 0 )
		return SPARK_STATUS_OK;
	const SparkStageRunnerStep *step = f->step;
	uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[index] * E55_HIDDEN;
	if ( Ernie55Skl2_hc_streams_mean_256(
				step->rows, 1u, 1u, 0u, 1u, f->stream, s->streams, s->collapsed, E55_HIDDEN, step->rows) !=
				SPARK_GPU_SUCCESS ||
			Ernie55Skl2_m4_tap_copy_bf16_256(
				((E55_HIDDEN >> 3u) + E55_THREADS - 1u) / E55_THREADS, step->rows, 1u, 0u, 1u, f->stream,
				s->collapsed, dst, step->rows, E55_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55StepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	E55State *s = (E55State *)model;
	const E55Frame *f = (const E55Frame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	const E55Layer *L = &s->layers[index];
	(void)queue;
	if ( index >= E55_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = E55HcPre(s, f, &L->attn_hc, L->input_norm);
	if ( status == SPARK_STATUS_OK )
		status = L->is_dsa != 0u ? E55DsaAttn(s, f, L, index) : E55HcaAttn(s, f, L, index);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(E55BaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status == SPARK_STATUS_OK )
		status = E55HcPost(s, f, s->mla.partial);
	if ( status == SPARK_STATUS_OK )
		status = E55HcPre(s, f, &L->ffn_hc, L->post_norm);
	if ( status == SPARK_STATUS_OK )
		status = index == 0u ? E55DenseFfn(s, f, L) : E55MoeFfn(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(E55BaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status == SPARK_STATUS_OK )
		status = E55HcPost(s, f, s->mla.partial);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( E55TapOut(s, f, index) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageLayerDone(E55BaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus E55StepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	E55State *s = (E55State *)model;
	const E55Frame *f = (const E55Frame *)frame_void;
	(void)queue;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( Ernie55Skl2_e55_hc_head_contract_256(
			f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->streams, s->hc_head_fn, s->hc_head_scale,
			s->hc_head_base, f->step->hidden_bf16, f->step->rows, E55_HIDDEN, E55_EPS, E55_HC_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(E55Step, E55StepBegin, E55StepLayer, E55StepEnd, E55Frame, E55_LAYERS)

static inline SparkStatus E55PostLogits(
	void *model, float *logits, uint64_t count, SparkDeviceQueue *stream_void)
{
	const E55State *s = (const E55State *)model;
	if ( count == 0u )
		return SPARK_STATUS_OK;
	const uint32_t blks = CudaStageMinU32((uint32_t)((count + E55_THREADS - 1u) / E55_THREADS), 1024u);
	if ( Ernie55Skl2_e55_multimax_f32_256(
			blks, 1u, 1u, 0u, 1u, (SparkGpuStream)stream_void, logits,
			s->multimax_ranges, s->multimax_ts, count) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55KeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	E55State *s = (E55State *)model;
	const CudaStageState *base = E55BaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const bool bad_p = s == 0 || step == 0 || kept == 0 || step->positions == 0 || step->sequence_of_row == 0;
	const bool bad_m = !bad_p &&
		(step->commit != 0u || step->tree != 0u || step->rows == 0u || step->rows > E55_VERIFY_ROWS);
	if ( bad_p || bad_m || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < E55_LAYERS; ++i )
	{
		const E55Layer *L = &s->layers[i];
		if ( L->is_dsa != 0u )
			continue;
		const uint64_t r_off = (uint64_t)L->hca_slot * E55_VERIFY_ROWS * E55_HCA_DIM;
		const uint64_t l_off = (uint64_t)L->hca_slot * E55_REC_LAYER_BYTES;
		CudaStageRowState(base, i, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( Ernie55Skl2_e55_hca_ring_compress_256(
				step->sequences, 1u, 1u, 0u, 1u, stream, s->replay_kv + r_off, s->replay_c_kv + r_off,
				s->replay_c_score + r_off, L->comp_ape, L->comp_norm, s->hca_inv_freq, step->positions,
				step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices,
				step->recurrent_index, kept, s->hca_rec, &s->kv_views[i], E55_REC_SLOT_BYTES,
				l_off, step->sequences, 1u, 1u, E55_PAGE_SLOTS, E55_KV_SLOT_BYTES, E55_EPS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, i, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	}
	return CudaStageLaunched();
}

static inline SparkStatus E55TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	E55State *s = (E55State *)model;
	return CudaStageTapPlanApplyC(
		E55_TAG, "layer outputs are the mean of the 4 hyper-connection streams after ffn mhc post",
		plan, s->tap_output, E55_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t E55Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus E55ConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	E55State *s = (E55State *)model;
	const uint32_t tp = cfg != 0 ? cfg->tp_degree : 0u;
	const bool bad_p = s == 0 || tp == 0u || cfg->tp_rank >= tp || (E55_VOCAB % tp) != 0u;
	const bool bad_m = tp == 0u || (E55_DENSE_INTER % tp) != 0u || (E55_SHARED_INTER % tp) != 0u ||
		(E55_MOE_LATENT % tp) != 0u;
	if ( bad_p || bad_m )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t ef = cfg->tp_rank * E55_LOCAL_EXPERTS;
	SparkNamedPackEntry entry;
	uint32_t fi_flag = 0u;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", tp }, { "tp_rank", cfg->tp_rank }, { "hidden", E55_HIDDEN }, { "layers", E55_LAYERS },
		{ "hca_layers", E55_HCA_LAYERS }, { "dsa_layers", E55_DSA_LAYERS }, { "vocab_rows", E55_VOCAB / tp },
		{ "dense_rows", E55_DENSE_INTER / tp }, { "shared_rows", E55_SHARED_INTER / tp },
		{ "latent_rows", E55_MOE_LATENT / tp }, { "experts", E55_EXPERTS }, { "local_experts", E55_LOCAL_EXPERTS },
		{ "expert_first", ef }, { "top_k", E55_TOP_K }, { "moe_intermediate", E55_MOE_INTER }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(E55_TAG, &s->pack.pack, checks);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkNamedPackEntryLoad(&s->pack.pack, "layers.1.moe_w1", &entry) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( strcmp(entry.kind, "mxfp4_e2m1") == 0 )
		s->expert_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	else if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
		s->expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	else
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if ( SparkNamedPackConfigU32(&s->pack.pack, "has_flashindexer", &fi_flag) == SPARK_STATUS_OK )
		s->has_flashindexer = fi_flag != 0u ? 1u : 0u;
	s->dense_rows = E55_DENSE_INTER / tp;
	s->shared_rows = E55_SHARED_INTER / tp;
	s->latent_rows = E55_MOE_LATENT / tp;
	s->expert_first = ef;
	s->context_capacity = cfg->kv_pages_per_sequence * E55_PAGE_SLOTS;
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55ShapeFn(void *model)
{
	E55State *s = (E55State *)model;
	CudaStageIdxCap(&s->context_capacity, &s->local_capacity, &s->bitmap_words, s->pack.base.tp_degree, E55_IDX_TOPK);
	s->indexing_units_max = CudaStageIdxUnits(
		s->pack.base.max_rows, E55_HIDDEN, E55_LOCAL_HEADS * E55_SLOT, E55_IDX_TOPK);
	s->partial_stride = CudaStageLatentStride(s->pack.base.max_rows, E55_LOCAL_HEADS, E55_HCA_DIM, E55_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t E55PlaceExt(E55State *s, uint8_t *base_ptr, uint32_t lane)
{
	const CudaStageState *st = E55BaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t rep_e = lane == 0u ? (uint64_t)E55_HCA_LAYERS * E55_VERIFY_ROWS * E55_HCA_DIM : 0u;
	const CudaStageSlice ext[] = {
		CUDA_STAGE_SLICE(s->hca_rec, lane == 0u ? (uint64_t)st->slots * E55_REC_SLOT_BYTES : 0u),
		CUDA_STAGE_SLICE(s->streams, rows * E55_HC_FLAT * 2u),
		CUDA_STAGE_SLICE(s->collapsed, rows * E55_HIDDEN * 2u),
		CUDA_STAGE_SLICE(s->hc_partials, rows * LM_HC_SINKHORN_PARTIALS(E55_HC_MULT) * 4u),
		CUDA_STAGE_SLICE(s->hc_pre, rows * E55_HC_MULT * 4u),
		CUDA_STAGE_SLICE(s->hc_post, rows * E55_HC_MULT * 4u),
		CUDA_STAGE_SLICE(s->hc_comb, rows * E55_HC_MULT * E55_HC_MULT * 4u),
		CUDA_STAGE_SLICE(s->vha_z, rows * E55_VHA_RANK * E55_HCA_DIM * 4u),
		CUDA_STAGE_SLICE(s->woa_part, rows * E55_O_LORA * 2u),
		CUDA_STAGE_SLICE(s->woa_all, (uint64_t)st->tp_degree * rows * E55_O_LORA * 2u),
		CUDA_STAGE_SLICE(s->woa_gated, rows * E55_O_SLICE * 2u),
		CUDA_STAGE_SLICE(s->c_kv_f32, rows * E55_HCA_DIM * 4u),
		CUDA_STAGE_SLICE(s->c_score_f32, rows * E55_HCA_DIM * 4u),
		CUDA_STAGE_SLICE(s->replay_kv, rep_e * 2u),
		CUDA_STAGE_SLICE(s->replay_c_kv, rep_e * 4u),
		CUDA_STAGE_SLICE(s->replay_c_score, rep_e * 4u),
		CUDA_STAGE_SLICE(s->moe_latent, rows * E55_MOE_LATENT * 2u),
		CUDA_STAGE_SLICE(s->latent_part, rows * E55_MOE_LATENT * 2u),
		CUDA_STAGE_SLICE(s->latent_slice, rows * s->latent_rows * 2u),
	};
	return CUDA_STAGE_PLACE(ext, base_ptr);
}

static inline uint64_t E55Plan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	E55State *s = (E55State *)model;
	const CudaStageState *st = E55BaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t deg = st->tp_degree;
	const uint64_t qb = rows * (E55_LOCAL_HEADS * E55_SLOT * 2u + E55_IDX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES);
	const uint64_t vha_c = CudaStageMinU32((uint32_t)rows, CUDA_STAGE_SELECT_CHUNK);
	uint64_t gsz = CudaStageMaxU64(deg * qb, (uint64_t)s->indexing_units_max * E55_HIDDEN * 2u);
	gsz = CudaStageMaxU64(gsz, deg * rows * E55_LOCAL_HEADS * E55_HCA_DIM * 2u);
	gsz = CudaStageMaxU64(gsz, deg * vha_c * E55_VHA_RANK * E55_HCA_DIM * 4u);
	const CudaStageMlaSpec mla = {
		.rows = rows, .q_bytes = qb, .gathered_bytes = gsz,
		.comm_bytes = CudaStageIdxCommBytes(rows, deg, s->partial_stride, E55_IDX_TOPK),
		.slots = st->slots, .degree = st->tp_degree, .hidden = E55_HIDDEN, .q_lora = E55_Q_LORA,
		.q_dim = E55_HCA_DIM, .kv_slot = E55_SLOT, .latent_dim = E55_HCA_DIM, .val_dim = E55_MLA_V,
		.local_heads = E55_LOCAL_HEADS, .idx_width = E55_IDX_WIDTH, .idx_dim = E55_IDX_DIM,
		.idx_heads = E55_IDX_HEADS, .local_cap = s->local_capacity, .bitmap_words = s->bitmap_words,
		.sel_elems = (uint32_t)(((rows + deg - 1u) / deg) * deg * E55_IDX_TOPK),
		.split_elems = (uint32_t)(rows * E55_IDX_MERGED),
		.flags = CUDA_MLA_OGATE | CUDA_MLA_IDX | CUDA_MLA_FI_SCORES | CUDA_MLA_IDX_POS | CUDA_MLA_MERGED_SEL
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = E55_HIDDEN, .dense_rows = s->dense_rows, .shared_rows = s->shared_rows,
		.experts = E55_EXPERTS, .local_experts = E55_LOCAL_EXPERTS, .top_k = E55_TOP_K,
		.moe_inter = E55_MOE_INTER, .out_dim = E55_MOE_LATENT,
		.flags = CUDA_MOE_ROUTER_2X | CUDA_MOE_ROUTE_GLOBAL | CUDA_MOE_PACKED | CUDA_MOE_SHARED
	};
	const uint64_t off = CudaStagePlaceMla(E55PlaceExt(s, base_ptr, lane), &s->mla, &mla, base_ptr);
	return CudaStagePlaceMoe(off, &s->moe, &moe, base_ptr);
}

static inline SparkStatus E55Head(void *model, SparkStageRunnerModelGeometry *geometry)
{
	E55State *s = (E55State *)model;
	geometry->tree_verify = 0u;
	geometry->logit_softcap = 0.0f;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		E55_TAG, &s->pack.pack, E55BaseC(s)->tp_degree, E55_VOCAB, E55_HIDDEN, geometry, false, false, true);
}

static inline SparkStatus E55GlobalTensors(void *model, CudaStageTensors *t)
{
	E55State *s = (E55State *)model;
	CudaStageTensorsAdd(t, "hca_inv_freq", "f32", (uint64_t)(E55_ROPE / 2u) * 4u, (const void **)&s->hca_inv_freq, 0u);
	CudaStageTensorsAdd(t, "dsa_inv_freq", "f32", (uint64_t)(E55_ROPE / 2u) * 4u, (const void **)&s->dsa_inv_freq, 0u);
	CudaStageTensorsAdd(
		t, "mhc_contract_fn", "f32", (uint64_t)E55_HC_MULT * E55_HC_FLAT * 4u, (const void **)&s->hc_head_fn, 0u);
	CudaStageTensorsAdd(t, "mhc_contract_base", "f32", (uint64_t)E55_HC_MULT * 4u, (const void **)&s->hc_head_base, 0u);
	CudaStageTensorsAdd(t, "mhc_contract_scale", "f32", 4u, (const void **)&s->hc_head_scale, 0u);
	CudaStageTensorsAdd(t, "multimax_ranges", "f32", 16u, (const void **)&s->multimax_ranges, 0u);
	CudaStageTensorsAdd(t, "multimax_ts", "f32", 16u, (const void **)&s->multimax_ts, 0u);
	return SPARK_STATUS_OK;
}

static inline void E55AddHc(CudaStageTensors *t, const char *p, E55Hc *hc)
{
	const CudaStagePlainTensor items[3] = {
		{ "_fn", (uint64_t)E55_HC_MIX * E55_HC_FLAT * sizeof(float), (const void **)&hc->fn },
		{ "_base", (uint64_t)E55_HC_MIX * sizeof(float), (const void **)&hc->base },
		{ "_scale", 3u * sizeof(float), (const void **)&hc->scale }
	};
	CudaStageAddPlain3(t, p, "f32", items);
}

static inline void E55DsaTensors(const E55State *s, E55Layer *L, CudaStageTensors *t)
{
	const uint64_t H = E55_HIDDEN;
	CudaStageAddLin(t, "q_b", &L->q_b, (const uint32_t[4]){ E55_LOCAL_HEADS * E55_MLA_QK, E55_Q_LORA, 1u, 0u });
	CudaStageTensorsAdd(t, "kv_a", "bf16", (uint64_t)E55_SLOT * H * 2u, (const void **)&L->dsa_kv_a, 0u);
	CudaStageTensorsAdd(t, "kv_norm", "bf16", (uint64_t)E55_KV_LORA * 2u, (const void **)&L->kv_norm, 0u);
	CudaStageTensorsAdd(
		t, "uk", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_KV_LORA * E55_MLA_NOPE * 2u, (const void **)&L->uk, 0u);
	CudaStageTensorsAdd(
		t, "uv", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_MLA_V * E55_KV_LORA * 2u, (const void **)&L->uv, 0u);
	CudaStageAddLin(t, "o_gate", &L->o_gate, (const uint32_t[4]){ E55_LOCAL_HEADS * E55_MLA_V, E55_Q_LORA, 1u, 0u });
	CudaStageAddLin(t, "wo_b", &L->wo_b, (const uint32_t[4]){ E55_HIDDEN, E55_LOCAL_HEADS * E55_MLA_V, 1u, 0u });
	CudaStageAddLin(t, "index_q", &L->idx_q, (const uint32_t[4]){ E55_IDX_WIDTH, E55_Q_LORA, 1u, 0u });
	CudaStageTensorsAdd(t, "index_k", "bf16", (uint64_t)E55_IDX_DIM * H * 2u, (const void **)&L->idx_k, 0u);
	CudaStageTensorsAdd(t, "index_k_norm", "f32", (uint64_t)E55_IDX_DIM * 4u, (const void **)&L->idx_k_norm, 0u);
	CudaStageTensorsAdd(t, "index_k_bias", "f32", (uint64_t)E55_IDX_DIM * 4u, (const void **)&L->idx_k_bias, 0u);
	CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)E55_IDX_HEADS * H * 2u, (const void **)&L->idx_weights, 0u);
	if ( s->has_flashindexer != 0u )
	{
		CudaStageTensorsAdd(t, "fi_gate", "bf16", (uint64_t)E55_IDX_HEADS * H * 2u, (const void **)&L->fi_gate, 0u);
		CudaStageTensorsAdd(t, "fi_bias", "f32", (uint64_t)E55_IDX_HEADS * 4u, (const void **)&L->fi_bias, 0u);
	}
}

static inline void E55HcaTensors(E55Layer *L, CudaStageTensors *t)
{
	const uint64_t H = E55_HIDDEN;
	CudaStageAddLin(t, "q_b", &L->q_b, (const uint32_t[4]){ E55_LOCAL_HEADS * E55_HCA_DIM, E55_Q_LORA, 1u, 0u });
	CudaStageAddLin(t, "kv_a", &L->hca_kv_a, (const uint32_t[4]){ E55_HCA_DIM, E55_HIDDEN, 1u, 0u });
	CudaStageTensorsAdd(t, "kv_norm", "bf16", (uint64_t)E55_HCA_DIM * 2u, (const void **)&L->kv_norm, 0u);
	CudaStageTensorsAdd(t, "comp_wkv", "bf16", (uint64_t)E55_HCA_DIM * H * 2u, (const void **)&L->comp_wkv, 0u);
	CudaStageTensorsAdd(t, "comp_wgate", "bf16", (uint64_t)E55_HCA_DIM * H * 2u, (const void **)&L->comp_wgate, 0u);
	CudaStageTensorsAdd(t, "comp_ape", "f32", (uint64_t)E55_SWA * E55_HCA_DIM * 4u, (const void **)&L->comp_ape, 0u);
	CudaStageTensorsAdd(t, "comp_norm", "bf16", (uint64_t)E55_HCA_DIM * 2u, (const void **)&L->comp_norm, 0u);
	CudaStageAddLin(t, "wo_a", &L->wo_a, (const uint32_t[4]){ E55_O_LORA, E55_LOCAL_HEADS * E55_HCA_DIM, 1u, 0u });
	CudaStageAddLin(t, "o_gate", &L->o_gate, (const uint32_t[4]){ E55_O_SLICE, E55_Q_LORA, 1u, 0u });
	CudaStageAddLin(t, "wo_b", &L->wo_b, (const uint32_t[4]){ E55_HIDDEN, E55_O_SLICE, 1u, 0u });
}

static inline void E55FfnTensors(const E55State *s, E55Layer *L, uint32_t index, CudaStageTensors *t)
{
	const uint64_t H = E55_HIDDEN;
	if ( index == 0u )
	{
		CudaStageAddLin(t, "ffn_gate_up", &L->ffn_gate_up, (const uint32_t[4]){ 2u * s->dense_rows, E55_HIDDEN, 1u, 0u });
		CudaStageAddLin(t, "ffn_down", &L->ffn_down, (const uint32_t[4]){ E55_HIDDEN, s->dense_rows, 1u, 0u });
		return;
	}
	const uint32_t le = E55_LOCAL_EXPERTS;
	CudaStageTensorsAdd(t, "router", "bf16", 4ULL * E55_EXPERTS * H, (const void **)&L->router, 0u);
	CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)E55_EXPERTS * 4u, (const void **)&L->router_bias, 0u);
	CudaStageTensorsAdd(t, "router_scale", "f32", (uint64_t)E55_EXPERTS * 4u, (const void **)&L->router_scale, 0u);
	CudaStageAddLin(t, "fc1_latent", &L->fc1_latent, (const uint32_t[4]){ E55_MOE_LATENT, E55_HIDDEN, 1u, 0u });
	CudaStageTensorsAdd(t, "latent_norm", "bf16", (uint64_t)E55_MOE_LATENT * 2u, (const void **)&L->latent_norm, 0u);
	CudaStageAddLin(t, "fc2_latent", &L->fc2_latent, (const uint32_t[4]){ E55_HIDDEN, s->latent_rows, 1u, 0u });
	CudaStageAddLin(
		t, "shared_gate_up", &L->shared_gate_up, (const uint32_t[4]){ 2u * s->shared_rows, E55_HIDDEN, 1u, 0u });
	CudaStageAddLin(t, "shared_down", &L->shared_down, (const uint32_t[4]){ E55_HIDDEN, s->shared_rows, 1u, 0u });
	CudaStageAddMoeTriplet(
		t, &L->moe_w1, &L->moe_w3, &L->moe_w2,
		(const uint32_t[5]){ s->expert_codec, le, E55_MOE_INTER, E55_MOE_LATENT, le });
}

static inline SparkStatus E55LayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	E55State *s = (E55State *)model;
	E55Layer *L = &s->layers[index];
	const uint64_t H = E55_HIDDEN;
	CudaStageTensorsAdd(t, "input_norm", "bf16", H * 2u, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", H * 2u, (const void **)&L->post_norm, 0u);
	E55AddHc(t, "attn_hc", &L->attn_hc);
	E55AddHc(t, "ffn_hc", &L->ffn_hc);
	CudaStageAddLin(t, "q_a", &L->q_a, (const uint32_t[4]){ E55_Q_LORA, E55_HIDDEN, 1u, 0u });
	CudaStageTensorsAdd(t, "q_a_norm", "bf16", (uint64_t)E55_Q_LORA * 2u, (const void **)&L->q_a_norm, 0u);
	CudaStageTensorsAdd(t, "vha_u", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_VHA_RANK * 2u, (const void **)&L->vha_u, 0u);
	CudaStageTensorsAdd(t, "vha_v", "bf16", (uint64_t)E55_LOCAL_HEADS * E55_VHA_RANK * 2u, (const void **)&L->vha_v, 0u);
	CudaStageTensorsAdd(t, "attn_sink", "f32", (uint64_t)E55_LOCAL_HEADS * 4u, (const void **)&L->attn_sink, 0u);
	if ( SparkErnie55IsDsa(index) != 0u )
		E55DsaTensors(s, L, t);
	else
		E55HcaTensors(L, t);
	E55FfnTensors(s, L, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus E55Arrange(void *model)
{
	E55State *s = (E55State *)model;
	uint32_t hca_n = 0u;
	uint32_t dsa_n = 0u;
	for ( uint32_t i = 0u; i < E55_LAYERS; ++i )
	{
		E55Layer *L = &s->layers[i];
		L->is_dsa = SparkErnie55IsDsa(i);
		L->hca_slot = L->is_dsa == 0u ? hca_n++ : 0u;
		L->dsa_slot = L->is_dsa != 0u ? dsa_n++ : 0u;
		s->tap_output[i] = -1;
	}
	if ( hca_n != E55_HCA_LAYERS || dsa_n != E55_DSA_LAYERS )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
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
	return CudaStageReportTriple(E55BaseC(s), fields,
		(CudaStageReportField){ "expert_codec", s->expert_codec },
		(CudaStageReportField){ "has_flashindexer", s->has_flashindexer },
		(CudaStageReportField){ "partial_stride", s->partial_stride });
}

static inline void E55LaneSharedCopy(void *to_void, const void *from_void)
{
	E55State *to = (E55State *)to_void;
	const E55State *from = (const E55State *)from_void;
	to->hca_rec = from->hca_rec;
	to->replay_kv = from->replay_kv;
	to->replay_c_kv = from->replay_c_kv;
	to->replay_c_score = from->replay_c_score;
	CUDA_STAGE_COPY_TAP(to, from);
}

static const CudaStageKvViewDesc kE55Kv[2] = {
	{ 0u, E55_LAYERS, 0u, E55_PAGE_SLOTS, E55_KV_PAGE_BYTES, E55_KV_SLOT_BYTES, 0u, offsetof(E55State, kv_views), 0 },
	{ 1u, E55_DSA_LAYERS, 0u, E55_PAGE_SLOTS, E55_INDEX_PAGE_BYTES, E55_INDEX_SLOT_BYTES, 0u,
		offsetof(E55State, idx_views), 0 }
};

static const SparkGpuStageSpec kE55Spec = {
	E55_TAG, E55_REPORT_TAG, 0, E55_TP, E55_HIDDEN, E55_VOCAB, E55_LAYERS, E55_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(E55State), SPARK_STATUS_UNSUPPORTED, kE55Kv, 2u,
	E55Accepts, 0, E55ConfigCheck, E55ShapeFn, E55Plan, E55Head, E55GlobalTensors, E55LayerTensors,
	0, CudaStageBindRefusal, E55Arrange, 0, 0, E55RecurrentParts, E55ReportFields, 0, 0, E55LaneSharedCopy, 0, 0
};

static inline SparkStatus E55Open(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kE55Spec, request, model, geometry);
}
