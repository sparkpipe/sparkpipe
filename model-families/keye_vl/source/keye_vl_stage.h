#pragma once

#include "sparkpipe/spark_cuda_stage_common.h"
#include "sparkpipe/spark_keye_vl_model.h"
#include "skl2_keye_vl_embedded.h"

#define KEYE_TP KEYE_VL_TP_DEGREE
#define KEYE_HIDDEN SPARK_KEYE_VL_MODEL_HIDDEN
#define KEYE_LAYERS SPARK_KEYE_VL_MODEL_LAYERS
#define KEYE_DENSE_LAYERS SPARK_KEYE_VL_MODEL_DENSE_LAYERS
#define KEYE_VOCAB SPARK_KEYE_VL_MODEL_VOCAB
#define KEYE_HEADS SPARK_KEYE_VL_MODEL_HEADS
#define KEYE_Q_LORA SPARK_KEYE_VL_MODEL_Q_LORA
#define KEYE_KV_LORA SPARK_KEYE_VL_MODEL_KV_LORA
#define KEYE_QK_NOPE SPARK_KEYE_VL_MODEL_QK_NOPE
#define KEYE_QK_ROPE SPARK_KEYE_VL_MODEL_QK_ROPE
#define KEYE_QK_DIM SPARK_KEYE_VL_MODEL_QK_DIM
#define KEYE_V_DIM SPARK_KEYE_VL_MODEL_V_DIM
#define KEYE_SLOT SPARK_KEYE_VL_MODEL_SLOT
#define KEYE_DENSE_INTER SPARK_KEYE_VL_MODEL_DENSE_INTER
#define KEYE_MOE_INTER SPARK_KEYE_VL_MODEL_MOE_INTER
#define KEYE_EXPERTS SPARK_KEYE_VL_MODEL_EXPERTS
#define KEYE_TOP_K SPARK_KEYE_VL_MODEL_TOP_K
#define KEYE_N_GROUP SPARK_KEYE_VL_MODEL_N_GROUP
#define KEYE_TOPK_GROUP SPARK_KEYE_VL_MODEL_TOPK_GROUP
#define KEYE_PAGE_SLOTS SPARK_KEYE_VL_MODEL_PAGE_SLOTS
#define KEYE_KV_SLOT_BYTES SPARK_KEYE_VL_MODEL_KV_SLOT_BYTES
#define KEYE_KV_PAGE_BYTES (KEYE_KV_SLOT_BYTES * KEYE_PAGE_SLOTS)
#define KEYE_THREADS 256u
#define KEYE_EPS SPARK_KEYE_VL_MODEL_RMS_EPS
#define KEYE_ROUTED_SCALE SPARK_KEYE_VL_MODEL_ROUTED_SCALE
#define KEYE_ROPE_THETA ((float)SPARK_KEYE_VL_MODEL_ROPE_THETA)
#define KEYE_MLA_SCALE SPARK_KEYE_VL_MODEL_MLA_QK_SCALE
#define KEYE_TAG "sparkpipe_keye_vl"
#define KEYE_REPORT_TAG "KEYE-VL-STATE"
#define KeyeBindRefusal CudaStageBindRefusal

typedef CudaStageFrame KeyeFrame;

typedef struct KeyeLayer
{
	const uint16_t *input_norm, *post_norm, *q_a_norm, *kv_a_norm, *uk, *uv, *router;
	const float *router_bias;
	CudaStageWeight q_a, q_b, kv_a, o_proj, ffn_gate_up, ffn_down, shared_gu, shared_down, moe_w1, moe_w3, moe_w2;
} KeyeLayer;

typedef struct KeyeState
{
	CudaStagePackStateC pack;
	uint32_t is_fp8, local_heads, local_experts, expert_first, dense_rows, shared_rows;
	uint32_t context_capacity, gather_units_max, collective_capacity;
	uint64_t partial_stride, comm_bytes, tap_stride;
	const float *inv_freq;
	const uint16_t *final_norm;
	KeyeLayer layers[KEYE_LAYERS];
	int16_t tap_output[KEYE_LAYERS];
	uint16_t *tap_slab;
	CudaStageMlaBuf mla;
	CudaStageMoeBuf moe;
	LmKvShardView kv_views[KEYE_LAYERS];
} KeyeState;

static inline const CudaStageState *KeyeBaseC(const KeyeState *s)
{
	return &s->pack.base;
}

static inline SparkStatus KeyePrepQuery(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t lh = s->local_heads;
	const bool prefill = CudaStagePrefillUnified(step);
	CudaStageMlaBuf *b = &s->mla;
	if ( rows == 1u && !prefill )
	{
		if ( KeyeVlSkl2_glm52_kv_b_key_rope_b1_32(
				KEYE_KV_LORA / 16u, lh, 1u, 0u, 1u, f->stream, b->q, L->uk, step->positions,
				s->inv_freq, b->query, KEYE_QK_NOPE, KEYE_KV_LORA, KEYE_QK_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( LmPerHeadProjectChainLaunchC(
			KEYE_QK_NOPE, KEYE_KV_LORA, KEYE_QK_DIM, 0u, KEYE_SLOT, b->q, L->uk, b->query,
			lh, rows, f->stream, CudaStageExact(step), prefill ? 1u : 0u) != SPARK_GPU_SUCCESS ||
			LmExtractRopePerHeadLaunchC(
				LM_ROPE_INTERLEAVED, 1u, LM_ROPE_FP32, b->q, b->query, step->positions, lh, KEYE_QK_DIM,
				KEYE_QK_NOPE, KEYE_QK_ROPE, KEYE_ROPE_THETA, s->inv_freq, KEYE_SLOT, KEYE_KV_LORA,
				rows, f->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyePrepAttn(
	KeyeState *s, const KeyeFrame *f, const KeyeLayer *L, uint32_t layer_idx)
{
	const CudaStageState *base = KeyeBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	CudaStageMlaBuf *b = &s->mla;
	const bool q_bad =
		CUDA_STAGE_LIN(f, &L->q_a, b->normed, b->q_a, rows, KEYE_HIDDEN, KEYE_Q_LORA) != LM_LAUNCH_OK ||
		NormSkl2_bf16_rmsnorm_pdl_bf16x8(
			rows, 1u, 1u, 0u, 1u, f->stream, b->q_a, L->q_a_norm, b->q_c, KEYE_Q_LORA, KEYE_Q_LORA, KEYE_EPS) !=
			SPARK_GPU_SUCCESS ||
		CUDA_STAGE_LIN(f, &L->q_b, b->q_c, b->q, rows, KEYE_Q_LORA, s->local_heads * KEYE_QK_DIM) != LM_LAUNCH_OK;
	if ( q_bad || CUDA_STAGE_LIN(f, &L->kv_a, b->normed, b->kv, rows, KEYE_HIDDEN, KEYE_SLOT) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( KeyeVlSkl2_m4_kv_prep_store_256(
			rows, 1u, 1u, 0u, 1u, f->stream, b->kv, L->kv_a_norm, s->inv_freq, step->positions,
			store_pos, step->sequence_of_row, &s->kv_views[layer_idx], 0u, KEYE_SLOT, KEYE_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return KeyePrepQuery(s, f, L);
}

static inline SparkStatus KeyeUvOut(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t lh = s->local_heads;
	const uint32_t exact = CudaStageExact(step);
	const bool prefill = CudaStagePrefillUnified(step);
	CudaStageMlaBuf *b = &s->mla;
	SparkGpuError err;
	if ( rows == 1u && !prefill )
		err = KeyeVlSkl2_glm52_kv_b_value_b1_gate_32(
			KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, f->stream, b->latent, L->uv, 0, b->value,
			KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else if ( !prefill && rows == 2u )
		err = KeyeVlSkl2_glm52_kv_b_value_chain_r2(
			KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, f->stream, b->latent, L->uv, 0, b->value,
			lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else if ( !prefill && rows <= 4u )
		err = KeyeVlSkl2_glm52_kv_b_value_chain_r4(
			KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, f->stream, b->latent, L->uv, 0, b->value,
			lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else if ( !prefill && rows <= LM_PROJECT_CHAIN_ROWS )
		err = KeyeVlSkl2_glm52_kv_b_value_chain_r8(
			KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, f->stream, b->latent, L->uv, 0, b->value,
			lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else if ( exact == 0u )
		err = KeyeVlSkl2_glm52_kv_b_value_mma_gate_128(
			KEYE_V_DIM / LM_PROJECT_MMA_OUTPUTS, lh, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS,
			0u, 1u, f->stream, b->latent, L->uv, 0, b->value, lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else
		err = LmPerHeadProjectChainLaunchC(
			KEYE_KV_LORA, KEYE_V_DIM, KEYE_KV_LORA, 0u, KEYE_V_DIM, b->latent, L->uv, b->value,
			lh, rows, f->stream, exact, prefill ? 1u : 0u);
	if ( err != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->o_proj, b->value, b->partial, rows, lh * KEYE_V_DIM, KEYE_HIDDEN) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeGatherKv(
	KeyeState *s, const KeyeFrame *f, const LmKvShardView *kv_view, uint32_t gctx, uint32_t lkeys)
{
	CudaStageMlaBuf *b = &s->mla;
	const uint64_t unit_b = (uint64_t)KEYE_HIDDEN * 2u;
	const uint32_t punits = (uint32_t)(((uint64_t)lkeys * KEYE_KV_SLOT_BYTES + unit_b - 1u) / unit_b);
	if ( KeyeVlSkl2_g5n_gather_meta_32(
			1u, 1u, 1u, 0u, 1u, f->stream, f->step->sequence_of_row, gctx,
			b->gather_seq, b->gather_offset, b->gather_context) != SPARK_GPU_SUCCESS ||
			LmKvShardGatherPackRangeLaunchC(
				*kv_view, b->gather_seq, b->gather_offset, b->gather_context, 1u, 0u,
				LM_KV_SHARD_KEYS_ALL, lkeys, (uint8_t *)b->send, KEYE_PAGE_SLOTS,
				KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, f->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = CudaStageRoundNoWire(
		KeyeBaseC(s), f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, punits, 0u, b->send, b->gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageLatentSpec ls = {
		KEYE_PAGE_SLOTS, KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, KEYE_KV_LORA, KEYE_QK_ROPE, KEYE_SLOT,
		s->local_heads, KEYE_HEADS, 0u, KEYE_MLA_SCALE, (uint64_t)f->step->rows * s->local_heads * KEYE_SLOT,
		(uint64_t)f->step->rows * s->local_heads * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA),
		unit_b / 4u, (uint64_t)punits * unit_b, b->query, 0, 0, 0, 0, b->send, b->received, b->latent,
		b->gather_offset, b->gather_context, b->gathered
	};
	return CudaStageLatentGatherAttend(f, kv_view, &ls);
}

static inline SparkStatus KeyeAttention(
	KeyeState *s, const KeyeFrame *f, const KeyeLayer *L, uint32_t layer_idx)
{
	const CudaStageState *base = KeyeBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t lh = s->local_heads;
	const uint64_t unit_b = (uint64_t)KEYE_HIDDEN * 2u;
	const uint64_t rec_u = unit_b / 4u;
	const uint64_t raw_rec = (uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA);
	const uint64_t p_stride = (raw_rec + rec_u - 1u) / rec_u * rec_u;
	const LmKvShardView *kv_view = &s->kv_views[layer_idx];
	CudaStageMlaBuf *b = &s->mla;
	if ( base->kv_attached == 0u || p_stride > s->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = KeyePrepAttn(s, f, L, layer_idx);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint32_t gctx = (step->gather_context != 0u && step->gather_context <= s->context_capacity)
		? step->gather_context : 0u;
	const uint32_t lkeys = gctx != 0u ? SparkKvShardGatherKeys(kv_view->shard, gctx) : 0u;
	const uint32_t punits = lkeys != 0u ? (uint32_t)(((uint64_t)lkeys * KEYE_KV_SLOT_BYTES + unit_b - 1u) / unit_b) : 0u;
	const bool cap_ok = punits != 0u && punits <= s->gather_units_max &&
		(s->collective_capacity == 0u || punits <= s->collective_capacity);
	if ( CudaStagePrefillUnified(step) && gctx >= rows && cap_ok && (uint64_t)punits * unit_b <= s->comm_bytes )
		st = KeyeGatherKv(s, f, kv_view, gctx, lkeys);
	else
	{
		st = CudaStageRound(
			base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, lh * KEYE_SLOT,
			b->query, b->gathered);
		const CudaStageLatentSpec ls = {
			KEYE_PAGE_SLOTS, KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, KEYE_KV_LORA, KEYE_QK_ROPE, KEYE_SLOT,
			lh, KEYE_HEADS, 0u, KEYE_MLA_SCALE, (uint64_t)rows * lh * KEYE_SLOT, p_stride, rec_u, 0u,
			b->gathered, 0, 0, 0, 0, b->send, b->received, b->latent, 0, 0, 0
		};
		if ( st == SPARK_STATUS_OK )
			st = CudaStageLatentShardAttend(base, f, kv_view, &ls);
	}
	return st == SPARK_STATUS_OK ? KeyeUvOut(s, f, L) : st;
}

static inline SparkStatus KeyeDenseFfn(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	const uint32_t rows = f->step->rows;
	if ( CUDA_STAGE_LIN(f, &L->ffn_gate_up, s->mla.normed, s->moe.gate_up, rows, KEYE_HIDDEN, 2u * s->dense_rows) !=
			LM_LAUNCH_OK ||
			NormSkl2_lm_silu_mul_pdl_bf16x8(
				rows, 1u, 1u, 0u, 1u, f->stream, s->moe.gate_up, s->moe.inter, s->dense_rows, 1u) !=
				SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->ffn_down, s->moe.inter, s->mla.partial, rows, s->dense_rows, KEYE_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeMoeRoute(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes_n = rows * KEYE_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, KEYE_TOP_K, s->local_experts + 1u);
	const uint32_t n_up = (KEYE_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (KEYE_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( CUDA_STAGE_BF16(f, L->router, s->mla.normed, 0, m->router_f32, rows, KEYE_HIDDEN, KEYE_EXPERTS) !=
			LM_LAUNCH_OK ||
			KeyeVlSkl2_ling_group_topk_256(
				(rows + 7u) / 8u, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, rows, KEYE_EXPERTS,
				KEYE_N_GROUP, KEYE_TOPK_GROUP, s->expert_first, s->local_experts, KEYE_ROUTED_SCALE,
				step->route_fault, m->route_expert, m->route_weight) != SPARK_GPU_SUCCESS ||
			KeyeVlSkl2_moe_route_build_packed_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->route_expert, m->route_weight, routes_n, KEYE_TOP_K,
				s->local_experts + 1u, m->group_row_offset, m->route_packed_row, m->route_source_token,
				m->packed_expert, m->packed_weight, tile_m, n_up, m->tile_prefix_up, n_down,
				m->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeMoeFfn(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	const SparkStatus st = KeyeMoeRoute(s, f, L);
	if ( st != SPARK_STATUS_OK )
		return st;
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	CudaStageMoeBuf *m = &s->moe;
	if ( CUDA_STAGE_LIN(f, &L->shared_gu, s->mla.normed, m->shared_gu, rows, KEYE_HIDDEN, 2u * s->shared_rows) !=
			LM_LAUNCH_OK ||
			NormSkl2_lm_silu_mul_pdl_bf16x8(
				rows, 1u, 1u, 0u, 1u, f->stream, m->shared_gu, m->shared_act, s->shared_rows, 1u) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->shared_down, m->shared_act, m->shared_out, rows, s->shared_rows, KEYE_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const LmLocalExpertRoutes routes = CudaStageMoeRoutes(m, rows, KEYE_TOP_K, s->local_experts, step->multiprocessors);
	const CudaStageExpPairSpec es = {
		&L->moe_w1, &L->moe_w3, &L->moe_w2, s->mla.normed, 0u, KEYE_EXPERTS, KEYE_HIDDEN,
		KEYE_MOE_INTER, CudaStageExact(step), CudaStagePrefillWave(step)
	};
	const bool exp_ok = CudaStageMoeUpPair(&routes, m, &es, f->stream) &&
		KeyeVlSkl2_ling_silu_clamp_packed_256(
			LmVecBlocksC(KEYE_MOE_INTER, KEYE_THREADS), rows * KEYE_TOP_K, 1u, 0u, 1u, f->stream,
			m->expert_gate, m->expert_up, m->packed_weight, m->group_row_offset,
			s->local_experts, m->expert_act, KEYE_MOE_INTER, 0u, 3.4e38f) == SPARK_GPU_SUCCESS &&
		CudaStageMoeDown(&routes, m, &es, f->stream);
	if ( !exp_ok ||
			LmMoeLocalWeightedFinalizeLaunch(
				m->expert_out, m->route_packed_row, m->route_expert, m->route_weight, m->shared_out,
				s->mla.partial, rows, KEYE_TOP_K, s->local_experts, KEYE_HIDDEN, f->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	KeyeState *s = (KeyeState *)model;
	const CudaStageStepNorm n = {
		NormSkl2_bf16_rmsnorm_pdl_bf16x8, s->layers[0].input_norm, s->mla.normed, KEYE_HIDDEN, KEYE_EPS, 0u
	};
	return CudaStageStepBeginNorm(KeyeBaseC(s), step, (CudaStageFrame *)frame_void, queue, &n);
}

static inline SparkStatus KeyeTapOut(const KeyeState *s, const KeyeFrame *f, uint32_t index)
{
	if ( s->tap_slab == 0 || s->tap_output[index] < 0 )
		return SPARK_STATUS_OK;
	uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[index] * KEYE_HIDDEN;
	if ( KeyeVlSkl2_m4_tap_copy_bf16_256(
			((KEYE_HIDDEN >> 3u) + KEYE_THREADS - 1u) / KEYE_THREADS, f->step->rows, 1u, 0u, 1u, f->stream,
			f->step->hidden_bf16, dst, f->step->rows, KEYE_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	KeyeState *s = (KeyeState *)model;
	const KeyeFrame *f = (const KeyeFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	const KeyeLayer *L = &s->layers[index];
	(void)queue;
	if ( index >= KEYE_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = KeyeAttention(s, f, L, index);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(KeyeBaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, s->mla.partial, L->post_norm,
			step->hidden_bf16, s->mla.normed, KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = index < KEYE_DENSE_LAYERS ? KeyeDenseFfn(s, f, L) : KeyeMoeFfn(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(KeyeBaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint64_t total = (uint64_t)step->rows * KEYE_HIDDEN;
	const SparkGpuError post_e = index + 1u < KEYE_LAYERS
		? NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, s->mla.partial,
			s->layers[index + 1u].input_norm, step->hidden_bf16, s->mla.normed, KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS)
		: NormSkl2_add_elements_pdl_exact_bf16x8(
			LmVecBlocksC(total, KEYE_THREADS), 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, s->mla.partial, total);
	if ( post_e != SPARK_GPU_SUCCESS || KeyeTapOut(s, f, index) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageLayerDone(KeyeBaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus KeyeStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	KeyeState *s = (KeyeState *)model;
	const SparkStageRunnerStep *step = ((const KeyeFrame *)frame_void)->step;
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( NormSkl2_bf16_rmsnorm_pdl_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->final_norm, s->mla.normed,
			KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(
				step->hidden_bf16, s->mla.normed, (uint64_t)step->rows * KEYE_HIDDEN * sizeof(uint16_t),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(KeyeStepRun, KeyeStepBegin, KeyeStepLayer, KeyeStepEnd, KeyeFrame, KEYE_LAYERS)

static inline SparkStatus KeyeKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	KeyeState *s = (KeyeState *)model;
	return CudaStageKeepMoveTwoViewsC(
		KEYE_PAGE_SLOTS, KEYE_KV_SLOT_BYTES, s->kv_views, KEYE_LAYERS, KEYE_SLOT,
		0u, 0, 0u, 0u, KeyeBaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus KeyeTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	KeyeState *s = (KeyeState *)model;
	return CudaStageTapPlanApplyC(
		KEYE_TAG, "a layer output is its bf16 residual before final RMSNorm", plan,
		s->tap_output, KEYE_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t KeyeAccepts(const SparkStageRunnerConfiguration *cfg)
{
	const uint32_t c = cfg->linear_weight_codec;
	return (c == SPARK_WEIGHT_CODEC_FP8_E4M3 || c == SPARK_WEIGHT_CODEC_BF16) ? 1u : 0u;
}

static inline SparkStatus KeyePrepare(void *model, const SparkStageRunnerConfiguration *cfg)
{
	KeyeState *s = (KeyeState *)model;
	s->is_fp8 = cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	s->context_capacity = cfg->kv_pages_per_sequence * KEYE_PAGE_SLOTS;
	s->collective_capacity = cfg->device_collective != 0 ? cfg->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	KeyeState *s = (KeyeState *)model;
	const uint32_t tp = cfg->tp_degree;
	if ( tp == 0u || (KEYE_MOE_INTER % tp) != 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	s->shared_rows = KEYE_MOE_INTER / tp;
	const CudaStageMoePackSpec m = {
		KEYE_TAG, tp, cfg->tp_rank, KEYE_HIDDEN, KEYE_LAYERS, KEYE_DENSE_LAYERS, KEYE_VOCAB, KEYE_DENSE_INTER,
		KEYE_HEADS, KEYE_EXPERTS, KEYE_TOP_K, KEYE_MOE_INTER, s->is_fp8,
		&s->local_heads, &s->local_experts, &s->expert_first, &s->dense_rows
	};
	const CudaStagePackCheck extra[2] = { { "heads", KEYE_HEADS }, { "shared_rows", s->shared_rows } };
	return CudaStageExpectMoePack(&s->pack.pack, &m, extra, 2u);
}

static inline SparkStatus KeyeShapeFn(void *model)
{
	KeyeState *s = (KeyeState *)model;
	const CudaStageState *st = KeyeBaseC(s);
	const uint64_t unit_bytes = (uint64_t)KEYE_HIDDEN * 2u;
	const uint64_t q_bytes = (uint64_t)st->max_rows * s->local_heads * KEYE_SLOT * 2u;
	s->context_capacity = (s->context_capacity + 63u) / 64u * 64u;
	s->partial_stride = CudaStageRecordStride(
		st->max_rows, (uint64_t)s->local_heads * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA), KEYE_HIDDEN);
	s->comm_bytes = (uint64_t)st->tp_degree * s->partial_stride * 4u;
	s->gather_units_max = (uint32_t)((q_bytes + unit_bytes - 1u) / unit_bytes);
	return SPARK_STATUS_OK;
}

static inline uint64_t KeyePlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	KeyeState *s = (KeyeState *)model;
	const CudaStageState *st = KeyeBaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t deg = st->tp_degree;
	const uint64_t q_bytes = rows * s->local_heads * KEYE_SLOT * 2u;
	const uint64_t gather_bytes = deg * (uint64_t)s->gather_units_max * KEYE_HIDDEN * 2u;
	(void)lane;
	const CudaStageMlaSpec mla = {
		.rows = rows, .q_bytes = q_bytes, .gathered_bytes = CudaStageMaxU64(deg * q_bytes, gather_bytes),
		.comm_bytes = s->comm_bytes, .slots = st->slots, .degree = st->tp_degree, .hidden = KEYE_HIDDEN,
		.q_lora = KEYE_Q_LORA, .q_dim = KEYE_QK_DIM, .kv_slot = KEYE_SLOT, .latent_dim = KEYE_KV_LORA,
		.val_dim = KEYE_V_DIM, .local_heads = s->local_heads, .flags = CUDA_MLA_QLORA
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = KEYE_HIDDEN, .dense_rows = s->dense_rows, .shared_rows = s->shared_rows,
		.experts = KEYE_EXPERTS, .local_experts = s->local_experts, .top_k = KEYE_TOP_K,
		.moe_inter = KEYE_MOE_INTER, .flags = CUDA_MOE_PACKED | CUDA_MOE_GATE_UP | CUDA_MOE_SHARED
	};
	return CudaStagePlaceMoe(CudaStagePlaceMla(0u, &s->mla, &mla, base_ptr), &s->moe, &moe, base_ptr);
}

static inline SparkStatus KeyeHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	KeyeState *s = (KeyeState *)model;
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_softcap = 0.0f;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		KEYE_TAG, &s->pack.pack, KeyeBaseC(s)->tp_degree, KEYE_VOCAB, KEYE_HIDDEN, geometry, false, true, true);
}

static inline SparkStatus KeyeGlobalTensors(void *model, CudaStageTensors *t)
{
	KeyeState *s = (KeyeState *)model;
	CudaStageTensorsAdd(t, "yarn_inv_freq", "f32", (uint64_t)(KEYE_QK_ROPE / 2u) * 4u, (const void **)&s->inv_freq, 0u);
	CudaStageTensorsAdd(t, "final_norm", "bf16", (uint64_t)KEYE_HIDDEN * 2u, (const void **)&s->final_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline void KeyeFfnTensors(const KeyeState *s, uint32_t index, KeyeLayer *L, CudaStageTensors *t)
{
	const uint32_t fp = s->is_fp8;
	if ( index < KEYE_DENSE_LAYERS )
	{
		CudaStageAddLin(t, "ffn_gate_up", &L->ffn_gate_up, (const uint32_t[4]){ 2u * s->dense_rows, KEYE_HIDDEN, fp, 0u });
		CudaStageAddLin(t, "ffn_down", &L->ffn_down, (const uint32_t[4]){ KEYE_HIDDEN, s->dense_rows, fp, 0u });
		return;
	}
	const uint32_t c = fp != 0u ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
	CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)KEYE_EXPERTS * KEYE_HIDDEN * 2u, (const void **)&L->router, 0u);
	CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)KEYE_EXPERTS * 4u, (const void **)&L->router_bias, 0u);
	CudaStageAddLin(t, "shared_gate_up", &L->shared_gu, (const uint32_t[4]){ 2u * s->shared_rows, KEYE_HIDDEN, fp, 0u });
	CudaStageAddLin(t, "shared_down", &L->shared_down, (const uint32_t[4]){ KEYE_HIDDEN, s->shared_rows, fp, 0u });
	CudaStageAddMoeTriplet(
		t, &L->moe_w1, &L->moe_w3, &L->moe_w2,
		(const uint32_t[5]){ c, s->local_experts, KEYE_MOE_INTER, KEYE_HIDDEN, 0u });
}

static inline SparkStatus KeyeLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	KeyeState *s = (KeyeState *)model;
	KeyeLayer *L = &s->layers[index];
	const uint32_t fp = s->is_fp8;
	const uint32_t lh = s->local_heads;
	CudaStageTensorsAdd(t, "input_norm", "bf16", (uint64_t)KEYE_HIDDEN * 2u, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", (uint64_t)KEYE_HIDDEN * 2u, (const void **)&L->post_norm, 0u);
	CudaStageAddLin(t, "attn_q_a", &L->q_a, (const uint32_t[4]){ KEYE_Q_LORA, KEYE_HIDDEN, fp, 0u });
	CudaStageTensorsAdd(t, "attn_q_a_norm", "bf16", (uint64_t)KEYE_Q_LORA * 2u, (const void **)&L->q_a_norm, 0u);
	CudaStageAddLin(t, "attn_q_b", &L->q_b, (const uint32_t[4]){ lh * KEYE_QK_DIM, KEYE_Q_LORA, fp, 0u });
	CudaStageAddLin(t, "attn_kv_a", &L->kv_a, (const uint32_t[4]){ KEYE_SLOT, KEYE_HIDDEN, fp, 0u });
	CudaStageTensorsAdd(t, "attn_kv_a_norm", "bf16", (uint64_t)KEYE_KV_LORA * 2u, (const void **)&L->kv_a_norm, 0u);
	CudaStageTensorsAdd(t, "attn_uk", "bf16", (uint64_t)lh * KEYE_KV_LORA * KEYE_QK_NOPE * 2u, (const void **)&L->uk, 0u);
	CudaStageTensorsAdd(t, "attn_uv", "bf16", (uint64_t)lh * KEYE_V_DIM * KEYE_KV_LORA * 2u, (const void **)&L->uv, 0u);
	CudaStageAddLin(t, "attn_out", &L->o_proj, (const uint32_t[4]){ KEYE_HIDDEN, lh * KEYE_V_DIM, fp, 0u });
	KeyeFfnTensors(s, index, L, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeArrange(void *model)
{
	CudaStageResetTaps(((KeyeState *)model)->tap_output, KEYE_LAYERS);
	return SPARK_STATUS_OK;
}

static inline uint32_t KeyeReportFields(const void *model, CudaStageReportField *fields)
{
	const KeyeState *s = (const KeyeState *)model;
	const CudaStageReportField extra[3] = {
		{ "is_fp8", s->is_fp8 }, { "expert_first", s->expert_first }, { "partial_stride", s->partial_stride }
	};
	return CudaStageReportExtra(KeyeBaseC(s), fields, extra, 3u);
}

static inline void KeyeLaneSharedCopy(void *to_void, const void *from_void)
{
	KeyeState *to = (KeyeState *)to_void;
	const KeyeState *from = (const KeyeState *)from_void;
	CUDA_STAGE_COPY_TAP(to, from);
}
