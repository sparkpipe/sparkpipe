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
#include "sparkpipe/spark_keye_vl_model.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_gpu.h"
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
#define KEYE_FP8_BLOCK 128u
#define KEYE_THREADS 256u
#define KEYE_EPS SPARK_KEYE_VL_MODEL_RMS_EPS
#define KEYE_ROUTED_SCALE SPARK_KEYE_VL_MODEL_ROUTED_SCALE
#define KEYE_ROPE_THETA ((float)SPARK_KEYE_VL_MODEL_ROPE_THETA)
#define KEYE_MLA_SCALE SPARK_KEYE_VL_MODEL_MLA_QK_SCALE
#define KEYE_TAG "sparkpipe_keye_vl"
#define KEYE_REPORT_TAG "KEYE-VL-STATE"

typedef struct KeyeWeight { const void *weight, *scale; } KeyeWeight;

typedef struct KeyeLayer
{
	const uint16_t *input_norm, *post_norm, *q_a_norm, *kv_a_norm, *uk, *uv, *router;
	const float *router_bias;
	KeyeWeight q_a, q_b, kv_a, o_proj, ffn_gate_up, ffn_down, shared_gu, shared_down, moe_w1, moe_w3, moe_w2;
} KeyeLayer;

typedef struct KeyeState
{
	CudaStagePackStateC pack;
	uint32_t is_fp8, local_heads, local_experts, expert_first, dense_rows, shared_rows, context_capacity, gather_units_max, collective_capacity;
	uint64_t partial_stride, comm_bytes, tap_stride;
	const float *inv_freq;
	const uint16_t *final_norm;
	KeyeLayer layers[KEYE_LAYERS];
	int16_t tap_output[KEYE_LAYERS];
	uint16_t *tap_slab, *normed, *partial, *q_a, *q_c, *q, *query, *kv, *gathered, *latent, *value;
	uint16_t *gate_up, *inter, *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gu, *shared_act, *shared_out;
	float *send, *received, *router_f32, *route_weight, *packed_weight;
	uint32_t *gather_seq, *gather_offset, *gather_context;
	uint32_t *route_expert, *packed_expert, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView kv_views[KEYE_LAYERS];
} KeyeState;

typedef struct KeyeFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } KeyeFrame;

static inline CudaStageState *KeyeBase(KeyeState *s) { return &s->pack.base; }
static inline const CudaStageState *KeyeBaseC(const KeyeState *s) { return &s->pack.base; }
static inline uint32_t KeyeExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }

static inline int32_t KeyeLinear(const KeyeWeight *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = KeyeExact(step);
	const bool fp8 = w->scale != 0;
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= 2048u)));
	const LmScaleTensor sc = fp8 ? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_dim, in_dim, 1u, KEYE_FP8_BLOCK) : LmScaleTensorNone();
	return LmLinearDispatchC(fp8 ? LM_FMT_FP8 : LM_FMT_BF16, w->weight, sc, src, dst, 0, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline int32_t KeyeRouterProj(const uint16_t *w, const uint16_t *src, float *dst_f32, uint32_t rows,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = KeyeExact(step);
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && rows > 16u);
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, 0, dst_f32, rows, KEYE_HIDDEN, KEYE_EXPERTS, force_stream, exact, step->multiprocessors, stream);
}

static inline SparkStatus KeyeAttention(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L, uint32_t layer_idx)
{
	const CudaStageState *base = KeyeBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = KeyeExact(step), lh = s->local_heads;
	const bool prefill = CudaStagePrefillUnified(step);
	const uint64_t unit_bytes = (uint64_t)KEYE_HIDDEN * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA) + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *kv_view = &s->kv_views[layer_idx];
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > s->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( KeyeLinear(&L->q_a, s->normed, s->q_a, rows, KEYE_HIDDEN, KEYE_Q_LORA, step, stream) != LM_LAUNCH_OK ||
		NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->q_a, L->q_a_norm, s->q_c, KEYE_Q_LORA, KEYE_Q_LORA, KEYE_EPS) != SPARK_GPU_SUCCESS ||
		KeyeLinear(&L->q_b, s->q_c, s->q, rows, KEYE_Q_LORA, lh * KEYE_QK_DIM, step, stream) != LM_LAUNCH_OK ||
		KeyeLinear(&L->kv_a, s->normed, s->kv, rows, KEYE_HIDDEN, KEYE_SLOT, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( KeyeVlSkl2_m4_kv_prep_store_256(rows, 1u, 1u, 0u, 1u, stream, s->kv, L->kv_a_norm, s->inv_freq, step->positions, store_pos, step->sequence_of_row, kv_view, 0u, KEYE_SLOT, KEYE_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer_idx, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( rows == 1u && !prefill )
	{
		if ( KeyeVlSkl2_glm52_kv_b_key_rope_b1_32(KEYE_KV_LORA / 16u, lh, 1u, 0u, 1u, stream, s->q, L->uk, step->positions, s->inv_freq, s->query, KEYE_QK_NOPE, KEYE_KV_LORA, KEYE_QK_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmPerHeadProjectChainLaunchC(KEYE_QK_NOPE, KEYE_KV_LORA, KEYE_QK_DIM, 0u, KEYE_SLOT, s->q, L->uk, s->query, lh, rows, stream, exact, prefill ? 1u : 0u) != SPARK_GPU_SUCCESS ||
		LmExtractRopePerHeadLaunchC(LM_ROPE_INTERLEAVED, 1u, LM_ROPE_FP32, s->q, s->query, step->positions, lh, KEYE_QK_DIM, KEYE_QK_NOPE, KEYE_QK_ROPE, KEYE_ROPE_THETA, s->inv_freq, KEYE_SLOT, KEYE_KV_LORA, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t gather_ctx = (step->gather_context != 0u && step->gather_context <= s->context_capacity) ? step->gather_context : 0u;
	const uint32_t local_kv_keys = gather_ctx != 0u ? SparkKvShardGatherKeys(kv_view->shard, gather_ctx) : 0u;
	const uint32_t kv_pack_units = local_kv_keys != 0u ? (uint32_t)(((uint64_t)local_kv_keys * KEYE_KV_SLOT_BYTES + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
	const bool use_kv_gather = prefill && gather_ctx >= rows && kv_pack_units != 0u && kv_pack_units <= s->gather_units_max &&
		(s->collective_capacity == 0u || kv_pack_units <= s->collective_capacity) && kv_rank_stride <= s->comm_bytes;
	if ( use_kv_gather )
	{
		LmKvShardGatherAllView all_view;
		memset(&all_view, 0, sizeof(all_view));
		if ( KeyeVlSkl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, step->sequence_of_row, gather_ctx, s->gather_seq, s->gather_offset, s->gather_context) != SPARK_GPU_SUCCESS ||
			LmKvShardGatherPackRangeLaunchC(*kv_view, s->gather_seq, s->gather_offset, s->gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL, local_kv_keys, (uint8_t *)s->send, KEYE_PAGE_SLOTS, KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, s->send, s->gathered)) != SPARK_STATUS_OK ) return status;
		if ( LmKvShardGatherAllViewInitC(&all_view, KEYE_PAGE_SLOTS, 1u, kv_view->pages, kv_view->shard, (const uint8_t *)s->gathered, kv_rank_stride, s->gather_offset, s->gather_context) != 0 )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LmLatentShardAttendHeadsLaunchC(KEYE_PAGE_SLOTS, KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, KEYE_KV_LORA, KEYE_QK_ROPE, LmKvShardGatherAllToAnyView(all_view), s->query, (uint64_t)rows * lh * KEYE_SLOT, lh, lh, step->sequence_of_row, step->context_length, step->positions, 0, 0u, 0u, KEYE_MLA_SCALE, s->send, (uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA), lh, 1u, rows, stream, 0, 0, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
			LmLatentShardMergeLaunchC(KEYE_KV_LORA, s->send, (uint64_t)rows * lh * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA), 1u, lh, s->latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint64_t query_stride = (uint64_t)rows * lh * KEYE_SLOT;
		if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, lh * KEYE_SLOT, s->query, s->gathered)) != SPARK_STATUS_OK ) return status;
		if ( LmLatentShardAttendHeadsLaunchC(KEYE_PAGE_SLOTS, KEYE_KV_PAGE_BYTES, KEYE_KV_SLOT_BYTES, KEYE_KV_LORA, KEYE_QK_ROPE, LmKvShardToAnyView(*kv_view), s->gathered, query_stride, lh, KEYE_HEADS, step->sequence_of_row, step->context_length, step->positions, 0, 0u, 0u, KEYE_MLA_SCALE, s->send, partial_stride, lh, 1u, rows, stream, 0, 0, 4u, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, s->send, s->received)) != SPARK_STATUS_OK ) return status;
		if ( LmLatentShardMergeLaunchC(KEYE_KV_LORA, s->received, partial_stride, degree, lh, s->latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkGpuError uv_err = SPARK_GPU_SUCCESS;
	if ( rows == 1u && !prefill )
		uv_err = KeyeVlSkl2_glm52_kv_b_value_b1_gate_32(KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else if ( !prefill && rows <= LM_PROJECT_CHAIN_ROWS )
		uv_err = rows == 2u ? KeyeVlSkl2_glm52_kv_b_value_chain_r2(KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u)
			: (rows <= 4u ? KeyeVlSkl2_glm52_kv_b_value_chain_r4(KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u)
			: KeyeVlSkl2_glm52_kv_b_value_chain_r8(KEYE_V_DIM / 16u, lh, 1u, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u));
	else if ( exact == 0u )
		uv_err = KeyeVlSkl2_glm52_kv_b_value_mma_gate_128(KEYE_V_DIM / LM_PROJECT_MMA_OUTPUTS, lh, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, stream, s->latent, L->uv, 0, s->value, lh, rows, KEYE_KV_LORA, KEYE_V_DIM, KEYE_V_DIM, 0u, 0u);
	else
		uv_err = LmPerHeadProjectChainLaunchC(KEYE_KV_LORA, KEYE_V_DIM, KEYE_KV_LORA, 0u, KEYE_V_DIM, s->latent, L->uv, s->value, lh, rows, stream, exact, prefill ? 1u : 0u);
	if ( uv_err != SPARK_GPU_SUCCESS || KeyeLinear(&L->o_proj, s->value, s->partial, rows, lh * KEYE_V_DIM, KEYE_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t KeyeExpertProj(const KeyeState *s, const LmLocalExpertRoutes *routes, const KeyeWeight *w, const uint16_t *src, uint16_t *dst,
	uint32_t is_down, uint32_t in_dim, uint32_t out_dim, uint32_t exact, SparkGpuStream stream, bool force_stream)
{
	const LmWeightFormat fmt = w->scale != 0 ? LM_FMT_FP8 : LM_FMT_BF16;
	const LmScaleTensor sc = w->scale != 0 ? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, s->local_experts, out_dim, in_dim, 1u, KEYE_FP8_BLOCK) : LmScaleTensorNone();
	if ( exact == 0u && (force_stream || routes->rows >= 32u) )
	{
		const uint32_t exp_loc = (uint32_t)(((uint64_t)routes->routes * s->local_experts + KEYE_EXPERTS - 1u) / KEYE_EXPERTS);
		const int32_t st = LmStreamGemmGroupedC(fmt, w->weight, sc, src, dst, routes->group_row_offset,
			is_down != 0u ? 0 : routes->route_source_token, routes->local_experts, exp_loc > 0u ? exp_loc : 1u, in_dim, out_dim, routes->multiprocessors, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return is_down != 0u ? LmLocalExpertsDownC(fmt, routes, w->weight, sc, src, dst, in_dim, out_dim, stream, exact)
		: LmLocalExpertsUpC(fmt, routes, w->weight, sc, src, dst, in_dim, out_dim, stream, exact);
}

static inline SparkStatus KeyeDenseFfn(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	if ( KeyeLinear(&L->ffn_gate_up, s->normed, s->gate_up, f->step->rows, KEYE_HIDDEN, 2u * s->dense_rows, f->step, f->stream) != LM_LAUNCH_OK ||
		NormSkl2_lm_silu_mul_pdl_bf16x8(f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->gate_up, s->inter, s->dense_rows, 1u) != SPARK_GPU_SUCCESS ||
		KeyeLinear(&L->ffn_down, s->inter, s->partial, f->step->rows, s->dense_rows, KEYE_HIDDEN, f->step, f->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeMoeFfn(KeyeState *s, const KeyeFrame *f, const KeyeLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const uint32_t rows = step->rows, routes_n = rows * KEYE_TOP_K, exact = KeyeExact(step);
	const bool pw = CudaStagePrefillWave(step);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, KEYE_TOP_K, s->local_experts + 1u);
	const uint32_t n_up = (KEYE_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (KEYE_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const LmLocalExpertRoutes routes = {
		s->group_row_offset, s->route_source_token, s->tile_prefix_up, s->tile_prefix_down,
		rows, routes_n, KEYE_TOP_K, s->local_experts, step->multiprocessors != 0u ? step->multiprocessors : 48u
	};
	if ( KeyeRouterProj(L->router, s->normed, s->router_f32, rows, step, stream) != LM_LAUNCH_OK ||
		KeyeVlSkl2_ling_group_topk_256((rows + 7u) / 8u, 1u, 1u, 0u, 1u, stream, s->router_f32, L->router_bias, rows, KEYE_EXPERTS, KEYE_N_GROUP, KEYE_TOPK_GROUP, s->expert_first, s->local_experts, KEYE_ROUTED_SCALE, step->route_fault, s->route_expert, s->route_weight) != SPARK_GPU_SUCCESS ||
		KeyeVlSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, s->route_expert, s->route_weight, routes_n, KEYE_TOP_K, s->local_experts + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_down, s->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( KeyeLinear(&L->shared_gu, s->normed, s->shared_gu, rows, KEYE_HIDDEN, 2u * s->shared_rows, step, stream) != LM_LAUNCH_OK ||
		NormSkl2_lm_silu_mul_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, s->shared_gu, s->shared_act, s->shared_rows, 1u) != SPARK_GPU_SUCCESS ||
		KeyeLinear(&L->shared_down, s->shared_act, s->shared_out, rows, s->shared_rows, KEYE_HIDDEN, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( KeyeExpertProj(s, &routes, &L->moe_w1, s->normed, s->expert_gate, 0u, KEYE_HIDDEN, KEYE_MOE_INTER, exact, stream, pw) != LM_LAUNCH_OK ||
		KeyeExpertProj(s, &routes, &L->moe_w3, s->normed, s->expert_up, 0u, KEYE_HIDDEN, KEYE_MOE_INTER, exact, stream, pw) != LM_LAUNCH_OK ||
		KeyeVlSkl2_ling_silu_clamp_packed_256(LmVecBlocksC(KEYE_MOE_INTER, KEYE_THREADS), routes_n, 1u, 0u, 1u, stream, s->expert_gate, s->expert_up, s->packed_weight, s->group_row_offset, s->local_experts, s->expert_act, KEYE_MOE_INTER, 0u, 3.4e38f) != SPARK_GPU_SUCCESS ||
		KeyeExpertProj(s, &routes, &L->moe_w2, s->expert_act, s->expert_out, 1u, KEYE_MOE_INTER, KEYE_HIDDEN, exact, stream, pw) != LM_LAUNCH_OK ||
		LmMoeLocalWeightedFinalizeLaunch(s->expert_out, s->route_packed_row, s->route_expert, s->route_weight, s->shared_out, s->partial, rows, KEYE_TOP_K, s->local_experts, KEYE_HIDDEN, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	KeyeState *s = (KeyeState *)model;
	KeyeFrame *f = (KeyeFrame *)frame_void;
	const CudaStageState *base = KeyeBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)queue;
	const SparkStatus st = CudaStageCheckTreeBeginC(step, false, 0);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( NormSkl2_bf16_rmsnorm_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->layers[0].input_norm, s->normed, KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	f->step = step; f->stream = stream;
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	KeyeState *s = (KeyeState *)model;
	const KeyeFrame *f = (const KeyeFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	const KeyeLayer *L = &s->layers[index];
	SparkStatus status;
	(void)queue;
	if ( index >= KEYE_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = KeyeAttention(s, f, L, index)) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(KeyeBaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->partial, L->post_norm, step->hidden_bf16, s->normed, KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = (index < KEYE_DENSE_LAYERS ? KeyeDenseFfn(s, f, L) : KeyeMoeFfn(s, f, L))) != SPARK_STATUS_OK ) return status;
	if ( (status = CudaStageAllReduceSum(KeyeBaseC(s), stream, s->partial, step->rows)) != SPARK_STATUS_OK ) return status;
	if ( index + 1u < KEYE_LAYERS )
	{
		if ( NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->partial, s->layers[index + 1u].input_norm, step->hidden_bf16, s->normed, KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( NormSkl2_add_elements_pdl_exact_bf16x8(LmVecBlocksC((uint64_t)step->rows * KEYE_HIDDEN, KEYE_THREADS), 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->partial, (uint64_t)step->rows * KEYE_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * KEYE_HIDDEN;
		if ( KeyeVlSkl2_m4_tap_copy_bf16_256(((KEYE_HIDDEN >> 3u) + KEYE_THREADS - 1u) / KEYE_THREADS, step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, dst, step->rows, KEYE_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(KeyeBaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus KeyeStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	KeyeState *s = (KeyeState *)model;
	const SparkStageRunnerStep *step = ((const KeyeFrame *)frame_void)->step;
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( NormSkl2_bf16_rmsnorm_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, s->final_norm, s->normed, KEYE_HIDDEN, KEYE_HIDDEN, KEYE_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(step->hidden_bf16, s->normed, (uint64_t)step->rows * KEYE_HIDDEN * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(KeyeStepRun, KeyeStepBegin, KeyeStepLayer, KeyeStepEnd, KeyeFrame, KEYE_LAYERS)

static inline SparkStatus KeyeKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	KeyeState *s = (KeyeState *)model;
	return CudaStageKeepMoveTwoViewsC(KEYE_PAGE_SLOTS, KEYE_KV_SLOT_BYTES, s->kv_views, KEYE_LAYERS, KEYE_SLOT,
		0u, 0, 0u, 0u, KeyeBaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus KeyeTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	KeyeState *s = (KeyeState *)model;
	return CudaStageTapPlanApplyC(KEYE_TAG, "a layer output is its bf16 residual before final RMSNorm", plan, s->tap_output, KEYE_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t KeyeAccepts(const SparkStageRunnerConfiguration *cfg)
{
	return (cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16) ? 1u : 0u;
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
	if ( tp == 0u || (KEYE_HEADS % tp) != 0u || (KEYE_EXPERTS % tp) != 0u || (KEYE_DENSE_INTER % tp) != 0u ||
		(KEYE_MOE_INTER % tp) != 0u || (KEYE_VOCAB % tp) != 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	const uint32_t le = KEYE_EXPERTS / tp, ef = cfg->tp_rank * le, dr = KEYE_DENSE_INTER / tp, sr = KEYE_MOE_INTER / tp;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", tp }, { "tp_rank", cfg->tp_rank }, { "hidden", KEYE_HIDDEN }, { "layers", KEYE_LAYERS },
		{ "dense_layers", KEYE_DENSE_LAYERS }, { "heads", KEYE_HEADS }, { "vocab_rows", KEYE_VOCAB / tp },
		{ "dense_rows", dr }, { "shared_rows", sr }, { "experts", KEYE_EXPERTS }, { "local_experts", le },
		{ "expert_first", ef }, { "top_k", KEYE_TOP_K }, { "moe_intermediate", KEYE_MOE_INTER }, { "is_fp8", s->is_fp8 }
	};
	const SparkStatus st = CUDA_STAGE_PACK_EXPECT(KEYE_TAG, &s->pack.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	s->local_heads = KEYE_HEADS / tp;
	s->local_experts = le;
	s->expert_first = ef;
	s->dense_rows = dr;
	s->shared_rows = sr;
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeShapeFn(void *model)
{
	KeyeState *s = (KeyeState *)model;
	const CudaStageState *st = KeyeBaseC(s);
	const uint64_t unit_bytes = (uint64_t)KEYE_HIDDEN * sizeof(uint16_t);
	const uint64_t q_bytes = (uint64_t)st->max_rows * s->local_heads * KEYE_SLOT * sizeof(uint16_t);
	s->context_capacity = (s->context_capacity + 63u) / 64u * 64u;
	s->partial_stride = CudaStageRecordStride(st->max_rows, (uint64_t)s->local_heads * LM_LATENT_SHARD_RECORD_FLOATS(KEYE_KV_LORA), KEYE_HIDDEN);
	s->comm_bytes = (uint64_t)st->tp_degree * s->partial_stride * sizeof(float);
	s->gather_units_max = (uint32_t)((q_bytes + unit_bytes - 1u) / unit_bytes);
	return SPARK_STATUS_OK;
}

static inline uint64_t KeyePlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	KeyeState *s = (KeyeState *)model;
	const CudaStageState *st = KeyeBaseC(s);
	const uint64_t rows = st->max_rows, b2 = sizeof(uint16_t), width = rows * KEYE_HIDDEN * b2, routes = rows * KEYE_TOP_K;
	const uint64_t deg = st->tp_degree, groups = s->local_experts + 2u;
	const uint64_t q_bytes = rows * s->local_heads * KEYE_SLOT * b2;
	const uint64_t gather_bytes = deg * (uint64_t)s->gather_units_max * KEYE_HIDDEN * b2;
	const uint64_t gathered_sz = deg * q_bytes > gather_bytes ? deg * q_bytes : gather_bytes;
	(void)lane;
	const CudaStageSlice scratch[] = {
		{ (void **)&s->normed, width }, { (void **)&s->partial, width },
		{ (void **)&s->q_a, rows * KEYE_Q_LORA * b2 }, { (void **)&s->q_c, rows * KEYE_Q_LORA * b2 },
		{ (void **)&s->q, rows * s->local_heads * KEYE_QK_DIM * b2 }, { (void **)&s->query, q_bytes },
		{ (void **)&s->kv, rows * KEYE_SLOT * b2 }, { (void **)&s->gathered, gathered_sz },
		{ (void **)&s->latent, rows * s->local_heads * KEYE_KV_LORA * b2 },
		{ (void **)&s->value, rows * s->local_heads * KEYE_V_DIM * b2 },
		{ (void **)&s->gather_seq, sizeof(uint32_t) }, { (void **)&s->gather_offset, (uint64_t)st->slots * sizeof(uint32_t) }, { (void **)&s->gather_context, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&s->send, s->comm_bytes }, { (void **)&s->received, s->comm_bytes },
		{ (void **)&s->gate_up, rows * 2u * s->dense_rows * b2 }, { (void **)&s->inter, rows * s->dense_rows * b2 },
		{ (void **)&s->router_f32, rows * KEYE_EXPERTS * sizeof(float) },
		{ (void **)&s->route_expert, routes * sizeof(uint32_t) }, { (void **)&s->packed_expert, routes * sizeof(uint32_t) },
		{ (void **)&s->route_weight, routes * sizeof(float) }, { (void **)&s->packed_weight, routes * sizeof(float) },
		{ (void **)&s->group_row_offset, groups * sizeof(uint32_t) }, { (void **)&s->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&s->route_source_token, routes * sizeof(uint32_t) }, { (void **)&s->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&s->tile_prefix_down, groups * sizeof(uint32_t) },
		{ (void **)&s->expert_gate, routes * KEYE_MOE_INTER * b2 }, { (void **)&s->expert_up, routes * KEYE_MOE_INTER * b2 },
		{ (void **)&s->expert_act, routes * KEYE_MOE_INTER * b2 }, { (void **)&s->expert_out, routes * KEYE_HIDDEN * b2 },
		{ (void **)&s->shared_gu, rows * 2u * s->shared_rows * b2 }, { (void **)&s->shared_act, rows * s->shared_rows * b2 },
		{ (void **)&s->shared_out, width },
	};
	return CUDA_STAGE_PLACE(scratch, base_ptr);
}

static inline SparkStatus KeyeHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	KeyeState *s = (KeyeState *)model;
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_softcap = 0.0f;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(KEYE_TAG, &s->pack.pack, KeyeBaseC(s)->tp_degree, KEYE_VOCAB, KEYE_HIDDEN, geometry, false, true, true);
}

static inline void KeyeAddLinear(const KeyeState *s, CudaStageTensors *t, const char *name, uint64_t rows, uint32_t cols, KeyeWeight *w)
{
	if ( s->is_fp8 != 0u )
		CudaStageTensorsAddFp8Block(t, name, rows, cols, KEYE_FP8_BLOCK, &w->weight, &w->scale, 0u);
	else
	{
		w->scale = 0;
		CudaStageTensorsAdd(t, name, "bf16", rows * cols * sizeof(uint16_t), &w->weight, 0u);
	}
}

static inline SparkStatus KeyeGlobalTensors(void *model, CudaStageTensors *t)
{
	KeyeState *s = (KeyeState *)model;
	CudaStageTensorsAdd(t, "yarn_inv_freq", "f32", (uint64_t)(KEYE_QK_ROPE / 2u) * sizeof(float), (const void **)&s->inv_freq, 0u);
	CudaStageTensorsAdd(t, "final_norm", "bf16", (uint64_t)KEYE_HIDDEN * sizeof(uint16_t), (const void **)&s->final_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	KeyeState *s = (KeyeState *)model;
	KeyeLayer *L = &s->layers[index];
	const uint64_t H = KEYE_HIDDEN, b2 = sizeof(uint16_t);
	CudaStageTensorsAdd(t, "input_norm", "bf16", H * b2, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", H * b2, (const void **)&L->post_norm, 0u);
	KeyeAddLinear(s, t, "attn_q_a", KEYE_Q_LORA, KEYE_HIDDEN, &L->q_a);
	CudaStageTensorsAdd(t, "attn_q_a_norm", "bf16", (uint64_t)KEYE_Q_LORA * b2, (const void **)&L->q_a_norm, 0u);
	KeyeAddLinear(s, t, "attn_q_b", (uint64_t)s->local_heads * KEYE_QK_DIM, KEYE_Q_LORA, &L->q_b);
	KeyeAddLinear(s, t, "attn_kv_a", KEYE_SLOT, KEYE_HIDDEN, &L->kv_a);
	CudaStageTensorsAdd(t, "attn_kv_a_norm", "bf16", (uint64_t)KEYE_KV_LORA * b2, (const void **)&L->kv_a_norm, 0u);
	CudaStageTensorsAdd(t, "attn_uk", "bf16", (uint64_t)s->local_heads * KEYE_KV_LORA * KEYE_QK_NOPE * b2, (const void **)&L->uk, 0u);
	CudaStageTensorsAdd(t, "attn_uv", "bf16", (uint64_t)s->local_heads * KEYE_V_DIM * KEYE_KV_LORA * b2, (const void **)&L->uv, 0u);
	KeyeAddLinear(s, t, "attn_out", H, s->local_heads * KEYE_V_DIM, &L->o_proj);
	if ( index < KEYE_DENSE_LAYERS )
	{
		KeyeAddLinear(s, t, "ffn_gate_up", 2u * (uint64_t)s->dense_rows, KEYE_HIDDEN, &L->ffn_gate_up);
		KeyeAddLinear(s, t, "ffn_down", H, s->dense_rows, &L->ffn_down);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)KEYE_EXPERTS * H * b2, (const void **)&L->router, 0u);
		CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)KEYE_EXPERTS * sizeof(float), (const void **)&L->router_bias, 0u);
		KeyeAddLinear(s, t, "shared_gate_up", 2u * (uint64_t)s->shared_rows, KEYE_HIDDEN, &L->shared_gu);
		KeyeAddLinear(s, t, "shared_down", H, s->shared_rows, &L->shared_down);
		KeyeAddLinear(s, t, "moe_w1", (uint64_t)s->local_experts * KEYE_MOE_INTER, KEYE_HIDDEN, &L->moe_w1);
		KeyeAddLinear(s, t, "moe_w3", (uint64_t)s->local_experts * KEYE_MOE_INTER, KEYE_HIDDEN, &L->moe_w3);
		KeyeAddLinear(s, t, "moe_w2", (uint64_t)s->local_experts * KEYE_HIDDEN, KEYE_MOE_INTER, &L->moe_w2);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus KeyeBindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus KeyeArrange(void *model)
{
	KeyeState *s = (KeyeState *)model;
	for ( uint32_t i = 0u; i < KEYE_LAYERS; ++i ) s->tap_output[i] = -1;
	return SPARK_STATUS_OK;
}

static inline uint32_t KeyeReportFields(const void *model, CudaStageReportField *fields)
{
	const KeyeState *s = (const KeyeState *)model;
	const CudaStageState *st = KeyeBaseC(s);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows },
		{ "is_fp8", s->is_fp8 }, { "expert_first", s->expert_first }, { "partial_stride", s->partial_stride }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static inline void KeyeLaneSharedCopy(void *to_void, const void *from_void)
{
	KeyeState *to = (KeyeState *)to_void;
	const KeyeState *from = (const KeyeState *)from_void;
	to->tap_slab = from->tap_slab;
	to->tap_stride = from->tap_stride;
	memcpy(to->tap_output, from->tap_output, sizeof(to->tap_output));
	KeyeBase(to)->kv_error = KeyeBaseC(from)->kv_error;
}
