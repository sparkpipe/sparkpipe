#pragma once

#include "sparkpipe/spark_beam_model.h"
#include "sparkpipe/spark_cuda_stage_common.h"
#include "skl2_beam_embedded.h"

#define BEAM_TP BEAM_TP_DEGREE
#define BEAM_HIDDEN SPARK_BEAM_MODEL_HIDDEN
#define BEAM_LAYERS SPARK_BEAM_MODEL_LAYERS
#define BEAM_FULL_LAYERS SPARK_BEAM_MODEL_FULL_LAYERS
#define BEAM_SLIDING_LAYERS SPARK_BEAM_MODEL_SLIDING_LAYERS
#define BEAM_DENSE_LAYERS SPARK_BEAM_MODEL_DENSE_LAYERS
#define BEAM_VOCAB SPARK_BEAM_MODEL_VOCAB
#define BEAM_HEADS SPARK_BEAM_MODEL_HEADS
#define BEAM_KV_HEADS SPARK_BEAM_MODEL_KV_HEADS
#define BEAM_HEAD_DIM SPARK_BEAM_MODEL_HEAD_DIM
#define BEAM_Q_WIDTH SPARK_BEAM_MODEL_Q_WIDTH
#define BEAM_FUSED_QKV SPARK_BEAM_MODEL_FUSED_QKV
#define BEAM_WINDOW SPARK_BEAM_MODEL_WINDOW
#define BEAM_DENSE_INTER SPARK_BEAM_MODEL_DENSE_INTER
#define BEAM_MOE_INTER SPARK_BEAM_MODEL_MOE_INTER
#define BEAM_EXPERTS SPARK_BEAM_MODEL_EXPERTS
#define BEAM_TOP_K SPARK_BEAM_MODEL_TOP_K
#define BEAM_N_GROUP SPARK_BEAM_MODEL_N_GROUP
#define BEAM_TOPK_GROUP SPARK_BEAM_MODEL_TOPK_GROUP
#define BEAM_PAGE_SLOTS SPARK_BEAM_MODEL_PAGE_SLOTS
#define BEAM_KV_SLOT_BYTES SPARK_BEAM_MODEL_KV_SLOT_BYTES
#define BEAM_KV_PAGE_BYTES (BEAM_KV_SLOT_BYTES * BEAM_PAGE_SLOTS)
#define BEAM_THREADS 256u
#define BEAM_PACK_ALIGNMENT SPARK_NAMED_PACK_ALIGNMENT
#define BEAM_EPS SPARK_BEAM_MODEL_RMS_EPS
#define BEAM_ROPE_THETA SPARK_BEAM_MODEL_ROPE_THETA
#define BEAM_ATTN_SCALE SPARK_BEAM_MODEL_ATTN_SCALE
#define BEAM_ROUTED_SCALE SPARK_BEAM_MODEL_ROUTED_SCALE
#define BEAM_LOGIT_SOFTCAP SPARK_BEAM_MODEL_LOGIT_SOFTCAP
#define BEAM_TAG "sparkpipe_beam"
#define BEAM_NAME "beam"
#define BEAM_REPORT_TAG "BEAM-STATE"

typedef CudaStagePrefillSeqPlan BeamPrefillPlan;
typedef CudaStageFrame BeamFrame;

typedef struct BeamLayer
{
	const float *input_norm, *post_attn_norm, *pre_ffn_norm, *post_ffn_norm;
	const float *q_norm, *k_norm, *gate_bias, *router, *router_bias;
	CudaStageWeight qkv, gate, out, ffn_gate_up, ffn_down, moe_w1, moe_w3, moe_w2;
	float h_scale_attn, r_scale_attn, h_scale_mlp, r_scale_mlp;
	uint32_t full, kv_index;
} BeamLayer;

typedef struct BeamState
{
	CudaStagePackStateC pack;
	uint32_t is_fp8, local_heads, rank_width, local_qkv_rows, dense_rows, local_experts, expert_first, rope_uploaded;
	uint64_t record_stride, tap_stride;
	const float *head_norm;
	float rope_host[BEAM_HEAD_DIM];
	BeamLayer layers[BEAM_LAYERS];
	int16_t tap_output[BEAM_LAYERS];
	float *rope_turns, *send, *received;
	uint16_t *normed, *partial, *attn_local, *attn_gathered, *gate_buf, *query, *kv_cur, *merged, *tap_slab;
	CudaStageMoeBuf moe;
	LmKvShardView sliding_views[BEAM_SLIDING_LAYERS], full_views[BEAM_FULL_LAYERS];
} BeamState;

static inline const CudaStageState *BeamBaseC(const BeamState *s)
{
	return &s->pack.base;
}

static inline SparkStatus BeamLocalPrep(
	BeamState *s, const BeamFrame *f, const BeamLayer *L, const LmKvShardView *view)
{
	const CudaStageState *base = BeamBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t q_first = base->tp_rank * s->local_heads;
	const uint32_t kv_first = q_first / (BEAM_HEADS / BEAM_KV_HEADS);
	const uint32_t local_hpr = s->local_qkv_rows / BEAM_HEAD_DIM;
	const float *t_hi = s->rope_turns;
	const float *t_lo = s->rope_turns + (BEAM_HEAD_DIM / 2u);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = L->full != 0u
		? BeamSkl2_beam_attn_prep_store_local_nope(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, step->rows,
			BEAM_HEADS, BEAM_KV_HEADS, base->tp_degree, local_hpr, q_first, s->local_heads, kv_first, 1u, BEAM_EPS)
		: BeamSkl2_beam_attn_prep_store_local_rope(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, step->rows,
			BEAM_HEADS, BEAM_KV_HEADS, base->tp_degree, local_hpr, q_first, s->local_heads, kv_first, 1u, BEAM_EPS);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static const uint32_t kBeamPrefillKids[8] = {
	BEAMSKL2_g4_prior_kv_direct_256, BEAMSKL2_g4_prior_kv_pack_256, BEAMSKL2_g4_prior_kv_unpack_256,
	BEAMSKL2_g4_local_prefill_attn_128_q2, BEAMSKL2_g4_local_prefill_attn_128_q2_c,
	BEAMSKL2_g4_local_prefill_attn_128_q4, BEAMSKL2_g4_local_prefill_attn_128_q4_c,
	BEAMSKL2_g4_local_prefill_merge_128
};

static const CudaStagePrefillModel kBeamPrefillModel = {
	BeamSkl2LaunchArgs, kBeamPrefillKids, BEAM_HIDDEN, BEAM_HEADS, BEAM_KV_HEADS, BEAM_HEAD_DIM, BEAM_ATTN_SCALE
};

static inline SparkStatus BeamLocalPrefill(
	BeamState *s, const BeamFrame *f, const BeamLayer *L, const CudaStagePrefillScan *acc, uint32_t a2a_units)
{
	if ( BeamLocalPrep(s, f, L, acc->view) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	const CudaStageLocalPrefillSpec sp = {
		&kBeamPrefillModel, s->local_heads, a2a_units, s->record_stride,
		s->query, s->kv_cur, s->merged, s->send, s->received
	};
	return CudaStageRunLocalPrefill(BeamBaseC(s), f, acc, &sp);
}

static inline SparkStatus BeamAttnSharded(
	BeamState *s, const BeamFrame *f, const BeamLayer *L, uint32_t units)
{
	const CudaStageState *base = BeamBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const bool full = L->full != 0u;
	const LmKvShardView *view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	const uint32_t gx = (BEAM_HEADS + 2u * BEAM_KV_HEADS + 7u) / 8u;
	const uint32_t local_hpr = s->local_qkv_rows / BEAM_HEAD_DIM;
	const float *t_hi = s->rope_turns;
	const float *t_lo = s->rope_turns + (BEAM_HEAD_DIM / 2u);
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	const uint64_t stride = (uint64_t)units * BEAM_HIDDEN * sizeof(uint16_t) / sizeof(float);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = full
		? BeamSkl2_beam_attn_prep_store_nope(
			gx, step->rows, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, step->rows, BEAM_HEADS,
			BEAM_KV_HEADS, base->tp_degree, local_hpr, BEAM_EPS)
		: BeamSkl2_beam_attn_prep_store_rope(
			gx, step->rows, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, step->rows, BEAM_HEADS,
			BEAM_KV_HEADS, base->tp_degree, local_hpr, BEAM_EPS);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const CudaStageGqaSpec gqa = {
		BEAM_PAGE_SLOTS, BEAM_KV_PAGE_BYTES, BEAM_KV_SLOT_BYTES, BEAM_KV_HEADS, BEAM_HEAD_DIM, BEAM_HEAD_DIM,
		BEAM_HEADS, full ? 0u : BEAM_WINDOW, units, BEAM_ATTN_SCALE, stride, s->query, s->send, s->received
	};
	const SparkStatus st = CudaStageGqaShardAttend(base, f, view, &gqa);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( LmGqaShardMergeLaunchC(
			BEAM_HEAD_DIM, s->received, stride, base->tp_degree, BEAM_HEADS, base->tp_rank,
			s->merged, step->rows, f->stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamRunAttn(
	BeamState *s, const BeamFrame *f, const BeamLayer *L, const LmKvShardView *view, uint32_t units)
{
	uint32_t a2a_u = 0u;
	BeamPrefillPlan plan;
	CudaStagePrefillScan acc = { .plan = &plan, .view = view };
	const CudaStagePrefillGate g = {
		BEAM_HIDDEN, BEAM_HEADS, BEAM_KV_HEADS, s->local_heads, BEAM_HEAD_DIM,
		L->full != 0u ? 0u : BEAM_WINDOW, s->record_stride, &a2a_u
	};
	return CudaStagePlanLocalPrefill(BeamBaseC(s), f->step, view->shard, &g, &acc)
		? BeamLocalPrefill(s, f, L, &acc, a2a_u)
		: BeamAttnSharded(s, f, L, units);
}

static inline SparkStatus BeamAttention(BeamState *s, const BeamFrame *f, const BeamLayer *L)
{
	const CudaStageState *base = BeamBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const bool full = L->full != 0u;
	const uint32_t rows = step->rows;
	const uint32_t deg = base->tp_degree;
	const uint64_t unit_b = (uint64_t)BEAM_HIDDEN * sizeof(uint16_t);
	const uint64_t rec_b = (uint64_t)rows * LmGqaShardRecordFloats(BEAM_HEADS, BEAM_HEAD_DIM, deg) * sizeof(float);
	const uint32_t units = (uint32_t)((rec_b + unit_b - 1u) / unit_b);
	const uint64_t stride = (uint64_t)units * unit_b / sizeof(float);
	const LmKvShardView *view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	if ( base->kv_attached == 0u || stride > s->record_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CUDA_STAGE_LIN(f, &L->qkv, s->normed, s->attn_local, rows, BEAM_HIDDEN, s->local_qkv_rows) != LM_LAUNCH_OK ||
			CUDA_STAGE_LIN(f, &L->gate, s->normed, s->gate_buf, rows, BEAM_HIDDEN, s->rank_width) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, s->local_qkv_rows,
		s->attn_local, s->attn_gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	st = BeamRunAttn(s, f, L, view, units);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( BeamSkl2_beam_attn_gate_bias_128(
			rows, 1u, 1u, 0u, 1u, f->stream, s->merged, s->gate_buf, L->gate_bias, rows, s->local_heads) !=
			SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->out, s->merged, s->partial, rows, s->rank_width, BEAM_HIDDEN) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamDenseFfn(BeamState *s, const BeamFrame *f, const BeamLayer *L)
{
	const uint32_t rows = f->step->rows;
	if ( CUDA_STAGE_LIN(f, &L->ffn_gate_up, s->normed, s->moe.gate_up, rows, BEAM_HIDDEN, 2u * s->dense_rows) !=
			LM_LAUNCH_OK ||
			BeamSkl2_swiglu_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, f->stream, s->moe.gate_up, s->moe.inter, s->dense_rows) !=
				SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->ffn_down, s->moe.inter, s->partial, rows, s->dense_rows, BEAM_HIDDEN) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamMoeRoute(BeamState *s, const BeamFrame *f, const BeamLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes_n = rows * BEAM_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, BEAM_TOP_K, s->local_experts + 1u);
	const uint32_t n_up = (BEAM_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (BEAM_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( BeamSkl2_raon1_router_f32_256(
				(BEAM_EXPERTS + 7u) / 8u, rows, 1u, 0u, 1u, f->stream, L->router, s->normed, m->router_f32,
				rows, BEAM_HIDDEN, BEAM_EXPERTS) != SPARK_GPU_SUCCESS ||
			BeamSkl2_ling_group_topk_256(
				(rows + 7u) / 8u, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, rows, BEAM_EXPERTS,
				BEAM_N_GROUP, BEAM_TOPK_GROUP, s->expert_first, s->local_experts, BEAM_ROUTED_SCALE,
				step->route_fault, m->route_expert, m->route_weight) != SPARK_GPU_SUCCESS ||
			BeamSkl2_moe_route_build_packed_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->route_expert, m->route_weight, routes_n, BEAM_TOP_K,
				s->local_experts + 1u, m->group_row_offset, m->route_packed_row, m->route_source_token,
				m->packed_expert, m->packed_weight, tile_m, n_up, m->tile_prefix_up, n_down,
				m->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamMoeFfn(BeamState *s, const BeamFrame *f, const BeamLayer *L)
{
	const SparkStatus rst = BeamMoeRoute(s, f, L);
	if ( rst != SPARK_STATUS_OK )
		return rst;
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes_n = rows * BEAM_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const LmLocalExpertRoutes routes = CudaStageMoeRoutes(m, rows, BEAM_TOP_K, s->local_experts, step->multiprocessors);
	const CudaStageExpPairSpec pair = {
		&L->moe_w1, &L->moe_w3, &L->moe_w2, s->normed, 0u,
		BEAM_EXPERTS, BEAM_HIDDEN, BEAM_MOE_INTER, CudaStageExact(step), CudaStagePrefillWave(step)
	};
	if ( !CudaStageMoeUpPair(&routes, m, &pair, f->stream) ||
			BeamSkl2_ling_silu_clamp_packed_256(
				LmVecBlocksC(BEAM_MOE_INTER, BEAM_THREADS), routes_n, 1u, 0u, 1u, f->stream,
				m->expert_gate, m->expert_up, m->packed_weight, m->group_row_offset,
				s->local_experts, m->expert_act, BEAM_MOE_INTER, 0u, 3.4e38f) != SPARK_GPU_SUCCESS ||
			!CudaStageMoeDown(&routes, m, &pair, f->stream) ||
			BeamSkl2_route_moe_finalize_256(
				LmVecBlocksC(BEAM_HIDDEN, BEAM_THREADS), rows, 1u, 0u, 1u, f->stream, m->expert_out,
				m->route_packed_row, m->route_expert, m->route_weight, 0, s->partial,
				BEAM_TOP_K, s->local_experts, BEAM_HIDDEN, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	BeamState *s = (BeamState *)model;
	BeamFrame *f = (BeamFrame *)frame_void;
	const SparkStatus st = CudaStageStepInit(BeamBaseC(s), step, f, queue, 0u);
	if ( st != SPARK_STATUS_OK )
		return st;
	return CudaStageEnsureRope(s->rope_turns, s->rope_host, (uint32_t)sizeof(s->rope_host), &s->rope_uploaded, f->stream);
}

static inline SparkStatus BeamTapOut(const BeamState *s, const BeamFrame *f, uint32_t index)
{
	if ( s->tap_slab == 0 || s->tap_output[index] < 0 )
		return SPARK_STATUS_OK;
	const SparkStageRunnerStep *step = f->step;
	uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[index] * BEAM_HIDDEN;
	if ( BeamSkl2_m4_tap_copy_bf16_256(
			((BEAM_HIDDEN >> 3u) + BEAM_THREADS - 1u) / BEAM_THREADS, step->rows, 1u, 0u, 1u, f->stream,
			step->hidden_bf16, dst, step->rows, BEAM_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	BeamState *s = (BeamState *)model;
	const BeamFrame *f = (const BeamFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	const BeamLayer *L = &s->layers[index];
	(void)queue;
	if ( index >= BEAM_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( BeamSkl2_rmsnorm_pdl_exact_5120_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, 0, L->input_norm, s->normed, BEAM_EPS) !=
			SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus status = BeamAttention(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(BeamBaseC(s), f->stream, s->partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( BeamSkl2_beam_post_norm_depth_add_256(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->partial, L->post_attn_norm, step->hidden_bf16,
			step->rows, BEAM_HIDDEN, BEAM_EPS, L->h_scale_attn, L->r_scale_attn) != SPARK_GPU_SUCCESS ||
			BeamSkl2_rmsnorm_pdl_exact_5120_bf16x8(
				step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, 0, L->pre_ffn_norm, s->normed, BEAM_EPS) !=
				SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = SparkBeamIsDenseMlp(index) != 0u ? BeamDenseFfn(s, f, L) : BeamMoeFfn(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(BeamBaseC(s), f->stream, s->partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( BeamSkl2_beam_post_norm_depth_add_256(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->partial, L->post_ffn_norm, step->hidden_bf16,
			step->rows, BEAM_HIDDEN, BEAM_EPS, L->h_scale_mlp, L->r_scale_mlp) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( BeamTapOut(s, f, index) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageLayerDone(BeamBaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus BeamStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	if ( status != SPARK_STATUS_OK )
		return status;
	BeamState *s = (BeamState *)model;
	const BeamFrame *f = (const BeamFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	(void)queue;
	if ( BeamSkl2_rmsnorm_pdl_exact_5120_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, 0, s->head_norm, s->normed, BEAM_EPS) !=
			SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(
				step->hidden_bf16, s->normed, (uint64_t)step->rows * BEAM_HIDDEN * sizeof(uint16_t),
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(BeamStep, BeamStepBegin, BeamStepLayer, BeamStepEnd, BeamFrame, BEAM_LAYERS)

static inline SparkStatus BeamKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	BeamState *s = (BeamState *)model;
	const uint32_t kv_elems = 2u * BEAM_KV_HEADS * BEAM_HEAD_DIM;
	return CudaStageKeepMoveTwoViewsC(
		BEAM_PAGE_SLOTS, BEAM_KV_SLOT_BYTES, s->sliding_views, BEAM_SLIDING_LAYERS, kv_elems,
		BEAM_KV_SLOT_BYTES, s->full_views, BEAM_FULL_LAYERS, kv_elems, BeamBaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus BeamTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	BeamState *s = (BeamState *)model;
	return CudaStageTapPlanApplyC(
		BEAM_TAG, "a layer output is its bf16 residual after post_ffn depth-scaled add", plan,
		s->tap_output, BEAM_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t BeamAccepts(const SparkStageRunnerConfiguration *cfg)
{
	const uint32_t c = cfg->linear_weight_codec;
	return (c == SPARK_WEIGHT_CODEC_BF16 || c == SPARK_WEIGHT_CODEC_FP8_E4M3) ? 1u : 0u;
}

static inline SparkStatus BeamPrepare(void *model, const SparkStageRunnerConfiguration *cfg)
{
	((BeamState *)model)->is_fp8 = cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	BeamState *s = (BeamState *)model;
	const uint32_t tp = cfg->tp_degree;
	if ( tp == 0u || (BEAM_FUSED_QKV % tp) != 0u || ((BEAM_FUSED_QKV / tp) % BEAM_HEAD_DIM) != 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	const CudaStageMoePackSpec m = {
		BEAM_TAG, tp, cfg->tp_rank, BEAM_HIDDEN, BEAM_LAYERS, BEAM_DENSE_LAYERS, BEAM_VOCAB, BEAM_DENSE_INTER,
		BEAM_HEADS, BEAM_EXPERTS, BEAM_TOP_K, BEAM_MOE_INTER, s->is_fp8,
		&s->local_heads, &s->local_experts, &s->expert_first, &s->dense_rows
	};
	const CudaStagePackCheck extra[2] = { { "full_layers", BEAM_FULL_LAYERS }, { "sliding_window", BEAM_WINDOW } };
	const SparkStatus st = CudaStageExpectMoePack(&s->pack.pack, &m, extra, 2u);
	if ( st != SPARK_STATUS_OK )
		return st;
	s->rank_width = s->local_heads * BEAM_HEAD_DIM;
	s->local_qkv_rows = BEAM_FUSED_QKV / tp;
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamShapeFn(void *model)
{
	BeamState *s = (BeamState *)model;
	const CudaStageState *st = BeamBaseC(s);
	s->record_stride = CudaStageRecordStride(
		st->max_rows, LmGqaShardRecordFloats(BEAM_HEADS, BEAM_HEAD_DIM, st->tp_degree), BEAM_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t BeamPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	BeamState *s = (BeamState *)model;
	const CudaStageState *st = BeamBaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t b2 = sizeof(uint16_t);
	const uint64_t comm = (uint64_t)st->tp_degree * s->record_stride * sizeof(float);
	const CudaStageSlice attn[] = {
		{ (void **)&s->normed, rows * BEAM_HIDDEN * b2 },
		{ (void **)&s->partial, rows * BEAM_HIDDEN * b2 },
		{ (void **)&s->attn_local, rows * s->local_qkv_rows * b2 },
		{ (void **)&s->attn_gathered, rows * BEAM_FUSED_QKV * b2 },
		{ (void **)&s->gate_buf, rows * s->rank_width * b2 },
		{ (void **)&s->query, rows * BEAM_Q_WIDTH * b2 },
		{ (void **)&s->kv_cur, rows * 2u * BEAM_HEAD_DIM * b2 },
		{ (void **)&s->send, comm },
		{ (void **)&s->received, comm },
		{ (void **)&s->merged, rows * s->rank_width * b2 },
		{ (void **)&s->rope_turns, lane == 0u ? (uint64_t)BEAM_HEAD_DIM * sizeof(float) : 0u },
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = BEAM_HIDDEN, .dense_rows = s->dense_rows, .experts = BEAM_EXPERTS,
		.local_experts = s->local_experts, .top_k = BEAM_TOP_K, .moe_inter = BEAM_MOE_INTER,
		.flags = CUDA_MOE_PACKED | CUDA_MOE_GATE_UP
	};
	const uint64_t off = CUDA_STAGE_PLACE(attn, base_ptr);
	return CudaStagePlaceMoe(off, &s->moe, &moe, base_ptr);
}

static inline SparkStatus BeamHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	BeamState *s = (BeamState *)model;
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_softcap = BEAM_LOGIT_SOFTCAP;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		BEAM_TAG, &s->pack.pack, BeamBaseC(s)->tp_degree, BEAM_VOCAB, BEAM_HIDDEN, geometry, false, true, true);
}

static inline SparkStatus BeamGlobalTensors(void *model, CudaStageTensors *t)
{
	BeamState *s = (BeamState *)model;
	CudaStageTensorsAdd(t, "head_norm", "f32", (uint64_t)BEAM_HIDDEN * sizeof(float), (const void **)&s->head_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline void BeamFfnTensors(const BeamState *s, BeamLayer *L, uint32_t index, CudaStageTensors *t)
{
	const uint32_t fp = s->is_fp8;
	if ( SparkBeamIsDenseMlp(index) != 0u )
	{
		const uint32_t gu = 2u * s->dense_rows;
		CudaStageAddLin(t, "ffn_gate_up", &L->ffn_gate_up, (const uint32_t[4]){ gu, BEAM_HIDDEN, fp, gu });
		CudaStageAddLin(t, "ffn_down", &L->ffn_down, (const uint32_t[4]){ BEAM_HIDDEN, s->dense_rows, fp, BEAM_HIDDEN });
		return;
	}
	const uint32_t c = fp != 0u ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
	CudaStageTensorsAdd(
		t, "router", "f32", (uint64_t)BEAM_EXPERTS * BEAM_HIDDEN * sizeof(float), (const void **)&L->router, BEAM_EXPERTS);
	CudaStageTensorsAdd(
		t, "router_bias", "f32", (uint64_t)BEAM_EXPERTS * sizeof(float), (const void **)&L->router_bias, BEAM_EXPERTS);
	CudaStageAddMoeTriplet(
		t, &L->moe_w1, &L->moe_w3, &L->moe_w2, (const uint32_t[5]){ c, s->local_experts, BEAM_MOE_INTER, BEAM_HIDDEN, 0u });
}

static inline SparkStatus BeamLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	BeamState *s = (BeamState *)model;
	BeamLayer *L = &s->layers[index];
	const uint32_t fp = s->is_fp8;
	const uint64_t H = BEAM_HIDDEN;
	const uint64_t hb = H * sizeof(float);
	CudaStageTensorsAdd(t, "input_norm", "f32", hb, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_attn_norm", "f32", hb, (const void **)&L->post_attn_norm, 0u);
	CudaStageTensorsAdd(t, "pre_ffn_norm", "f32", hb, (const void **)&L->pre_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_norm", "f32", hb, (const void **)&L->post_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "q_norm", "f32", (uint64_t)BEAM_HEAD_DIM * sizeof(float), (const void **)&L->q_norm, 0u);
	CudaStageTensorsAdd(t, "k_norm", "f32", (uint64_t)BEAM_HEAD_DIM * sizeof(float), (const void **)&L->k_norm, 0u);
	CudaStageTensorsAdd(
		t, "attn_gate_bias", "f32", (uint64_t)s->local_heads * sizeof(float),
		(const void **)&L->gate_bias, s->local_heads);
	CudaStageAddLin(t, "attn_qkv", &L->qkv, (const uint32_t[4]){ s->local_qkv_rows, BEAM_HIDDEN, fp, s->local_qkv_rows });
	CudaStageAddLin(t, "attn_gate", &L->gate, (const uint32_t[4]){ s->rank_width, BEAM_HIDDEN, fp, s->rank_width });
	CudaStageAddLin(t, "attn_out", &L->out, (const uint32_t[4]){ BEAM_HIDDEN, s->rank_width, fp, BEAM_HIDDEN });
	BeamFfnTensors(s, L, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamArrange(void *model)
{
	BeamState *s = (BeamState *)model;
	uint32_t sliding = 0u;
	uint32_t full = 0u;
	for ( uint32_t i = 0u; i < BEAM_LAYERS; ++i )
	{
		BeamLayer *L = &s->layers[i];
		const double a_idx = (double)(2u * (i + 1u));
		const double m_idx = a_idx + 1.0;
		L->full = SparkBeamIsFullAttn(i);
		L->kv_index = L->full != 0u ? full++ : sliding++;
		L->h_scale_attn = (float)(1.0 / sqrt(a_idx));
		L->r_scale_attn = (float)sqrt((a_idx - 1.0) / a_idx);
		L->h_scale_mlp = (float)(1.0 / sqrt(m_idx));
		L->r_scale_mlp = (float)sqrt((m_idx - 1.0) / m_idx);
		s->tap_output[i] = -1;
	}
	CudaStageBuildRopeTurns(s->rope_host, BEAM_HEAD_DIM, BEAM_ROPE_THETA);
	s->rope_uploaded = 0u;
	if ( full != BEAM_FULL_LAYERS || sliding != BEAM_SLIDING_LAYERS )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus BeamUpload(void *model)
{
	BeamState *s = (BeamState *)model;
	if ( SparkGpuMemcpy(s->rope_turns, s->rope_host, sizeof(s->rope_host), SPARK_GPU_COPY_HOST_TO_DEVICE) !=
			SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->rope_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t BeamReportFields(const void *model, CudaStageReportField *fields)
{
	const BeamState *s = (const BeamState *)model;
	const CudaStageReportField extra[3] = {
		{ "is_fp8", s->is_fp8 }, { "expert_first", s->expert_first }, { "record_stride", s->record_stride }
	};
	return CudaStageReportExtra(BeamBaseC(s), fields, extra, 3u);
}

static inline void BeamLaneSharedCopy(void *to_void, const void *from_void)
{
	BeamState *to = (BeamState *)to_void;
	const BeamState *from = (const BeamState *)from_void;
	to->rope_turns = from->rope_turns;
	to->rope_uploaded = from->rope_uploaded;
	memcpy(to->rope_host, from->rope_host, sizeof(to->rope_host));
	CUDA_STAGE_COPY_TAP(to, from);
}

static const CudaStageKvViewDesc kBeamKv[2] = {
	{ 0u, BEAM_SLIDING_LAYERS, 0u, BEAM_PAGE_SLOTS, BEAM_KV_PAGE_BYTES, BEAM_KV_SLOT_BYTES, 0u,
		offsetof(BeamState, sliding_views), 0 },
	{ 1u, BEAM_FULL_LAYERS, 0u, BEAM_PAGE_SLOTS, BEAM_KV_PAGE_BYTES, BEAM_KV_SLOT_BYTES, 0u,
		offsetof(BeamState, full_views), 0 }
};

static const SparkGpuStageSpec kBeamSpec = {
	BEAM_TAG, BEAM_REPORT_TAG, 0, BEAM_TP, BEAM_HIDDEN, BEAM_VOCAB, BEAM_LAYERS, BEAM_EPS,
	BEAM_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(BeamState), SPARK_STATUS_UNSUPPORTED, kBeamKv, 2u,
	BeamAccepts, BeamPrepare, BeamConfigCheck, BeamShapeFn, BeamPlan, BeamHead, BeamGlobalTensors,
	BeamLayerTensors, 0, CudaStageBindRefusal, BeamArrange, BeamUpload, 0, 0, BeamReportFields, 0, 0,
	BeamLaneSharedCopy, 0, 0
};

static inline SparkStatus BeamOpen(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kBeamSpec, request, model, geometry);
}
