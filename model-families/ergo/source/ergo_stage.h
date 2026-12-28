#pragma once

#include "inference/kernels/dense_rows.h"
#include "sparkpipe/spark_cuda_stage_common.h"
#include "skl2_ergo_embedded.h"

#define ERGO_TP SPARK_ERGO_TP16_STAGE_TP_DEGREE
#define ERGO_HIDDEN SPARK_ERGO_TP16_STAGE_HIDDEN
#define ERGO_LAYERS SPARK_ERGO_TP16_STAGE_LAYERS
#define ERGO_FULL_LAYERS SPARK_ERGO_TP16_STAGE_FULL_LAYERS
#define ERGO_SLIDING_LAYERS SPARK_ERGO_TP16_STAGE_SLIDING_LAYERS
#define ERGO_VOCAB SPARK_ERGO_TP16_STAGE_VOCAB
#define ERGO_HEADS SPARK_ERGO_TP16_STAGE_HEADS
#define ERGO_KV_HEADS SPARK_ERGO_TP16_STAGE_KV_HEADS
#define ERGO_HEAD_DIM SPARK_ERGO_TP16_STAGE_HEAD_DIM
#define ERGO_FUSED_QKV SPARK_ERGO_TP16_STAGE_FUSED_QKV
#define ERGO_WINDOW SPARK_ERGO_TP16_STAGE_WINDOW
#define ERGO_DENSE_INTER SPARK_ERGO_TP16_STAGE_DENSE_INTER
#define ERGO_SHARED_INTER SPARK_ERGO_TP16_STAGE_SHARED_INTER
#define ERGO_MOE_INTER SPARK_ERGO_TP16_STAGE_MOE_INTER
#define ERGO_EXPERTS SPARK_ERGO_TP16_STAGE_EXPERTS
#define ERGO_LOCAL_EXPERTS (ERGO_EXPERTS / ERGO_TP)
#define ERGO_TOP_K SPARK_ERGO_TP16_STAGE_TOP_K
#define ERGO_PAGE_SLOTS SPARK_ERGO_TP16_STAGE_PAGE_SLOTS
#define ERGO_KV_SLOT_BYTES SPARK_ERGO_TP16_STAGE_SLOT_BYTES
#define ERGO_KV_PAGE_BYTES (ERGO_KV_SLOT_BYTES * ERGO_PAGE_SLOTS)
#define ERGO_RANK_HEADS (ERGO_HEADS / ERGO_TP)
#define ERGO_RANK_WIDTH (ERGO_RANK_HEADS * ERGO_HEAD_DIM)
#define ERGO_QKV_LOCAL_ROWS (ERGO_FUSED_QKV / ERGO_TP)
#define ERGO_DENSE_ROWS (ERGO_DENSE_INTER / ERGO_TP)
#define ERGO_SHARED_ROWS (ERGO_SHARED_INTER / ERGO_TP)
#define ERGO_THREADS 256u
#define ERGO_PACK_ALIGNMENT SPARK_NAMED_PACK_ALIGNMENT
#define ERGO_EPSILON 1.0e-12f
#define ERGO_ROPE_THETA 1000000.0f
#define ERGO_ATTN_SCALE 0.08838834764831845f
#define ERGO_ROUTED_SCALE 2.8284271247461903f
#define ERGO_TAG "sparkpipe_ergo"
#define ERGO_NAME "ergo"
#define ERGO_REPORT_TAG "ERGO-STATE"

static inline bool ErgoIsFull(uint32_t layer)
{
	return ((layer + 1u) % 4u) == 0u;
}

typedef CudaStagePrefillSeqPlan ErgoPrefillSeqPlan;
typedef CudaStageFrame ErgoFrame;

typedef struct ErgoLayer
{
	const float *input_norm, *post_attn_norm, *post_attn_res_scale, *ffn_norm, *post_ffn_norm, *post_ffn_res_scale;
	const float *q_norm, *k_norm, *router_bias, *expert_output_norm, *shared_output_norm;
	const uint16_t *qkv, *out, *ffn_up, *ffn_down, *router, *shared_up, *shared_down;
	CudaStageWeight moe_up, moe_down;
	uint32_t full, kv_index;
} ErgoLayer;

typedef struct ErgoState
{
	CudaStagePackStateC pack;
	uint32_t expert_first, rope_uploaded;
	uint64_t record_stride, tap_stride;
	const float *head_norm;
	float rope_host[ERGO_HEAD_DIM];
	ErgoLayer layers[ERGO_LAYERS];
	int16_t tap_output[ERGO_LAYERS];
	float *residual_f32, *rope_turns, *send, *received;
	uint16_t *normed, *partial, *moe_ar_buf, *attn_local, *attn_gathered, *query, *kv_cur, *merged, *tap_slab;
	CudaStageMoeBuf moe;
	LmKvShardView sliding_views[ERGO_SLIDING_LAYERS], full_views[ERGO_FULL_LAYERS];
} ErgoState;

static inline const CudaStageState *ErgoBaseC(const ErgoState *s)
{
	return &s->pack.base;
}

static inline SparkStatus ErgoLocalPrep(
	ErgoState *s, const ErgoFrame *f, const ErgoLayer *L, const LmKvShardView *view)
{
	const CudaStageState *base = ErgoBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const uint32_t q_first = base->tp_rank * ERGO_RANK_HEADS;
	const uint32_t kv_first = q_first / (ERGO_HEADS / ERGO_KV_HEADS);
	const uint32_t local_v4 = (ERGO_FUSED_QKV / base->tp_degree) >> 2u;
	const float *t_hi = s->rope_turns;
	const float *t_lo = s->rope_turns + (ERGO_HEAD_DIM / 2u);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = L->full != 0u
		? ErgoSkl2_ergo_attn_prep_store_local_nope(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, step->rows,
			ERGO_HEADS, ERGO_KV_HEADS, base->tp_degree, local_v4, q_first, ERGO_RANK_HEADS, kv_first, 1u, ERGO_EPSILON)
		: ErgoSkl2_ergo_attn_prep_store_local_rope(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			step->positions, step->sequence_of_row, t_hi, t_lo, view, s->query, s->kv_cur, step->rows,
			ERGO_HEADS, ERGO_KV_HEADS, base->tp_degree, local_v4, q_first, ERGO_RANK_HEADS, kv_first, 1u, ERGO_EPSILON);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static const uint32_t kErgoPrefillKids[8] = {
	ERGOSKL2_g4_prior_kv_direct_256, ERGOSKL2_g4_prior_kv_pack_256, ERGOSKL2_g4_prior_kv_unpack_256,
	ERGOSKL2_g4_local_prefill_attn_128_q2, ERGOSKL2_g4_local_prefill_attn_128_q2_c,
	ERGOSKL2_g4_local_prefill_attn_128_q4, ERGOSKL2_g4_local_prefill_attn_128_q4_c,
	ERGOSKL2_g4_local_prefill_merge_128
};

static const CudaStagePrefillModel kErgoPrefillModel = {
	ErgoSkl2LaunchArgs, kErgoPrefillKids, ERGO_HIDDEN, ERGO_HEADS, ERGO_KV_HEADS, ERGO_HEAD_DIM, ERGO_ATTN_SCALE
};

static inline SparkStatus ErgoLocalPrefill(
	ErgoState *s, const ErgoFrame *f, const ErgoLayer *L, const CudaStagePrefillScan *scan, uint32_t a2a_units)
{
	if ( ErgoLocalPrep(s, f, L, scan->view) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	const CudaStageLocalPrefillSpec sp = {
		&kErgoPrefillModel, ERGO_RANK_HEADS, a2a_units, s->record_stride,
		s->query, s->kv_cur, s->merged, s->send, s->received
	};
	return CudaStageRunLocalPrefill(ErgoBaseC(s), f, scan, &sp);
}

static inline SparkStatus ErgoMergeGqa(ErgoState *s, const ErgoFrame *f, uint64_t stride)
{
	const CudaStageState *base = ErgoBaseC(s);
	const SparkGpuError me = ERGO_HEADS / base->tp_degree == 4u
		? ErgoSkl2_mimo_gqa_shard_merge_h4_128(
			f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->received, stride, base->tp_degree, base->tp_rank,
			s->merged, (const float *)0)
		: LmGqaShardMergeLaunchC(
			ERGO_HEAD_DIM, s->received, stride, base->tp_degree, ERGO_HEADS, base->tp_rank,
			s->merged, f->step->rows, f->stream, 0);
	if ( me != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoAttnSharded(
	ErgoState *s, const ErgoFrame *f, const ErgoLayer *L, uint32_t units)
{
	const CudaStageState *base = ErgoBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const bool full = L->full != 0u;
	const LmKvShardView *view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	const uint32_t gx = (ERGO_HEADS + 2u * ERGO_KV_HEADS + 7u) / 8u;
	const uint32_t local_v4 = (ERGO_FUSED_QKV / base->tp_degree) >> 2u;
	const float *t_hi = s->rope_turns;
	const float *t_lo = s->rope_turns + (ERGO_HEAD_DIM / 2u);
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	const uint64_t stride = (uint64_t)units * ERGO_HIDDEN * sizeof(uint16_t) / sizeof(float);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = full
		? ErgoSkl2_ergo_attn_prep_store_nope(
			gx, step->rows, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, step->rows, ERGO_HEADS,
			ERGO_KV_HEADS, base->tp_degree, local_v4, ERGO_EPSILON)
		: ErgoSkl2_ergo_attn_prep_store_rope(
			gx, step->rows, 1u, 0u, 1u, f->stream, s->attn_gathered, L->q_norm, L->k_norm, step->positions,
			store_pos, step->sequence_of_row, t_hi, t_lo, view, s->query, step->rows, ERGO_HEADS,
			ERGO_KV_HEADS, base->tp_degree, local_v4, ERGO_EPSILON);
	CudaStageRowState(base, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const CudaStageGqaSpec gqa = {
		ERGO_PAGE_SLOTS, ERGO_KV_PAGE_BYTES, ERGO_KV_SLOT_BYTES, ERGO_KV_HEADS, ERGO_HEAD_DIM, ERGO_HEAD_DIM,
		ERGO_HEADS, full ? 0u : ERGO_WINDOW, units, ERGO_ATTN_SCALE, stride, s->query, s->send, s->received
	};
	const SparkStatus st = CudaStageGqaShardAttend(base, f, view, &gqa);
	return st == SPARK_STATUS_OK ? ErgoMergeGqa(s, f, stride) : st;
}

static inline SparkStatus ErgoRunAttn(
	ErgoState *s, const ErgoFrame *f, const ErgoLayer *L, const LmKvShardView *view, uint32_t units)
{
	uint32_t a2a_u = 0u;
	ErgoPrefillSeqPlan plan;
	CudaStagePrefillScan scan = { .plan = &plan, .view = view };
	const CudaStagePrefillGate g = {
		ERGO_HIDDEN, ERGO_HEADS, ERGO_KV_HEADS, ERGO_RANK_HEADS, ERGO_HEAD_DIM,
		L->full != 0u ? 0u : ERGO_WINDOW, s->record_stride, &a2a_u
	};
	return CudaStagePlanLocalPrefill(ErgoBaseC(s), f->step, view->shard, &g, &scan)
		? ErgoLocalPrefill(s, f, L, &scan, a2a_u)
		: ErgoAttnSharded(s, f, L, units);
}

static inline SparkStatus ErgoAttention(ErgoState *s, const ErgoFrame *f, const ErgoLayer *L)
{
	const CudaStageState *base = ErgoBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	const bool full = L->full != 0u;
	const uint32_t rows = step->rows;
	const uint32_t deg = base->tp_degree;
	const uint32_t local_rows = ERGO_FUSED_QKV / deg;
	const uint64_t unit_b = (uint64_t)ERGO_HIDDEN * sizeof(uint16_t);
	const uint64_t rec_b = (uint64_t)rows * LmGqaShardRecordFloats(ERGO_HEADS, ERGO_HEAD_DIM, deg) * sizeof(float);
	const uint32_t units = (uint32_t)((rec_b + unit_b - 1u) / unit_b);
	const uint64_t stride = (uint64_t)units * unit_b / sizeof(float);
	const LmKvShardView *view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index];
	if ( base->kv_attached == 0u || stride > s->record_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CUDA_STAGE_BF16(f, L->qkv, s->normed, s->attn_local, 0, rows, ERGO_HIDDEN, local_rows) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, local_rows,
		s->attn_local, s->attn_gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	st = ErgoRunAttn(s, f, L, view, units);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( CUDA_STAGE_BF16(f, L->out, s->merged, s->partial, 0, rows, ERGO_RANK_WIDTH, ERGO_HIDDEN) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError ErgoMxfp4Run(
	const ErgoState *s, const ErgoFrame *f, const CudaStageWeight *w, uint32_t max_m, bool is_up)
{
	const uint32_t routes = f->step->rows * ERGO_TOP_K;
	const uint32_t in_dim = is_up ? ERGO_HIDDEN : ERGO_MOE_INTER;
	const uint32_t out_dim = is_up ? ERGO_MOE_INTER : ERGO_HIDDEN;
	const uint16_t *act = is_up ? s->normed : s->moe.expert_act;
	uint16_t *out = is_up ? s->moe.expert_act : s->moe.expert_out;
	const uint32_t *rst = is_up ? s->moe.route_source_token : 0;
	uint32_t sh = 0u;
	const CudaStageMxfp4Grid g = {
		f->step->multiprocessors, 2u, max_m, ERGO_LOCAL_EXPERTS, routes, out_dim, 128u
	};
	const uint32_t blks = CudaStageMxfp4Blocks(&g, &sh);
	const uint8_t *wt = (const uint8_t *)w->weight;
	const uint8_t *sc = (const uint8_t *)w->scale;
	if ( max_m == 1u && is_up )
		return ErgoSkl2_ergo_mxfp4_experts_m1_up_relu2_256(
			blks, 1u, 1u, sh, 1u, f->stream, wt, sc, 0, 0, act, out, s->moe.group_row_offset,
			rst, ERGO_LOCAL_EXPERTS, in_dim, out_dim);
	if ( max_m == 1u )
		return ErgoSkl2_mimo_mxfp4_experts_m1_w2_256(
			blks, 1u, 1u, sh, 1u, f->stream, wt, sc, 0, 0, act, out, s->moe.group_row_offset,
			0, ERGO_LOCAL_EXPERTS, in_dim, out_dim);
	if ( is_up )
		return ErgoSkl2_ergo_mxfp4_experts_m4_up_relu2_256(
			blks, 1u, 1u, sh, 1u, f->stream, wt, sc, 0, 0, act, out, s->moe.group_row_offset,
			rst, ERGO_LOCAL_EXPERTS, in_dim, out_dim);
	return ErgoSkl2_mimo_mxfp4_experts_m4_w2_256(
		blks, 1u, 1u, sh, 1u, f->stream, wt, sc, 0, 0, act, out, s->moe.group_row_offset,
		0, ERGO_LOCAL_EXPERTS, in_dim, out_dim);
}

static inline SparkStatus ErgoDenseFfn(ErgoState *s, const ErgoFrame *f, const ErgoLayer *L)
{
	const uint32_t rows = f->step->rows;
	const uint64_t count = (uint64_t)rows * ERGO_DENSE_ROWS;
	if ( CUDA_STAGE_BF16(f, L->ffn_up, s->normed, s->moe.inter, 0, rows, ERGO_HIDDEN, ERGO_DENSE_ROWS) != LM_LAUNCH_OK ||
			ErgoSkl2_ergo_relu2_bf16(
				LmVecBlocksC(count, ERGO_THREADS), 1u, 1u, 0u, 1u, f->stream, s->moe.inter, s->moe.inter, count) !=
				SPARK_GPU_SUCCESS ||
			CUDA_STAGE_BF16(f, L->ffn_down, s->moe.inter, s->partial, 0, rows, ERGO_DENSE_ROWS, ERGO_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageAllReduceSum(ErgoBaseC(s), f->stream, s->partial, rows);
}

static inline SparkStatus ErgoMoeRoute(ErgoState *s, const ErgoFrame *f, const ErgoLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes = rows * ERGO_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, ERGO_TOP_K, ERGO_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (ERGO_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (ERGO_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( CUDA_STAGE_BF16(f, L->router, s->normed, 0, m->router_f32, rows, ERGO_HIDDEN, ERGO_EXPERTS) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routes <= 32u )
	{
		if ( ErgoSkl2_mimo_sigmoid_route_small_e256_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, rows, ERGO_EXPERTS,
				s->expert_first, ERGO_LOCAL_EXPERTS, step->route_fault, m->route_expert, m->route_weight,
				m->route_global, m->group_row_offset, m->route_packed_row, m->route_source_token,
				tile_m, n_up, m->tile_prefix_up, n_down, m->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( ErgoSkl2_mimo_sigmoid_topk_local_e256_256(
			(rows + 7u) / 8u, 1u, 1u, 0u, 1u, f->stream, m->router_f32, L->router_bias, rows, ERGO_EXPERTS,
			s->expert_first, ERGO_LOCAL_EXPERTS, step->route_fault, m->route_expert, m->route_weight) !=
			SPARK_GPU_SUCCESS ||
			ErgoSkl2_mimo_route_build_packed_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->route_expert, routes, ERGO_TOP_K, ERGO_LOCAL_EXPERTS,
				m->group_row_offset, m->route_packed_row, m->route_source_token, m->route_global,
				tile_m, n_up, m->tile_prefix_up, n_down, m->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoMoeDispatch(ErgoState *s, const ErgoFrame *f, const ErgoLayer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes = rows * ERGO_TOP_K;
	const uint32_t exp_loc = (uint32_t)(((uint64_t)routes * ERGO_LOCAL_EXPERTS + ERGO_EXPERTS - 1u) / ERGO_EXPERTS);
	if ( !CudaStagePrefillUnified(step) &&
			(CudaStageExact(step) != 0u || rows <= 64u || exp_loc <= 4u * ERGO_LOCAL_EXPERTS) )
	{
		const uint32_t pblks = (step->multiprocessors != 0u ? step->multiprocessors : 48u) * 4u;
		if ( ErgoSkl2_ergo_moe_fast_up_relu2_128(
				pblks, 1u, 1u, 0u, 1u, f->stream, (const uint8_t *)L->moe_up.weight, (const uint8_t *)L->moe_up.scale,
				s->normed, s->moe.route_source_token, s->moe.group_row_offset, s->moe.expert_act, rows, ERGO_HIDDEN,
				ERGO_MOE_INTER, ERGO_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
				ErgoSkl2_mimo_moe_fast_w2_128(
					pblks, 1u, 1u, 0u, 1u, f->stream, (const uint8_t *)L->moe_down.weight,
					(const uint8_t *)L->moe_down.scale, s->moe.expert_act, s->moe.group_row_offset, s->moe.expert_out,
					ERGO_MOE_INTER, ERGO_HIDDEN, ERGO_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint32_t max_m = ((exp_loc + ERGO_LOCAL_EXPERTS - 1u) / ERGO_LOCAL_EXPERTS) > 40u ? 4u : 1u;
	if ( ErgoMxfp4Run(s, f, &L->moe_up, max_m, true) != SPARK_GPU_SUCCESS ||
			ErgoMxfp4Run(s, f, &L->moe_down, max_m, false) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoMoeFfn(ErgoState *s, const ErgoFrame *f, const ErgoLayer *L)
{
	const uint32_t rows = f->step->rows;
	const uint32_t routes = rows * ERGO_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	uint16_t *routed_p = s->moe_ar_buf;
	uint16_t *shared_p = s->moe_ar_buf + (uint64_t)rows * ERGO_HIDDEN;
	SparkStatus status = ErgoMoeRoute(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = ErgoMoeDispatch(s, f, L);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint64_t sh_count = (uint64_t)rows * ERGO_SHARED_ROWS;
	const bool fin_bad =
		ErgoSkl2_ergo_expert_rmsnorm_packed_256(
			routes, 1u, 1u, 0u, 1u, f->stream, m->expert_out, L->expert_output_norm, m->route_global,
			m->group_row_offset, ERGO_LOCAL_EXPERTS, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS ||
		ErgoSkl2_ergo_moe_weighted_finalize_256(
			LmVecBlocksC(ERGO_HIDDEN, ERGO_THREADS), rows, 1u, 0u, 1u, f->stream, m->expert_out,
			m->route_packed_row, m->route_expert, m->route_weight, routed_p, ERGO_TOP_K,
			ERGO_LOCAL_EXPERTS, ERGO_HIDDEN, ERGO_ROUTED_SCALE) != SPARK_GPU_SUCCESS;
	const bool sh_bad =
		CUDA_STAGE_BF16(f, L->shared_up, s->normed, m->shared_act, 0, rows, ERGO_HIDDEN, ERGO_SHARED_ROWS) !=
			LM_LAUNCH_OK ||
		ErgoSkl2_ergo_relu2_bf16(
			LmVecBlocksC(sh_count, ERGO_THREADS), 1u, 1u, 0u, 1u, f->stream, m->shared_act, m->shared_act,
			sh_count) != SPARK_GPU_SUCCESS ||
		CUDA_STAGE_BF16(f, L->shared_down, m->shared_act, shared_p, 0, rows, ERGO_SHARED_ROWS, ERGO_HIDDEN) !=
			LM_LAUNCH_OK;
	if ( fin_bad || sh_bad )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageAllReduceSum(ErgoBaseC(s), f->stream, s->moe_ar_buf, 2u * rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( ErgoSkl2_ergo_shared_norm_add_bf16(
			rows, 1u, 1u, 0u, 1u, f->stream, shared_p, L->shared_output_norm, routed_p, s->partial,
			rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	ErgoState *s = (ErgoState *)model;
	ErgoFrame *f = (ErgoFrame *)frame_void;
	SparkStatus st = CudaStageStepInit(ErgoBaseC(s), step, f, queue, 0u);
	if ( st == SPARK_STATUS_OK )
		st = CudaStageEnsureRope(s->rope_turns, s->rope_host, (uint32_t)sizeof(s->rope_host), &s->rope_uploaded, f->stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint64_t count = (uint64_t)step->rows * ERGO_HIDDEN;
	if ( ErgoSkl2_ergo_bf16_to_f32(
			(uint32_t)((((count + 3u) >> 2u) + 255u) / 256u), 1u, 1u, 0u, 1u, f->stream,
			step->hidden_bf16, s->residual_f32, count) != SPARK_GPU_SUCCESS ||
			ErgoSkl2_ergo_rmsnorm_f32_to_bf16(
				step->rows, 1u, 1u, 0u, 1u, f->stream, s->residual_f32, s->layers[0].input_norm,
				s->normed, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus ErgoTapOut(const ErgoState *s, const ErgoFrame *f, uint32_t index)
{
	if ( s->tap_slab == 0 || s->tap_output[index] < 0 )
		return SPARK_STATUS_OK;
	const SparkStageRunnerStep *step = f->step;
	uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[index] * ERGO_HIDDEN;
	if ( ErgoSkl2_ergo_f32_to_bf16_strided(
			((ERGO_HIDDEN >> 2u) + 255u) / 256u, step->rows, 1u, 0u, 1u, f->stream,
			s->residual_f32, dst, step->rows, ERGO_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	ErgoState *s = (ErgoState *)model;
	const ErgoFrame *f = (const ErgoFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	const ErgoLayer *L = &s->layers[index];
	(void)queue;
	if ( index >= ERGO_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = ErgoAttention(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(ErgoBaseC(s), f->stream, s->partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( ErgoSkl2_ergo_post_norm_res_gate_f32(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->partial, L->post_attn_norm, L->post_attn_res_scale,
			s->residual_f32, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS ||
			ErgoSkl2_ergo_rmsnorm_f32_to_bf16(
				step->rows, 1u, 1u, 0u, 1u, f->stream, s->residual_f32, L->ffn_norm, s->normed,
				step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = index == 0u ? ErgoDenseFfn(s, f, L) : ErgoMoeFfn(s, f, L);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( ErgoSkl2_ergo_post_norm_res_gate_f32(
			step->rows, 1u, 1u, 0u, 1u, f->stream, s->partial, L->post_ffn_norm, L->post_ffn_res_scale,
			s->residual_f32, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( ErgoTapOut(s, f, index) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( index + 1u < ERGO_LAYERS &&
			ErgoSkl2_ergo_rmsnorm_f32_to_bf16(
				step->rows, 1u, 1u, 0u, 1u, f->stream, s->residual_f32, s->layers[index + 1u].input_norm,
				s->normed, step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageLayerDone(ErgoBaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus ErgoStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	if ( status != SPARK_STATUS_OK )
		return status;
	ErgoState *s = (ErgoState *)model;
	const ErgoFrame *f = (const ErgoFrame *)frame_void;
	(void)queue;
	if ( ErgoSkl2_ergo_rmsnorm_f32_to_bf16(
			f->step->rows, 1u, 1u, 0u, 1u, f->stream, s->residual_f32, s->head_norm,
			f->step->hidden_bf16, f->step->rows, ERGO_HIDDEN, ERGO_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(ErgoStep, ErgoStepBegin, ErgoStepLayer, ErgoStepEnd, ErgoFrame, ERGO_LAYERS)

static inline SparkStatus ErgoKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	ErgoState *s = (ErgoState *)model;
	const uint32_t kv_elems = 2u * ERGO_KV_HEADS * ERGO_HEAD_DIM;
	return CudaStageKeepMoveTwoViewsC(
		ERGO_PAGE_SLOTS, ERGO_KV_SLOT_BYTES, s->sliding_views, ERGO_SLIDING_LAYERS, kv_elems,
		ERGO_KV_SLOT_BYTES, s->full_views, ERGO_FULL_LAYERS, kv_elems, ErgoBaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus ErgoTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	ErgoState *s = (ErgoState *)model;
	return CudaStageTapPlanApplyC(
		ERGO_TAG, "a layer output is its fp32 residual cast to bf16 after post_ffn_residual", plan,
		s->tap_output, ERGO_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t ErgoAccepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus ErgoConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	ErgoState *s = (ErgoState *)model;
	const bool bad_arg = s == 0 || cfg == 0 || cfg->tp_degree == 0u;
	if ( bad_arg || cfg->tp_rank >= cfg->tp_degree || (ERGO_VOCAB % cfg->tp_degree) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = cfg->tp_rank * ERGO_LOCAL_EXPERTS;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", ERGO_HIDDEN },
		{ "layers", ERGO_LAYERS }, { "full_layers", ERGO_FULL_LAYERS }, { "vocab_rows", ERGO_VOCAB / cfg->tp_degree },
		{ "dense_rows", ERGO_DENSE_ROWS }, { "shared_rows", ERGO_SHARED_ROWS }, { "sliding_window", ERGO_WINDOW },
		{ "experts", ERGO_EXPERTS }, { "local_experts", ERGO_LOCAL_EXPERTS }, { "expert_first", expected_first },
		{ "top_k", ERGO_TOP_K }, { "moe_intermediate", ERGO_MOE_INTER }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(ERGO_TAG, &s->pack.pack, checks);
	if ( status == SPARK_STATUS_OK )
		s->expert_first = expected_first;
	return status;
}

static inline SparkStatus ErgoShapeFn(void *model)
{
	ErgoState *s = (ErgoState *)model;
	const CudaStageState *st = ErgoBaseC(s);
	s->record_stride = CudaStageRecordStride(
		st->max_rows, LmGqaShardRecordFloats(ERGO_HEADS, ERGO_HEAD_DIM, st->tp_degree), ERGO_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t ErgoPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	ErgoState *s = (ErgoState *)model;
	const CudaStageState *st = ErgoBaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t b2 = sizeof(uint16_t);
	const uint64_t width = rows * ERGO_HIDDEN * b2;
	const uint64_t comm = (uint64_t)st->tp_degree * s->record_stride * sizeof(float);
	const CudaStageSlice attn[] = {
		{ (void **)&s->residual_f32, rows * ERGO_HIDDEN * sizeof(float) },
		{ (void **)&s->normed, width },
		{ (void **)&s->partial, width },
		{ (void **)&s->moe_ar_buf, 2u * width },
		{ (void **)&s->attn_local, rows * ERGO_QKV_LOCAL_ROWS * b2 },
		{ (void **)&s->attn_gathered, rows * ERGO_FUSED_QKV * b2 },
		{ (void **)&s->query, rows * ERGO_HEADS * ERGO_HEAD_DIM * b2 },
		{ (void **)&s->kv_cur, rows * 2u * ERGO_HEAD_DIM * b2 },
		{ (void **)&s->send, comm },
		{ (void **)&s->received, comm },
		{ (void **)&s->merged, rows * ERGO_RANK_WIDTH * b2 },
		{ (void **)&s->rope_turns, lane == 0u ? (uint64_t)ERGO_HEAD_DIM * sizeof(float) : 0u },
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = ERGO_HIDDEN, .dense_rows = ERGO_DENSE_ROWS, .shared_rows = ERGO_SHARED_ROWS,
		.experts = ERGO_EXPERTS, .local_experts = ERGO_LOCAL_EXPERTS, .top_k = ERGO_TOP_K,
		.moe_inter = ERGO_MOE_INTER,
		.flags = CUDA_MOE_DENSE_1X | CUDA_MOE_ROUTE_GLOBAL | CUDA_MOE_SHARED | CUDA_MOE_SHARED_1X
	};
	const uint64_t off = CUDA_STAGE_PLACE(attn, base_ptr);
	return CudaStagePlaceMoe(off, &s->moe, &moe, base_ptr);
}

static inline SparkStatus ErgoHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	ErgoState *s = (ErgoState *)model;
	geometry->tree_verify = 1u;
	geometry->head_prenormed = 1u;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		ERGO_TAG, &s->pack.pack, ErgoBaseC(s)->tp_degree, ERGO_VOCAB, ERGO_HIDDEN, geometry, false, true, true);
}

static inline SparkStatus ErgoGlobalTensors(void *model, CudaStageTensors *t)
{
	CudaStageTensorsAdd(
		t, "head_norm", "f32", (uint64_t)ERGO_HIDDEN * sizeof(float),
		(const void **)&((ErgoState *)model)->head_norm, 0u);
	return SPARK_STATUS_OK;
}

static inline void ErgoFfnTensors(ErgoLayer *L, uint32_t index, CudaStageTensors *t)
{
	const uint64_t H = ERGO_HIDDEN;
	const uint64_t hb = H * sizeof(float);
	const uint64_t b2 = sizeof(uint16_t);
	if ( index == 0u )
	{
		CudaStageTensorsAdd(
			t, "ffn_up", "bf16", (uint64_t)ERGO_DENSE_ROWS * H * b2, (const void **)&L->ffn_up, ERGO_DENSE_ROWS);
		CudaStageTensorsAdd(t, "ffn_down", "bf16", H * ERGO_DENSE_ROWS * b2, (const void **)&L->ffn_down, ERGO_HIDDEN);
		return;
	}
	const uint32_t c = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	const uint32_t le = ERGO_LOCAL_EXPERTS;
	CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)ERGO_EXPERTS * H * b2, (const void **)&L->router, ERGO_EXPERTS);
	CudaStageTensorsAdd(
		t, "router_bias", "f32", (uint64_t)ERGO_EXPERTS * sizeof(float), (const void **)&L->router_bias, ERGO_EXPERTS);
	CudaStageAddExp(t, "moe_up", &L->moe_up, (const uint32_t[5]){ c, le, ERGO_MOE_INTER, ERGO_HIDDEN, le });
	CudaStageAddExp(t, "moe_down", &L->moe_down, (const uint32_t[5]){ c, le, ERGO_HIDDEN, ERGO_MOE_INTER, le });
	CudaStageTensorsAdd(t, "expert_output_norm", "f32", (uint64_t)le * hb, (const void **)&L->expert_output_norm, le);
	CudaStageTensorsAdd(
		t, "shared_up", "bf16", (uint64_t)ERGO_SHARED_ROWS * H * b2, (const void **)&L->shared_up, ERGO_SHARED_ROWS);
	CudaStageTensorsAdd(t, "shared_down", "bf16", H * ERGO_SHARED_ROWS * b2, (const void **)&L->shared_down, ERGO_HIDDEN);
	CudaStageTensorsAdd(t, "shared_output_norm", "f32", hb, (const void **)&L->shared_output_norm, 0u);
}

static inline SparkStatus ErgoLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	ErgoState *s = (ErgoState *)model;
	ErgoLayer *L = &s->layers[index];
	const uint64_t H = ERGO_HIDDEN;
	const uint64_t hb = H * sizeof(float);
	const uint64_t b2 = sizeof(uint16_t);
	CudaStageTensorsAdd(t, "input_norm", "f32", hb, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_attn_norm", "f32", hb, (const void **)&L->post_attn_norm, 0u);
	CudaStageTensorsAdd(t, "post_attn_res_scale", "f32", hb, (const void **)&L->post_attn_res_scale, 0u);
	CudaStageTensorsAdd(t, "ffn_norm", "f32", hb, (const void **)&L->ffn_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_norm", "f32", hb, (const void **)&L->post_ffn_norm, 0u);
	CudaStageTensorsAdd(t, "post_ffn_res_scale", "f32", hb, (const void **)&L->post_ffn_res_scale, 0u);
	CudaStageTensorsAdd(t, "q_norm", "f32", (uint64_t)ERGO_HEAD_DIM * sizeof(float), (const void **)&L->q_norm, 0u);
	CudaStageTensorsAdd(t, "k_norm", "f32", (uint64_t)ERGO_HEAD_DIM * sizeof(float), (const void **)&L->k_norm, 0u);
	CudaStageTensorsAdd(
		t, "attn_qkv", "bf16", (uint64_t)ERGO_QKV_LOCAL_ROWS * H * b2, (const void **)&L->qkv, ERGO_QKV_LOCAL_ROWS);
	CudaStageTensorsAdd(t, "attn_out", "bf16", H * ERGO_RANK_WIDTH * b2, (const void **)&L->out, ERGO_HIDDEN);
	ErgoFfnTensors(L, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoArrange(void *model)
{
	ErgoState *s = (ErgoState *)model;
	uint32_t sliding = 0u;
	uint32_t full = 0u;
	for ( uint32_t i = 0u; i < ERGO_LAYERS; ++i )
	{
		s->layers[i].full = ErgoIsFull(i) ? 1u : 0u;
		s->layers[i].kv_index = s->layers[i].full != 0u ? full++ : sliding++;
		s->tap_output[i] = -1;
	}
	CudaStageBuildRopeTurns(s->rope_host, ERGO_HEAD_DIM, ERGO_ROPE_THETA);
	s->rope_uploaded = 0u;
	if ( full != ERGO_FULL_LAYERS || sliding != ERGO_SLIDING_LAYERS )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus ErgoUpload(void *model)
{
	ErgoState *s = (ErgoState *)model;
	if ( SparkGpuMemcpy(s->rope_turns, s->rope_host, sizeof(s->rope_host), SPARK_GPU_COPY_HOST_TO_DEVICE) !=
			SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->rope_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t ErgoReportFields(const void *model, CudaStageReportField *fields)
{
	const ErgoState *s = (const ErgoState *)model;
	const CudaStageReportField extra[2] = {
		{ "expert_first", s->expert_first }, { "record_stride", s->record_stride }
	};
	return CudaStageReportExtra(ErgoBaseC(s), fields, extra, 2u);
}

static inline void ErgoLaneSharedCopy(void *to_void, const void *from_void)
{
	ErgoState *to = (ErgoState *)to_void;
	const ErgoState *from = (const ErgoState *)from_void;
	to->rope_turns = from->rope_turns;
	to->rope_uploaded = from->rope_uploaded;
	memcpy(to->rope_host, from->rope_host, sizeof(to->rope_host));
	CUDA_STAGE_COPY_TAP(to, from);
}

static const CudaStageKvViewDesc kErgoKv[2] = {
	{ 0u, ERGO_SLIDING_LAYERS, 0u, ERGO_PAGE_SLOTS, ERGO_KV_PAGE_BYTES, ERGO_KV_SLOT_BYTES, 0u,
		offsetof(ErgoState, sliding_views), 0 },
	{ 1u, ERGO_FULL_LAYERS, 0u, ERGO_PAGE_SLOTS, ERGO_KV_PAGE_BYTES, ERGO_KV_SLOT_BYTES, 0u,
		offsetof(ErgoState, full_views), 0 }
};

static const SparkGpuStageSpec kErgoSpec = {
	ERGO_TAG, ERGO_REPORT_TAG, 0, ERGO_TP, ERGO_HIDDEN, ERGO_VOCAB, ERGO_LAYERS, ERGO_EPSILON,
	ERGO_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(ErgoState), SPARK_STATUS_UNSUPPORTED, kErgoKv, 2u,
	ErgoAccepts, 0, ErgoConfigCheck, ErgoShapeFn, ErgoPlan, ErgoHead, ErgoGlobalTensors, ErgoLayerTensors,
	0, CudaStageBindRefusal, ErgoArrange, ErgoUpload, 0, 0, ErgoReportFields, 0, 0, ErgoLaneSharedCopy, 0, 0
};

static inline SparkStatus ErgoOpen(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kErgoSpec, request, model, geometry);
}
