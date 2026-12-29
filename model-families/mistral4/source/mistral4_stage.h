#pragma once

#include "sparkpipe/spark_cuda_stage_common.h"
#include "sparkpipe/spark_mistral4_model.h"
#include "skl2_mistral4_embedded.h"

#define M4_TP MISTRAL4_1T_TP_DEGREE
#define M4_HIDDEN SPARK_MISTRAL4_MODEL_HIDDEN
#define M4_LAYERS SPARK_MISTRAL4_MODEL_LAYERS
#define M4_UNIQUE_KV SPARK_MISTRAL4_MODEL_UNIQUE_KV_LAYERS
#define M4_INDEX_LAYERS SPARK_MISTRAL4_MODEL_INDEX_LAYERS
#define M4_VOCAB SPARK_MISTRAL4_MODEL_VOCAB
#define M4_HEADS SPARK_MISTRAL4_MODEL_HEADS
#define M4_LOCAL_HEADS (M4_HEADS / M4_TP)
#define M4_HEAD_DIM SPARK_MISTRAL4_MODEL_HEAD_DIM
#define M4_LATENT SPARK_MISTRAL4_MODEL_LATENT
#define M4_QK_NOPE_ROPE SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE
#define M4_QK_NOPE_NOPE SPARK_MISTRAL4_MODEL_QK_NOPE_NOPE
#define M4_QK_ROPE SPARK_MISTRAL4_MODEL_QK_ROPE
#define M4_V_DIM SPARK_MISTRAL4_MODEL_V_HEAD_DIM
#define M4_SLOT SPARK_MISTRAL4_MODEL_SLOT
#define M4_DENSE_INTER SPARK_MISTRAL4_MODEL_DENSE_INTER
#define M4_MOE_INTER SPARK_MISTRAL4_MODEL_MOE_INTER
#define M4_SHARED_INTER SPARK_MISTRAL4_MODEL_SHARED_INTER
#define M4_EXPERTS SPARK_MISTRAL4_MODEL_EXPERTS
#define M4_LOCAL_EXPERTS (M4_EXPERTS / M4_TP)
#define M4_TOP_K SPARK_MISTRAL4_MODEL_TOP_K
#define M4_INDEX_HEADS SPARK_MISTRAL4_MODEL_INDEX_HEADS
#define M4_INDEX_DIM SPARK_MISTRAL4_MODEL_INDEX_DIM
#define M4_INDEX_WIDTH (M4_INDEX_HEADS * M4_INDEX_DIM)
#define M4_INDEX_TOPK SPARK_MISTRAL4_MODEL_INDEX_TOPK
#define M4_PAGE_SLOTS SPARK_MISTRAL4_MODEL_PAGE_SLOTS
#define M4_KV_SLOT_BYTES SPARK_MISTRAL4_MODEL_KV_SLOT_BYTES
#define M4_KV_PAGE_BYTES (M4_KV_SLOT_BYTES * M4_PAGE_SLOTS)
#define M4_INDEX_SLOT_BYTES SPARK_MISTRAL4_MODEL_INDEX_SLOT_BYTES
#define M4_INDEX_PAGE_BYTES (M4_INDEX_SLOT_BYTES * M4_PAGE_SLOTS)
#define M4_THREADS 256u
#define M4_EPS SPARK_MISTRAL4_MODEL_RMS_EPS
#define M4_INDEX_EPS SPARK_MISTRAL4_MODEL_INDEX_EPS
#define M4_QK_SCALE 0.08838834764831845f
#define M4_IDX_WSCALE 0.015625f
#define M4_TAG "sparkpipe_mistral4"
#define M4_REPORT_TAG "MISTRAL4-STATE"

typedef CudaStageFrame M4Frame;

typedef struct M4Layer
{
	const uint16_t *input_norm, *post_norm, *kv_a, *kv_norm, *uk, *uv;
	const uint16_t *idx_q_norm, *idx_q_bias, *idx_k, *idx_weights, *router;
	const float *ss_s, *ss_b, *idx_k_norm, *idx_k_bias, *idx_ss_s, *idx_ss_b;
	CudaStageWeight q, out, idx_q, ffn_gate_up, ffn_down, shared_gate_up, shared_down, moe_w1, moe_w3, moe_w2;
	uint32_t is_nope, kv_shared, kv_slot, has_idx, idx_slot;
} M4Layer;

typedef struct M4State
{
	CudaStagePackStateC pack;
	uint32_t expert_codec, dense_rows, shared_rows, expert_first;
	uint32_t context_capacity, local_capacity, bitmap_words, indexing_units_max, collective_capacity;
	uint64_t partial_stride, tap_stride;
	const float *inv_freq;
	M4Layer layers[M4_LAYERS];
	int16_t tap_output[M4_LAYERS];
	uint16_t *tap_slab;
	CudaStageMlaBuf mla;
	CudaStageMoeBuf moe;
	LmKvShardView kv_views[M4_UNIQUE_KV], idx_views[M4_INDEX_LAYERS];
} M4State;

static inline CudaStageState *M4Base(M4State *s)
{
	return &s->pack.base;
}

static inline const CudaStageState *M4BaseC(const M4State *s)
{
	return &s->pack.base;
}

static inline SparkStatus M4IdxQuery(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t exact = CudaStageExact(step);
	const bool prefill = CudaStagePrefillUnified(step);
	CudaStageMlaBuf *b = &s->mla;
	if ( Mistral4Skl2_m4_layernorm_bf16_256(
			rows, 1u, 1u, 0u, 1u, f->stream, b->normed, L->idx_q_norm, L->idx_q_bias,
			b->idx_q_in, rows, M4_HIDDEN, M4_INDEX_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !prefill && (rows <= 8u || exact != 0u) )
	{
		if ( Mistral4Skl2_glm52_index_q_exact_skip_fp8_128(
				(M4_INDEX_WIDTH + 7u) / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, f->stream, L->idx_q.weight,
				L->idx_q.scale, b->idx_q_in, b->idx_q, step->sequence_of_row, step->context_length,
				step->positions, rows, M4_HIDDEN, M4_INDEX_WIDTH, M4_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !prefill && exact == 0u && rows <= 64u )
	{
		if ( Mistral4Skl2_hy4_index_q_mma_skip_fp8_256(
				M4_INDEX_WIDTH / 64u, (rows + 15u) / 16u, 1u, 0u, 1u, f->stream, L->idx_q.weight,
				L->idx_q.scale, b->idx_q_in, b->idx_q, step->sequence_of_row, step->context_length,
				step->positions, rows, M4_HIDDEN, M4_INDEX_WIDTH, M4_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( CUDA_STAGE_LIN(f, &L->idx_q, b->idx_q_in, b->idx_q, rows, M4_HIDDEN, M4_INDEX_WIDTH) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4IdxProj(M4State *s, const M4Frame *f, const M4Layer *L, bool host_dense)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t exact = CudaStageExact(step);
	const bool prefill = CudaStagePrefillUnified(step);
	CudaStageMlaBuf *b = &s->mla;
	if ( CUDA_STAGE_BF16(f, L->idx_k, b->normed, b->idx_k, 0, rows, M4_HIDDEN, M4_INDEX_DIM) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( host_dense )
		return SPARK_STATUS_OK;
	const SparkStatus qst = M4IdxQuery(s, f, L);
	if ( qst != SPARK_STATUS_OK )
		return qst;
	if ( !prefill && (rows <= 64u || exact != 0u) )
	{
		if ( Mistral4Skl2_glm52_index_head_skip_256(
				M4_INDEX_HEADS, (rows + 7u) / 8u, 1u, 0u, 1u, f->stream, L->idx_weights, b->normed,
				b->idx_weights, step->sequence_of_row, step->context_length, step->positions,
				rows, M4_HIDDEN, M4_INDEX_HEADS, M4_INDEX_TOPK) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( CUDA_STAGE_BF16(f, L->idx_weights, b->normed, 0, b->idx_weights, rows, M4_HIDDEN, M4_INDEX_HEADS) !=
			LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#include "mistral4_stage_attn_helpers.h"

static inline SparkStatus M4Attention(M4State *s, const M4Frame *f, const M4Layer *L)
{
	M4AttnCtx c;
	MaInitCtx(&c, s, f, L);
	if ( c.base->kv_attached == 0u || c.partial_stride > s->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = MaPrepQkv(&c);
	if ( status == SPARK_STATUS_OK )
		status = MaPrepIdx(&c);
	if ( status == SPARK_STATUS_OK )
		status = MaPrepQuery(&c);
	if ( status == SPARK_STATUS_OK )
		status = c.use_gather ? MaGatherAttend(&c) : MaShardAttend(&c);
	return status == SPARK_STATUS_OK ? MaRunValue(&c) : status;
}

static inline SparkStatus M4DenseFfn(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const uint32_t rows = f->step->rows;
	if ( CUDA_STAGE_LIN(f, &L->ffn_gate_up, s->mla.normed, s->moe.gate_up, rows, M4_HIDDEN, 2u * s->dense_rows) !=
			LM_LAUNCH_OK ||
			Mistral4Skl2_ling_silu_mul_limit_256(
				rows, 1u, 1u, 0u, 1u, f->stream, s->moe.gate_up, s->moe.inter, s->dense_rows, 0u, INFINITY) !=
				SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->ffn_down, s->moe.inter, s->mla.partial, rows, s->dense_rows, M4_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4NvfpWide(M4State *s, const M4Frame *f, const M4Layer *L, uint32_t rows)
{
	static const uint32_t kU[3] = {
		MISTRAL4SKL2_moe_nvfp4_w1w3_m16, MISTRAL4SKL2_moe_nvfp4_w1w3_m32, MISTRAL4SKL2_moe_nvfp4_w1w3_m48
	};
	static const uint32_t kD[3] = {
		MISTRAL4SKL2_moe_nvfp4_w2_m16, MISTRAL4SKL2_moe_nvfp4_w2_m32, MISTRAL4SKL2_moe_nvfp4_w2_m48
	};
	uint32_t mi = 2u;
	if ( rows <= 128u )
		mi = 0u;
	else if ( rows < 512u )
		mi = 1u;
	CudaStageMoeBuf *m = &s->moe;
	const SparkGpuArg ua[12] = {
		SparkGpuArgP(L->moe_w1.weight), SparkGpuArgP(L->moe_w1.scale), SparkGpuArgP(L->moe_w3.weight),
		SparkGpuArgP(L->moe_w3.scale), SparkGpuArgP(s->mla.normed), SparkGpuArgP(m->packed_weight),
		SparkGpuArgP(m->expert_act), SparkGpuArgP(m->group_row_offset), SparkGpuArgP(m->route_source_token),
		SparkGpuArgU32(M4_LOCAL_EXPERTS), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_MOE_INTER)
	};
	const SparkGpuArg da[12] = {
		SparkGpuArgP(L->moe_w2.weight), SparkGpuArgP(L->moe_w2.scale), SparkGpuArgP(0), SparkGpuArgP(0),
		SparkGpuArgP(m->expert_act), SparkGpuArgP(0), SparkGpuArgP(m->expert_out),
		SparkGpuArgP(m->group_row_offset), SparkGpuArgP(0),
		SparkGpuArgU32(M4_LOCAL_EXPERTS), SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_HIDDEN)
	};
	if ( Mistral4Skl2LaunchArgs(kU[mi], M4_LOCAL_EXPERTS * (M4_MOE_INTER / 64u), 1u, 1u, 256u, 1u, 0u,
			f->stream, ua, 12u) != SPARK_GPU_SUCCESS ||
			Mistral4Skl2LaunchArgs(kD[mi], M4_LOCAL_EXPERTS * (M4_HIDDEN / 128u), 1u, 1u, 256u, 1u, 0u,
				f->stream, da, 12u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4NvfpMoe(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const uint32_t rows = f->step->rows;
	const uint32_t routes = rows * M4_TOP_K;
	if ( rows > LM_SKINNY_ROWS_WIDE || (routes + M4_EXPERTS - 1u) / M4_EXPERTS > 2u )
		return M4NvfpWide(s, f, L, rows);
	CudaStageMoeBuf *m = &s->moe;
	const bool sg = rows == 1u;
	const uint32_t gy = sg ? routes : M4_LOCAL_EXPERTS;
	const uint32_t kU = sg
		? (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w1w3_single_l32
		: (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w1w3_batched_l32;
	const uint32_t kD = sg
		? (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w2_single_l32
		: (uint32_t)MISTRAL4SKL2_moe_nvfp4_skinny_w2_batched_l32;
	const SparkGpuArg ua[12] = {
		SparkGpuArgP(L->moe_w1.weight), SparkGpuArgP(L->moe_w1.scale), SparkGpuArgP(L->moe_w3.weight),
		SparkGpuArgP(L->moe_w3.scale), SparkGpuArgP(s->mla.normed), SparkGpuArgP(m->packed_weight),
		SparkGpuArgP(m->group_row_offset), SparkGpuArgP(sg ? m->packed_expert : m->route_source_token),
		SparkGpuArgP(m->expert_act), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_MOE_INTER),
		SparkGpuArgU32(M4_LOCAL_EXPERTS)
	};
	const SparkGpuArg ds[9] = {
		SparkGpuArgP(L->moe_w2.weight), SparkGpuArgP(L->moe_w2.scale), SparkGpuArgP(m->expert_act),
		SparkGpuArgP(m->group_row_offset), SparkGpuArgP(m->packed_expert), SparkGpuArgP(m->expert_out),
		SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_LOCAL_EXPERTS)
	};
	const SparkGpuArg db[8] = {
		SparkGpuArgP(L->moe_w2.weight), SparkGpuArgP(L->moe_w2.scale), SparkGpuArgP(m->expert_act),
		SparkGpuArgP(m->group_row_offset), SparkGpuArgP(m->expert_out),
		SparkGpuArgU32(M4_MOE_INTER), SparkGpuArgU32(M4_HIDDEN), SparkGpuArgU32(M4_LOCAL_EXPERTS)
	};
	if ( Mistral4Skl2LaunchArgs(kU, M4_MOE_INTER / 8u, gy, 1u, 256u, 1u, 0u, f->stream, ua, 12u) != SPARK_GPU_SUCCESS ||
			Mistral4Skl2LaunchArgs(
				kD, M4_HIDDEN / 32u, gy, 1u, 256u, 1u, 0u, f->stream, sg ? ds : db, sg ? 9u : 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4MxfpFast(M4State *s, const M4Frame *f, const M4Layer *L, uint32_t sms)
{
	CudaStageMoeBuf *m = &s->moe;
	if ( Mistral4Skl2_mimo_moe_fast_w1w3_silu_128(
			sms * 4u, 1u, 1u, 0u, 1u, f->stream, (const uint8_t *)L->moe_w1.weight,
			(const uint8_t *)L->moe_w1.scale, (const uint8_t *)L->moe_w3.weight,
			(const uint8_t *)L->moe_w3.scale, s->mla.normed, m->route_source_token,
			m->group_row_offset, m->expert_act, f->step->rows, M4_HIDDEN, M4_MOE_INTER,
			M4_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS ||
			Mistral4Skl2_mimo_moe_fast_w2_128(
				sms * 4u, 1u, 1u, 0u, 1u, f->stream, (const uint8_t *)L->moe_w2.weight,
				(const uint8_t *)L->moe_w2.scale, m->expert_act, m->group_row_offset,
				m->expert_out, M4_MOE_INTER, M4_HIDDEN, M4_LOCAL_EXPERTS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError M4MxfpRun(
	const M4State *s, const M4Frame *f, const M4Layer *L, uint32_t max_m, bool is_up)
{
	const uint32_t sms = f->step->multiprocessors != 0u ? f->step->multiprocessors : 48u;
	const uint32_t routes = f->step->rows * M4_TOP_K;
	const uint32_t in_d = is_up ? M4_HIDDEN : M4_MOE_INTER;
	const uint32_t out_d = is_up ? M4_MOE_INTER : M4_HIDDEN;
	uint32_t sh = 0u;
	const CudaStageMxfp4Grid g = { sms, 2u, max_m, M4_LOCAL_EXPERTS, routes, out_d, is_up ? 64u : 128u };
	const uint32_t blks = CudaStageMxfp4Blocks(&g, &sh);
	const CudaStageWeight *w = is_up ? &L->moe_w1 : &L->moe_w2;
	const uint8_t *w3 = is_up ? (const uint8_t *)L->moe_w3.weight : 0;
	const uint8_t *s3 = is_up ? (const uint8_t *)L->moe_w3.scale : 0;
	const uint16_t *act = is_up ? s->mla.normed : s->moe.expert_act;
	uint16_t *out = is_up ? s->moe.expert_act : s->moe.expert_out;
	const uint32_t *rst = is_up ? s->moe.route_source_token : 0;
	if ( is_up )
		return (max_m == 1u ? Mistral4Skl2_mimo_mxfp4_experts_m1_w13_256 : Mistral4Skl2_mimo_mxfp4_experts_m4_w13_256)(
			blks, 1u, 1u, sh, 1u, f->stream, (const uint8_t *)w->weight, (const uint8_t *)w->scale,
			w3, s3, act, out, s->moe.group_row_offset, rst, M4_LOCAL_EXPERTS, in_d, out_d);
	return (max_m == 1u ? Mistral4Skl2_mimo_mxfp4_experts_m1_w2_256 : Mistral4Skl2_mimo_mxfp4_experts_m4_w2_256)(
		blks, 1u, 1u, sh, 1u, f->stream, (const uint8_t *)w->weight, (const uint8_t *)w->scale,
		0, 0, act, out, s->moe.group_row_offset, 0, M4_LOCAL_EXPERTS, in_d, out_d);
}

static inline SparkStatus M4MxfpMoe(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes = rows * M4_TOP_K;
	const uint32_t sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
	const uint32_t exp_loc = (uint32_t)(((uint64_t)routes * M4_LOCAL_EXPERTS + M4_EXPERTS - 1u) / M4_EXPERTS);
	if ( !CudaStagePrefillUnified(step) &&
			(CudaStageExact(step) != 0u || rows <= 64u || exp_loc <= 4u * M4_LOCAL_EXPERTS) )
		return M4MxfpFast(s, f, L, sms);
	const uint32_t max_m = ((exp_loc + M4_LOCAL_EXPERTS - 1u) / M4_LOCAL_EXPERTS) > 40u ? 4u : 1u;
	if ( M4MxfpRun(s, f, L, max_m, true) != SPARK_GPU_SUCCESS ||
			M4MxfpRun(s, f, L, max_m, false) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4MoeRoute(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows;
	const uint32_t routes = rows * M4_TOP_K;
	CudaStageMoeBuf *m = &s->moe;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, M4_TOP_K, M4_LOCAL_EXPERTS + 1u);
	const uint32_t n_up = (M4_MOE_INTER + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (M4_HIDDEN + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( CUDA_STAGE_BF16(f, L->router, s->mla.normed, m->router_bf16, 0, rows, M4_HIDDEN, M4_EXPERTS) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routes <= 32u )
	{
		if ( Mistral4Skl2_moe_route_small_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->router_bf16, rows, M4_EXPERTS, M4_TOP_K,
				s->expert_first, M4_LOCAL_EXPERTS, step->route_fault, m->route_expert, m->route_weight,
				m->route_global, m->group_row_offset, m->route_packed_row, m->route_source_token,
				m->packed_expert, m->packed_weight, tile_m, n_up, m->tile_prefix_up, n_down,
				m->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( Mistral4Skl2_moe_softmax_topk_local_256(
				rows, 1u, 1u, 0u, 1u, f->stream, m->router_bf16, M4_EXPERTS, M4_TOP_K, s->expert_first,
				M4_LOCAL_EXPERTS, step->route_fault, m->route_expert, m->route_weight, m->route_global) !=
				SPARK_GPU_SUCCESS ||
			Mistral4Skl2_moe_route_build_packed_256(
				1u, 1u, 1u, 0u, 1u, f->stream, m->route_expert, m->route_weight, routes, M4_TOP_K,
				M4_LOCAL_EXPERTS + 1u, m->group_row_offset, m->route_packed_row, m->route_source_token,
				m->packed_expert, m->packed_weight, tile_m, n_up, m->tile_prefix_up, n_down,
				m->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4MoeFfn(M4State *s, const M4Frame *f, const M4Layer *L)
{
	const SparkStatus rst = M4MoeRoute(s, f, L);
	if ( rst != SPARK_STATUS_OK )
		return rst;
	const uint32_t rows = f->step->rows;
	CudaStageMoeBuf *m = &s->moe;
	if ( CUDA_STAGE_LIN(f, &L->shared_gate_up, s->mla.normed, m->shared_gu, rows, M4_HIDDEN, 2u * s->shared_rows) !=
			LM_LAUNCH_OK ||
			Mistral4Skl2_ling_silu_mul_limit_256(
				rows, 1u, 1u, 0u, 1u, f->stream, m->shared_gu, m->shared_act, s->shared_rows, 0u, INFINITY) !=
				SPARK_GPU_SUCCESS ||
			CUDA_STAGE_LIN(f, &L->shared_down, m->shared_act, m->shared_out, rows, s->shared_rows, M4_HIDDEN) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const bool nv = s->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	const SparkStatus st = nv ? M4NvfpMoe(s, f, L) : M4MxfpMoe(s, f, L);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Mistral4Skl2_ling_moe_local_finalize_256(
			LmVecBlocksC(M4_HIDDEN, M4_THREADS), rows, 1u, 0u, 1u, f->stream, m->expert_out,
			m->route_packed_row, m->route_expert, nv ? 0 : m->route_weight, m->shared_out,
			s->mla.partial, M4_TOP_K, M4_LOCAL_EXPERTS, M4_HIDDEN, nv ? 0u : 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4StepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	M4State *s = (M4State *)model;
	const CudaStageStepNorm n = {
		Mistral4Skl2_bf16_rmsnorm_pdl_bf16x8, s->layers[0].input_norm, s->mla.normed, M4_HIDDEN, M4_EPS, 1u
	};
	return CudaStageStepBeginNorm(M4BaseC(s), step, (CudaStageFrame *)frame_void, queue, &n);
}

static inline SparkStatus M4StepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	M4State *s = (M4State *)model;
	const M4Frame *f = (const M4Frame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	const M4Layer *L = &s->layers[index];
	(void)queue;
	if ( index >= M4_LAYERS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = M4Attention(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(M4BaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( Mistral4Skl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, s->mla.partial, L->post_norm,
			step->hidden_bf16, s->mla.normed, M4_HIDDEN, M4_HIDDEN, M4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = index == 0u ? M4DenseFfn(s, f, L) : M4MoeFfn(s, f, L);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(M4BaseC(s), f->stream, s->mla.partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint16_t *next_w = (index + 1u < M4_LAYERS) ? s->layers[index + 1u].input_norm : s->layers[0].input_norm;
	if ( Mistral4Skl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, s->mla.partial, next_w,
			step->hidden_bf16, s->mla.normed, M4_HIDDEN, M4_HIDDEN, M4_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)step->dispatch_row_offset * s->tap_stride +
			(uint64_t)s->tap_output[index] * M4_HIDDEN;
		if ( Mistral4Skl2_m4_tap_copy_bf16_256(
				((M4_HIDDEN >> 3u) + M4_THREADS - 1u) / M4_THREADS, step->rows, 1u, 0u, 1u, f->stream,
				step->hidden_bf16, dst, step->rows, M4_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageLayerDone(M4BaseC(s), index);
	return CudaStageLaunched();
}

static inline SparkStatus M4StepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	(void)model;
	(void)frame_void;
	(void)queue;
	return status;
}

CUDA_STAGE_DEFINE_STEP(M4Step, M4StepBegin, M4StepLayer, M4StepEnd, M4Frame, M4_LAYERS)

static inline SparkStatus M4KeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	M4State *s = (M4State *)model;
	return CudaStageKeepMoveTwoViewsC(
		M4_PAGE_SLOTS, M4_KV_SLOT_BYTES, s->kv_views, M4_UNIQUE_KV, M4_SLOT,
		M4_INDEX_SLOT_BYTES, s->idx_views, M4_INDEX_LAYERS, M4_INDEX_DIM, M4BaseC(s), step, kept, stream_void, true);
}

static inline SparkStatus M4TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	M4State *s = (M4State *)model;
	return CudaStageTapPlanApplyC(
		M4_TAG, "a layer output is its bf16 residual after the ffn residual add", plan,
		s->tap_output, M4_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t M4Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus M4ConfigCheck(void *model, const SparkStageRunnerConfiguration *cfg)
{
	M4State *s = (M4State *)model;
	const bool bad_p = s == 0 || cfg == 0 || cfg->tp_degree == 0u || cfg->tp_rank >= cfg->tp_degree;
	if ( bad_p || (M4_VOCAB % cfg->tp_degree) != 0u || (M4_DENSE_INTER % cfg->tp_degree) != 0u ||
			(M4_SHARED_INTER % cfg->tp_degree) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t ef = cfg->tp_rank * M4_LOCAL_EXPERTS;
	SparkNamedPackEntry entry;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", M4_HIDDEN }, { "layers", M4_LAYERS },
		{ "unique_kv_layers", M4_UNIQUE_KV }, { "index_layers", M4_INDEX_LAYERS },
		{ "vocab_rows", M4_VOCAB / cfg->tp_degree }, { "dense_rows", M4_DENSE_INTER / cfg->tp_degree },
		{ "shared_rows", M4_SHARED_INTER / cfg->tp_degree }, { "experts", M4_EXPERTS },
		{ "local_experts", M4_LOCAL_EXPERTS }, { "expert_first", ef }, { "top_k", M4_TOP_K },
		{ "moe_intermediate", M4_MOE_INTER }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(M4_TAG, &s->pack.pack, checks);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkNamedPackEntryLoad(&s->pack.pack, "layers.1.moe_w1", &entry) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( strcmp(entry.kind, "nvfp4_e2m1") == 0 )
		s->expert_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	else if ( strcmp(entry.kind, "mxfp4_e2m1") == 0 )
		s->expert_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	else
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	s->dense_rows = M4_DENSE_INTER / cfg->tp_degree;
	s->shared_rows = M4_SHARED_INTER / cfg->tp_degree;
	s->expert_first = ef;
	s->context_capacity = cfg->kv_pages_per_sequence * M4_PAGE_SLOTS;
	s->collective_capacity = cfg->device_collective != 0 ? cfg->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4ShapeFn(void *model)
{
	M4State *s = (M4State *)model;
	s->collective_capacity = s->pack.base.max_rows * s->pack.base.tp_degree;
	CudaStageIdxCap(&s->context_capacity, &s->local_capacity, &s->bitmap_words, s->pack.base.tp_degree, M4_INDEX_TOPK);
	s->indexing_units_max = CudaStageIdxUnits(
		s->pack.base.max_rows, M4_HIDDEN, M4_LOCAL_HEADS * M4_SLOT, M4_INDEX_TOPK);
	s->partial_stride = CudaStageLatentStride(s->pack.base.max_rows, M4_LOCAL_HEADS, M4_LATENT, M4_HIDDEN);
	return SPARK_STATUS_OK;
}

static inline uint64_t M4Plan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	M4State *s = (M4State *)model;
	const CudaStageState *st = M4BaseC(s);
	const uint64_t rows = st->max_rows;
	const uint64_t deg = st->tp_degree;
	const uint64_t qb = rows * (M4_LOCAL_HEADS * M4_SLOT * 2u + M4_INDEX_TOPK * LM_INDEX_SHARD_CANDIDATE_BYTES);
	const uint32_t sel_e = (uint32_t)(((rows + deg - 1u) / deg) * deg * M4_INDEX_TOPK);
	(void)lane;
	const CudaStageMlaSpec mla = {
		.rows = rows, .q_bytes = qb,
		.gathered_bytes = CudaStageMaxU64(deg * qb, (uint64_t)s->indexing_units_max * M4_HIDDEN * 2u),
		.comm_bytes = CudaStageIdxCommBytes(rows, deg, s->partial_stride, M4_INDEX_TOPK),
		.slots = st->slots, .degree = st->tp_degree, .hidden = M4_HIDDEN, .q_dim = M4_HEAD_DIM,
		.kv_slot = M4_SLOT, .latent_dim = M4_LATENT, .val_dim = M4_V_DIM, .local_heads = M4_LOCAL_HEADS,
		.idx_width = M4_INDEX_WIDTH, .idx_dim = M4_INDEX_DIM, .idx_heads = M4_INDEX_HEADS,
		.local_cap = s->local_capacity, .bitmap_words = s->bitmap_words, .sel_elems = sel_e, .split_elems = sel_e,
		.flags = CUDA_MLA_IDX | CUDA_MLA_IDX_QIN
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = M4_HIDDEN, .dense_rows = s->dense_rows, .shared_rows = s->shared_rows,
		.experts = M4_EXPERTS, .local_experts = M4_LOCAL_EXPERTS, .top_k = M4_TOP_K, .moe_inter = M4_MOE_INTER,
		.flags = CUDA_MOE_ROUTER_BF16 | CUDA_MOE_ROUTE_GLOBAL | CUDA_MOE_PACKED | CUDA_MOE_SHARED
	};
	return CudaStagePlaceMoe(CudaStagePlaceMla(0u, &s->mla, &mla, base_ptr), &s->moe, &moe, base_ptr);
}

static inline SparkStatus M4Head(void *model, SparkStageRunnerModelGeometry *geometry)
{
	M4State *s = (M4State *)model;
	geometry->tree_verify = 1u;
	geometry->logit_softcap = SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP;
	geometry->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		M4_TAG, &s->pack.pack, M4BaseC(s)->tp_degree, M4_VOCAB, M4_HIDDEN, geometry, false, false, true);
}

static inline SparkStatus M4GlobalTensors(void *model, CudaStageTensors *t)
{
	M4State *s = (M4State *)model;
	CudaStageTensorsAdd(t, "lerope_inv_freq", "f32", (uint64_t)(M4_QK_ROPE / 2u) * 4u, (const void **)&s->inv_freq, 0u);
	return SPARK_STATUS_OK;
}

static inline void M4IdxTensors(M4Layer *L, CudaStageTensors *t)
{
	const uint64_t H = M4_HIDDEN;
	CudaStageTensorsAdd(t, "index_q_in_norm", "bf16", H * 2u, (const void **)&L->idx_q_norm, 0u);
	CudaStageTensorsAdd(t, "index_q_in_bias", "bf16", H * 2u, (const void **)&L->idx_q_bias, 0u);
	CudaStageAddLin(t, "index_q", &L->idx_q, (const uint32_t[4]){ M4_INDEX_WIDTH, M4_HIDDEN, 1u, 0u });
	CudaStageTensorsAdd(t, "index_k", "bf16", (uint64_t)M4_INDEX_DIM * H * 2u, (const void **)&L->idx_k, 0u);
	CudaStageTensorsAdd(t, "index_k_norm", "f32", (uint64_t)M4_INDEX_DIM * 4u, (const void **)&L->idx_k_norm, 0u);
	CudaStageTensorsAdd(t, "index_k_bias", "f32", (uint64_t)M4_INDEX_DIM * 4u, (const void **)&L->idx_k_bias, 0u);
	CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)M4_INDEX_HEADS * H * 2u, (const void **)&L->idx_weights, 0u);
	CudaStageTensorsAdd(t, "index_ssmax_s", "f32", (uint64_t)M4_INDEX_HEADS * 4u, (const void **)&L->idx_ss_s, 0u);
	CudaStageTensorsAdd(t, "index_ssmax_b", "f32", (uint64_t)M4_INDEX_HEADS * 4u, (const void **)&L->idx_ss_b, 0u);
}

static inline void M4FfnTensors(const M4State *s, M4Layer *L, uint32_t index, CudaStageTensors *t)
{
	if ( index == 0u )
	{
		CudaStageAddLin(t, "ffn_gate_up", &L->ffn_gate_up, (const uint32_t[4]){ 2u * s->dense_rows, M4_HIDDEN, 1u, 0u });
		CudaStageAddLin(t, "ffn_down", &L->ffn_down, (const uint32_t[4]){ M4_HIDDEN, s->dense_rows, 1u, 0u });
		return;
	}
	const uint32_t le = M4_LOCAL_EXPERTS;
	CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)M4_EXPERTS * M4_HIDDEN * 2u, (const void **)&L->router, 0u);
	CudaStageAddLin(
		t, "shared_gate_up", &L->shared_gate_up, (const uint32_t[4]){ 2u * s->shared_rows, M4_HIDDEN, 1u, 0u });
	CudaStageAddLin(t, "shared_down", &L->shared_down, (const uint32_t[4]){ M4_HIDDEN, s->shared_rows, 1u, 0u });
	CudaStageAddMoeTriplet(
		t, &L->moe_w1, &L->moe_w3, &L->moe_w2, (const uint32_t[5]){ s->expert_codec, le, M4_MOE_INTER, M4_HIDDEN, le });
}

static inline SparkStatus M4LayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	M4State *s = (M4State *)model;
	M4Layer *L = &s->layers[index];
	const uint32_t is_nope = SparkMistral4IsNope(index);
	const uint32_t qk_nope = is_nope != 0u ? M4_QK_NOPE_NOPE : M4_QK_NOPE_ROPE;
	const uint64_t H = M4_HIDDEN;
	CudaStageTensorsAdd(t, "input_norm", "bf16", H * 2u, (const void **)&L->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", H * 2u, (const void **)&L->post_norm, 0u);
	CudaStageAddLin(t, "attn_q", &L->q, (const uint32_t[4]){ M4_LOCAL_HEADS * M4_HEAD_DIM, M4_HIDDEN, 1u, 0u });
	CudaStageTensorsAdd(t, "attn_ssmax_s", "f32", (uint64_t)M4_LOCAL_HEADS * 4u, (const void **)&L->ss_s, 0u);
	CudaStageTensorsAdd(t, "attn_ssmax_b", "f32", (uint64_t)M4_LOCAL_HEADS * 4u, (const void **)&L->ss_b, 0u);
	if ( SparkMistral4IsKvShared(index) == 0u )
	{
		CudaStageTensorsAdd(
			t, "attn_kv_a", "bf16", (uint64_t)(is_nope != 0u ? M4_LATENT : M4_SLOT) * H * 2u, (const void **)&L->kv_a, 0u);
		CudaStageTensorsAdd(t, "attn_kv_norm", "bf16", (uint64_t)M4_LATENT * 2u, (const void **)&L->kv_norm, 0u);
	}
	CudaStageTensorsAdd(
		t, "attn_uk", "bf16", (uint64_t)M4_LOCAL_HEADS * M4_LATENT * qk_nope * 2u, (const void **)&L->uk, 0u);
	CudaStageTensorsAdd(
		t, "attn_uv", "bf16", (uint64_t)M4_LOCAL_HEADS * M4_V_DIM * M4_LATENT * 2u, (const void **)&L->uv, 0u);
	CudaStageAddLin(t, "attn_out", &L->out, (const uint32_t[4]){ M4_HIDDEN, M4_LOCAL_HEADS * M4_V_DIM, 1u, 0u });
	if ( SparkMistral4HasFullIndexer(index) != 0u )
		M4IdxTensors(L, t);
	M4FfnTensors(s, L, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus M4Arrange(void *model)
{
	M4State *s = (M4State *)model;
	uint32_t kv_n = 0u;
	uint32_t idx_n = 0u;
	uint32_t share_slot = 0u;
	for ( uint32_t i = 0u; i < M4_LAYERS; ++i )
	{
		M4Layer *L = &s->layers[i];
		L->is_nope = SparkMistral4IsNope(i);
		L->kv_shared = SparkMistral4IsKvShared(i);
		L->has_idx = SparkMistral4HasFullIndexer(i);
		if ( L->kv_shared == 0u )
		{
			L->kv_slot = kv_n++;
			if ( i == SPARK_MISTRAL4_MODEL_KV_SHARE_SRC )
				share_slot = L->kv_slot;
		}
		else
			L->kv_slot = share_slot;
		if ( L->has_idx != 0u )
			L->idx_slot = idx_n++;
		else
			L->idx_slot = idx_n > 0u ? idx_n - 1u : 0u;
		s->tap_output[i] = -1;
	}
	if ( kv_n != M4_UNIQUE_KV || idx_n != M4_INDEX_LAYERS )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t M4ReportFields(const void *model, CudaStageReportField *fields)
{
	const M4State *s = (const M4State *)model;
	const CudaStageReportField extra[3] = {
		{ "expert_codec", s->expert_codec }, { "expert_first", s->expert_first }, { "partial_stride", s->partial_stride }
	};
	return CudaStageReportExtra(M4BaseC(s), fields, extra, 3u);
}

static inline void M4LaneSharedCopy(void *to_void, const void *from_void)
{
	M4State *to = (M4State *)to_void;
	const M4State *from = (const M4State *)from_void;
	CUDA_STAGE_COPY_TAP(to, from);
}

static const CudaStageKvViewDesc kM4Kv[2] = {
	{ 0u, M4_UNIQUE_KV, 0u, M4_PAGE_SLOTS, M4_KV_PAGE_BYTES, M4_KV_SLOT_BYTES, 0u, offsetof(M4State, kv_views), 0 },
	{ 1u, M4_INDEX_LAYERS, 0u, M4_PAGE_SLOTS, M4_INDEX_PAGE_BYTES, M4_INDEX_SLOT_BYTES, 0u,
		offsetof(M4State, idx_views), 0 }
};

static const SparkGpuStageSpec kM4Spec = {
	M4_TAG, M4_REPORT_TAG, 0, M4_TP, M4_HIDDEN, M4_VOCAB, M4_LAYERS, M4_EPS,
	SPARK_NAMED_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(M4State), SPARK_STATUS_UNSUPPORTED, kM4Kv, 2u,
	M4Accepts, 0, M4ConfigCheck, M4ShapeFn, M4Plan, M4Head, M4GlobalTensors, M4LayerTensors,
	0, CudaStageBindRefusal, M4Arrange, 0, 0, 0, M4ReportFields, 0, 0, M4LaneSharedCopy, 0, 0
};

static inline SparkStatus M4Open(
	const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	return SparkGpuStageOpen(&kM4Spec, request, model, geometry);
}
