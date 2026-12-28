#pragma once

#include "inference/kernels/project.h"
#include "inference/kernels/topk_group.h"
#include "sparkpipe/spark_cuda_stage_common.h"
#include "sparkpipe/spark_mimo26_family.h"
#include "skl2_mimo26_embedded.h"

#define MM_THREADS 256u
#define MM_FP8_GROUP 128u
#define MM_MAX_LAYERS 72u
#define MM_MAX_ROPE_HALF 64u

typedef CudaStageFrame MimoFrame;

typedef struct MimoConfig
{
	const char *tag, *name, *report_tag, *full_pattern;
	uint32_t tp_degree, hidden, layers, full_layers, vocab, heads, sliding_kv_heads, full_kv_heads;
	uint32_t head_dim, value_dim, rope_dim, window;
	float sliding_theta, full_theta, value_scale, attention_scale, epsilon;
	uint32_t dense_layers, dense_inter, experts, local_experts, top_k, moe_inter, page_slots;
} MimoConfig;

static inline bool MimoFullLayer(const MimoConfig *g, uint32_t layer)
{
	return layer < g->layers && g->full_pattern[layer] == '0';
}

static inline uint32_t MimoRankHeads(const MimoConfig *g) { return g->heads / g->tp_degree; }
static inline uint32_t MimoQuery(const MimoConfig *g) { return g->heads * g->head_dim; }
static inline uint32_t MimoKvElems(const MimoConfig *g, uint32_t kvh)
{
	return kvh * (g->head_dim + g->value_dim);
}
static inline uint32_t MimoSlidingFused(const MimoConfig *g)
{
	return MimoQuery(g) + MimoKvElems(g, g->sliding_kv_heads);
}
static inline uint32_t MimoFullFused(const MimoConfig *g)
{
	return MimoQuery(g) + MimoKvElems(g, g->full_kv_heads);
}
static inline uint32_t MimoRankWidth(const MimoConfig *g) { return MimoRankHeads(g) * g->value_dim; }
static inline uint32_t MimoSlidingLayers(const MimoConfig *g) { return g->layers - g->full_layers; }
static inline uint32_t MimoDenseRows(const MimoConfig *g) { return g->dense_inter / g->tp_degree; }
static inline uint32_t MimoSlidingSlotBytes(const MimoConfig *g)
{
	return MimoKvElems(g, g->sliding_kv_heads) * (uint32_t)sizeof(uint16_t);
}
static inline uint32_t MimoFullSlotBytes(const MimoConfig *g)
{
	return MimoKvElems(g, g->full_kv_heads) * (uint32_t)sizeof(uint16_t);
}

static inline uint32_t MimoMaxFused(const MimoConfig *g)
{
	const uint32_t sf = MimoSlidingFused(g);
	const uint32_t ff = MimoFullFused(g);
	return sf > ff ? sf : ff;
}

typedef struct MimoLayer
{
	const uint16_t *input_norm, *post_attn_norm, *out, *router;
	const float *sinks, *router_bias;
	CudaStageWeight qkv, ffn_gate_up, ffn_down, moe_w1, moe_w3, moe_w2;
	uint32_t full, kv_index;
} MimoLayer;

typedef struct MimoState
{
	CudaStagePackStateC pack;
	uint32_t expert_first;
	uint64_t record_stride;
	MimoLayer layers[MM_MAX_LAYERS];
	uint16_t *normed, *partial, *attn_local, *attn_gathered, *query, *merged;
	float *send, *received, *sliding_inv_freq, *full_inv_freq;
	CudaStageMoeBuf moe;
	LmKvShardView sliding_views[MM_MAX_LAYERS], full_views[MM_MAX_LAYERS];
} MimoState;

#define MimoBase(s) (&(s)->pack.base)
#define MimoBaseC(s) (&(s)->pack.base)
#define MimoCfg(s) ((const MimoConfig *)(s)->pack.base.spec->cfg)

typedef struct MimoAttnCtx
{
	MimoState *s;
	const MimoFrame *f;
	const MimoLayer *L;
	const MimoConfig *g;
	const CudaStageState *base;
	const SparkStageRunnerStep *step;
	const LmKvShardView *view;
	bool full;
	uint32_t rows, deg, kvh, fused, local_v, slot_b, q_v, k_v, rh, group, q_first, kv_first, local_kvh;
	uint32_t window, old_ctx, win_b, pkeys, units, a2a_u;
	uint64_t unit_b, stride;
} MimoAttnCtx;

static inline void MimoInitPrefill(MimoAttnCtx *c)
{
	const MimoConfig *g = c->g;
	const uint32_t grain = c->view->shard.grain;
	c->q_first = c->base->tp_rank * c->rh;
	c->kv_first = c->q_first / c->group;
	c->local_kvh = (c->q_first + c->rh - 1u) / c->group - c->kv_first + 1u;
	c->old_ctx = c->step->gather_context > c->rows ? c->step->gather_context - c->rows : 0u;
	c->win_b = ((c->window != 0u && c->old_ctx + 1u > c->window) ? (c->old_ctx + 1u - c->window) : 0u) & ~63u;
	c->pkeys = c->old_ctx > c->win_b ? c->old_ctx - c->win_b : 0u;
	if ( c->deg > 1u && c->pkeys != 0u )
	{
		const uint32_t b_span = (c->old_ctx + grain - 1u) / grain - c->win_b / grain;
		const uint32_t peerk = ((b_span + c->deg - 1u) / c->deg) * grain;
		const uint64_t bytes = (uint64_t)peerk * c->local_kvh * (g->head_dim + g->value_dim) * sizeof(uint16_t);
		c->a2a_u = (uint32_t)((bytes + c->unit_b - 1u) / c->unit_b);
	}
}

static inline void MimoInitAttn(MimoAttnCtx *c, MimoState *s, const MimoFrame *f, const MimoLayer *L)
{
	const MimoConfig *g = MimoCfg(s);
	const CudaStageState *base = MimoBaseC(s);
	const bool full = L->full != 0u;
	const uint32_t deg = base->tp_degree;
	const uint32_t kvh = full ? g->full_kv_heads : g->sliding_kv_heads;
	const uint64_t unit_b = (uint64_t)g->hidden * sizeof(uint16_t);
	const uint64_t rec_b = (uint64_t)f->step->rows * LmGqaShardRecordFloats(g->heads, g->value_dim, deg) * sizeof(float);
	const uint32_t units = (uint32_t)((rec_b + unit_b - 1u) / unit_b);
	*c = (MimoAttnCtx){
		.s = s, .f = f, .L = L, .g = g, .base = base, .step = f->step,
		.view = full ? &s->full_views[L->kv_index] : &s->sliding_views[L->kv_index],
		.full = full, .rows = f->step->rows, .deg = deg, .kvh = kvh,
		.fused = full ? MimoFullFused(g) : MimoSlidingFused(g),
		.local_v = (full ? MimoFullFused(g) : MimoSlidingFused(g)) / (g->tp_degree * 8u),
		.slot_b = full ? MimoFullSlotBytes(g) : MimoSlidingSlotBytes(g),
		.q_v = MimoQuery(g) >> 3u, .k_v = (kvh * g->head_dim) >> 3u,
		.rh = g->heads / deg, .group = g->heads / kvh, .window = full ? 0u : g->window,
		.units = units, .unit_b = unit_b, .stride = (uint64_t)units * unit_b / sizeof(float)
	};
	MimoInitPrefill(c);
}

static inline SparkStatus MimoPriorKv(const MimoAttnCtx *c, uint16_t *kv_prior)
{
	const uint32_t warps = MM_THREADS / LM_WARP_LANES;
	if ( c->pkeys == 0u )
		return SPARK_STATUS_OK;
	if ( c->deg > 1u )
	{
		const uint32_t grain = c->view->shard.grain;
		const uint32_t b0 = c->win_b / grain;
		const uint32_t b1 = (c->old_ctx + grain - 1u) / grain;
		const uint32_t peerk = ((b1 - b0 + c->deg - 1u) / c->deg) * grain;
		const uint32_t pblks = (peerk + warps - 1u) / warps;
		const uint64_t a2a_stride = (uint64_t)c->a2a_u * c->unit_b;
		if ( Mimo26Skl2_mimo_prior_kv_pack_256(
				pblks, c->deg, 1u, 0u, 1u, c->f->stream, c->view, c->step->sequence_of_row, c->win_b,
				c->old_ctx, b0, peerk, c->k_v, c->slot_b, c->rh, c->group, c->local_kvh,
				a2a_stride, (uint8_t *)c->s->send) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const SparkStatus st = CudaStageRound(
			c->base, c->f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
			c->a2a_u, 0u, c->s->send, c->s->received);
		if ( st != SPARK_STATUS_OK )
			return st;
		if ( Mimo26Skl2_mimo_prior_kv_unpack_256(
				pblks, c->deg, 1u, 0u, 1u, c->f->stream, c->view->shard.degree, grain,
				(const uint8_t *)c->s->received, a2a_stride, c->win_b, c->old_ctx, b0, peerk,
				c->pkeys, c->local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( Mimo26Skl2_mimo_prior_kv_direct_256(
			(c->pkeys + warps - 1u) / warps, c->local_kvh, 1u, 0u, 1u, c->f->stream, c->view,
			c->step->sequence_of_row, c->win_b, c->pkeys, c->k_v, c->slot_b, c->kv_first,
			c->local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoAttnPrefill(const MimoAttnCtx *c)
{
	MimoState *s = c->s;
	const MimoConfig *g = c->g;
	const uint32_t warps = MM_THREADS / LM_WARP_LANES;
	const uint32_t prep_blks = c->rows >= 128u ? 2u : (c->rh + 2u * c->kvh + warps - 1u) / warps;
	uint16_t *kv_cur = s->query + (uint64_t)c->rows * c->rh * g->head_dim;
	uint16_t *kv_prior = (uint16_t *)s->send;
	CudaStageRowState(c->base, c->L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Mimo26Skl2_mimo_attn_prep_store_local_256(
			prep_blks, c->rows, 1u, 0u, 1u, c->f->stream, s->attn_gathered, c->step->positions,
			c->step->positions, c->step->sequence_of_row, c->full ? s->full_inv_freq : s->sliding_inv_freq,
			c->view, s->query, kv_cur, c->rows, c->rh, c->kvh, c->local_v,
			c->q_v, c->k_v, c->slot_b, g->value_scale, c->q_first, c->kv_first, c->local_kvh) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(c->base, c->L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	const SparkStatus st = MimoPriorKv(c, kv_prior);
	if ( st != SPARK_STATUS_OK )
		return st;
	const SparkGpuError err = (c->full
		? Mimo26Skl2_mimo_local_prefill_attn_128
		: Mimo26Skl2_mimo_local_prefill_attn_sinks_128)(
			c->rh, (c->rows + 63u) / 64u, 1u, 0u, 1u, c->f->stream, s->query, kv_prior, kv_cur,
			c->step->positions, c->full ? 0 : c->L->sinks, c->rows, c->rh, c->q_first, c->group,
			c->kv_first, c->win_b, c->pkeys, c->window, g->attention_scale, s->merged);
	if ( err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoFastGqa(const MimoAttnCtx *c)
{
	const MimoConfig *g = c->g;
	const SparkStageRunnerStep *step = c->step;
	const bool g8 = c->group == 8u;
	SparkGpuError err;
	if ( step->tree != 0u )
		err = (g8 ? Mimo26Skl2_mimo_gqa_decode_g8_tree_256 : Mimo26Skl2_mimo_gqa_decode_g16_tree_512)(
			c->rows, c->kvh, 1u, 0u, 1u, c->f->stream, c->view, c->s->query, step->sequence_of_row,
			step->context_length, step->positions, g->attention_scale, c->s->send, c->stride, c->rows,
			c->window, c->kvh, g->heads, c->rh, c->slot_b, step->fork_positions, step->slot_offsets);
	else
		err = (g8 ? Mimo26Skl2_mimo_gqa_decode_g8_256 : Mimo26Skl2_mimo_gqa_decode_g16_512)(
			c->rows, c->kvh, 1u, 0u, 1u, c->f->stream, c->view, c->s->query, step->sequence_of_row,
			step->context_length, step->positions, g->attention_scale, c->s->send, c->stride, c->rows,
			c->window, c->kvh, g->heads, c->rh, c->slot_b);
	if ( err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageRound(
		c->base, c->f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		c->units, 0u, c->s->send, c->s->received);
}

static inline SparkStatus MimoMergeGqa(const MimoAttnCtx *c)
{
	const MimoConfig *g = c->g;
	const uint32_t rh = MimoRankHeads(g);
	const float *sinks = c->full ? 0 : c->L->sinks;
	const bool fast_m = g->tp_degree > 1u && (g->heads % g->tp_degree) == 0u && g->value_dim == 128u;
	SparkGpuError me;
	if ( fast_m && rh == 4u )
		me = Mimo26Skl2_mimo_gqa_shard_merge_h4_128(
			c->rows, 1u, 1u, 0u, 1u, c->f->stream, c->s->received, c->stride, c->deg,
			c->base->tp_rank, c->s->merged, sinks);
	else if ( fast_m && rh == 8u )
		me = Mimo26Skl2_mimo_gqa_shard_merge_h8_256(
			c->rows, 1u, 1u, 0u, 1u, c->f->stream, c->s->received, c->stride, c->deg,
			c->base->tp_rank, c->s->merged, sinks);
	else
		me = LmGqaShardMergeLaunchC(
			g->value_dim, c->s->received, c->stride, c->deg, g->heads, c->base->tp_rank,
			c->s->merged, c->rows, c->f->stream, sinks);
	if ( me != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoAttnSharded(const MimoAttnCtx *c)
{
	MimoState *s = c->s;
	const MimoConfig *g = c->g;
	uint32_t pblks = (g->heads + 2u * c->kvh + 7u) / 8u;
	if ( c->rows >= 8u )
		pblks = c->rows >= 32u ? 2u : 4u;
	const uint32_t *spos = c->step->tree != 0u ? c->step->slots : c->step->positions;
	const float *freq = c->full ? s->full_inv_freq : s->sliding_inv_freq;
	CudaStageRowState(c->base, c->L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Mimo26Skl2_mimo_attn_prep_store_256(
			pblks, c->rows, 1u, 0u, 1u, c->f->stream, s->attn_gathered, c->step->positions,
			spos, c->step->sequence_of_row, freq, c->view, s->query, c->rows, g->heads,
			c->kvh, c->local_v, c->q_v, c->k_v, c->slot_b, g->value_scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(c->base, c->L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	const bool fast_s = g->head_dim == 192u && g->value_dim == 128u && (g->heads % c->kvh) == 0u;
	const bool fast_g = (g->heads % g->tp_degree) == 0u && (c->group == 8u || c->group == 16u) && c->deg == g->tp_degree;
	SparkStatus st;
	if ( (!c->full || c->rows >= 16u) && fast_s && fast_g )
		st = MimoFastGqa(c);
	else
	{
		const CudaStageGqaSpec gqa = {
			g->page_slots, c->slot_b * g->page_slots, c->slot_b, c->kvh, g->head_dim, g->value_dim,
			g->heads, c->window, c->units, g->attention_scale, c->stride, s->query, s->send, s->received
		};
		st = CudaStageGqaShardAttend(c->base, c->f, c->view, &gqa);
	}
	return st == SPARK_STATUS_OK ? MimoMergeGqa(c) : st;
}

static inline SparkStatus MimoAttention(MimoState *state, const MimoFrame *frame, const MimoLayer *layer)
{
	MimoAttnCtx c;
	MimoInitAttn(&c, state, frame, layer);
	const MimoConfig *g = c.g;
	const uint32_t local_rows = c.fused / c.deg;
	if ( c.base->kv_attached == 0u || c.stride > state->record_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CUDA_STAGE_FP8_R8(frame, &layer->qkv, state->normed, state->attn_local, c.rows, g->hidden, local_rows) !=
			LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = CudaStageAllGather(
		c.base, frame->stream, c.rows, local_rows, g->hidden, state->attn_local, state->attn_gathered);
	if ( st != SPARK_STATUS_OK )
		return st;
	const bool u_kvh = c.deg == 1u || ((g->heads % c.deg) == 0u && ((c.group % c.rh) == 0u || (c.rh % c.group) == 0u));
	const uint64_t slot_e = (uint64_t)(g->head_dim + g->value_dim);
	const uint64_t buf_cap = (uint64_t)c.deg * state->record_stride * sizeof(float);
	const bool fit_q = (uint64_t)c.rows * c.rh * g->head_dim + (uint64_t)c.local_kvh * c.rows * slot_e <=
		(uint64_t)c.base->max_rows * MimoQuery(g);
	const bool fit_kv = (uint64_t)c.deg * c.a2a_u * c.unit_b <= buf_cap &&
		(uint64_t)c.local_kvh * c.pkeys * slot_e * sizeof(uint16_t) <= buf_cap;
	const bool pf_ok = CudaStagePrefillUnified(c.step) && u_kvh && c.step->gather_context >= c.rows;
	const bool dim_ok = (g->head_dim % 64u) == 0u && g->value_dim == 128u;
	st = (pf_ok && dim_ok && fit_q && fit_kv) ? MimoAttnPrefill(&c) : MimoAttnSharded(&c);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( CUDA_STAGE_BF16(frame, layer->out, state->merged, state->partial, 0, c.rows, MimoRankWidth(g), g->hidden) !=
			LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError MimoMxfp4Run(
	const MimoState *state, const MimoFrame *frame, const MimoLayer *layer, uint32_t max_m, bool fused_gu)
{
	const MimoConfig *g = MimoCfg(state);
	const uint32_t routes = frame->step->rows * g->top_k;
	const uint32_t in_dim = fused_gu ? g->hidden : g->moe_inter;
	const uint32_t out_dim = fused_gu ? g->moe_inter : g->hidden;
	uint32_t sh = 0u;
	const CudaStageMxfp4Grid grid = {
		frame->step->multiprocessors, 2u, max_m, g->local_experts, routes, out_dim, fused_gu ? 64u : 128u
	};
	const uint32_t blks = CudaStageMxfp4Blocks(&grid, &sh);
	const uint8_t *w1 = (const uint8_t *)(fused_gu ? layer->moe_w1.weight : layer->moe_w2.weight);
	const uint8_t *s1 = (const uint8_t *)(fused_gu ? layer->moe_w1.scale : layer->moe_w2.scale);
	const uint8_t *w3 = fused_gu ? (const uint8_t *)layer->moe_w3.weight : 0;
	const uint8_t *s3 = fused_gu ? (const uint8_t *)layer->moe_w3.scale : 0;
	const uint16_t *act = fused_gu ? state->normed : state->moe.expert_act;
	uint16_t *out = fused_gu ? state->moe.expert_act : state->moe.expert_out;
	const uint32_t *rst = fused_gu ? state->moe.route_source_token : 0;
	if ( fused_gu )
		return (max_m == 1u ? Mimo26Skl2_mimo_mxfp4_experts_m1_w13_256 : Mimo26Skl2_mimo_mxfp4_experts_m4_w13_256)(
			blks, 1u, 1u, sh, 1u, frame->stream, w1, s1, w3, s3, act, out,
			state->moe.group_row_offset, rst, g->local_experts, in_dim, out_dim);
	return (max_m == 1u ? Mimo26Skl2_mimo_mxfp4_experts_m1_w2_256 : Mimo26Skl2_mimo_mxfp4_experts_m4_w2_256)(
		blks, 1u, 1u, sh, 1u, frame->stream, w1, s1, w3, s3, act, out,
		state->moe.group_row_offset, rst, g->local_experts, in_dim, out_dim);
}

static inline SparkStatus MimoDense(MimoState *state, const MimoFrame *frame, const MimoLayer *layer)
{
	const MimoConfig *g = MimoCfg(state);
	const uint32_t rows = frame->step->rows;
	const uint32_t dense_rows = MimoDenseRows(g);
	const uint32_t gu_rows = 2u * dense_rows;
	if ( CUDA_STAGE_FP8_R8(frame, &layer->ffn_gate_up, state->normed, state->moe.gate_up, rows, g->hidden, gu_rows) !=
			LM_LAUNCH_OK ||
			Mimo26Skl2_mimo_dense_silu_mul_256(
				LmVecBlocksC(dense_rows, MM_THREADS), rows, 1u, 0u, 1u, frame->stream,
				state->moe.gate_up, state->moe.inter, dense_rows) != SPARK_GPU_SUCCESS ||
			CUDA_STAGE_FP8_R8(frame, &layer->ffn_down, state->moe.inter, state->partial, rows, dense_rows, g->hidden) !=
				LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoRouteSmall(
	MimoState *state, const MimoFrame *frame, const MimoLayer *layer, const uint32_t td[3])
{
	const MimoConfig *g = MimoCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	CudaStageMoeBuf *m = &state->moe;
	const SparkGpuError err = (g->experts <= 256u
		? Mimo26Skl2_mimo_sigmoid_route_small_e256_256
		: Mimo26Skl2_mimo_sigmoid_route_small_e384_256)(
			1u, 1u, 1u, 0u, 1u, frame->stream, m->router_f32, layer->router_bias, step->rows, g->experts,
			state->expert_first, g->local_experts, step->route_fault, m->route_expert, m->route_weight,
			m->route_global, m->group_row_offset, m->route_packed_row, m->route_source_token,
			td[0], td[1], m->tile_prefix_up, td[2], m->tile_prefix_down);
	if ( err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoMoeRoute(MimoState *state, const MimoFrame *frame, const MimoLayer *layer)
{
	const MimoConfig *g = MimoCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	const uint32_t rows = step->rows;
	const uint32_t routes = rows * g->top_k;
	CudaStageMoeBuf *m = &state->moe;
	if ( CUDA_STAGE_BF16(frame, layer->router, state->normed, 0, m->router_f32, rows, g->hidden, g->experts) !=
			LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, g->top_k, g->local_experts + 1u);
	const uint32_t n_up = (g->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (g->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( routes <= 32u )
		return MimoRouteSmall(state, frame, layer, (const uint32_t[3]){ tile_m, n_up, n_down });
	const uint32_t warps = MM_THREADS / LM_WARP_LANES;
	const uint32_t gx = (rows + warps - 1u) / warps;
	const SparkGpuError terr = g->experts <= 256u
		? Mimo26Skl2_mimo_sigmoid_topk_local_e256_256(
			gx, 1u, 1u, 0u, 1u, frame->stream, m->router_f32, layer->router_bias, rows, g->experts,
			state->expert_first, g->local_experts, step->route_fault, m->route_expert, m->route_weight)
		: Mimo26Skl2_mimo_sigmoid_topk_local_e384_256(
			gx, 1u, 1u, 0u, 1u, frame->stream, m->router_f32, layer->router_bias, rows, g->experts,
			state->expert_first, g->local_experts, step->route_fault, m->route_expert, m->route_weight);
	if ( terr != SPARK_GPU_SUCCESS ||
			Mimo26Skl2_mimo_route_build_packed_256(
				1u, 1u, 1u, 0u, 1u, frame->stream, m->route_expert, routes, g->top_k, g->local_experts,
				m->group_row_offset, m->route_packed_row, m->route_source_token, m->route_global,
				tile_m, n_up, m->tile_prefix_up, n_down, m->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoMoeFast(
	MimoState *state, const MimoFrame *frame, const MimoLayer *layer, bool *done_out)
{
	const MimoConfig *g = MimoCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	const uint32_t rows = step->rows;
	CudaStageMoeBuf *m = &state->moe;
	const uint32_t pblks = (step->multiprocessors != 0u ? step->multiprocessors : 48u) * 4u;
	if ( Mimo26Skl2_mimo_moe_fast_w1w3_silu_128(
			pblks, 1u, 1u, 0u, 1u, frame->stream, (const uint8_t *)layer->moe_w1.weight,
			(const uint8_t *)layer->moe_w1.scale, (const uint8_t *)layer->moe_w3.weight,
			(const uint8_t *)layer->moe_w3.scale, state->normed, m->route_source_token,
			m->group_row_offset, m->expert_act, rows, g->hidden, g->moe_inter,
			g->local_experts) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( rows == 1u )
	{
		if ( Mimo26Skl2_mimo_moe_small_w2_finalize_128(
				(g->hidden + 15u) / 16u, 1u, 1u, 0u, 1u, frame->stream, (const uint8_t *)layer->moe_w2.weight,
				(const uint8_t *)layer->moe_w2.scale, m->expert_act, m->route_packed_row, m->route_expert,
				m->route_weight, state->partial, g->moe_inter, g->hidden, g->local_experts,
				g->top_k) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		*done_out = true;
		return CudaStageLaunched();
	}
	if ( Mimo26Skl2_mimo_moe_fast_w2_128(
			pblks, 1u, 1u, 0u, 1u, frame->stream, (const uint8_t *)layer->moe_w2.weight,
			(const uint8_t *)layer->moe_w2.scale, m->expert_act, m->group_row_offset, m->expert_out,
			g->moe_inter, g->hidden, g->local_experts) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoMoeFallback(
	MimoState *state, const MimoFrame *frame, const MimoLayer *layer, uint32_t rex)
{
	const MimoConfig *g = MimoCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	CudaStageMoeBuf *m = &state->moe;
	const LmLocalExpertRoutes er = {
		m->group_row_offset, m->route_source_token, m->tile_prefix_up, m->tile_prefix_down,
		step->rows, step->rows * g->top_k, g->top_k, g->local_experts, step->multiprocessors
	};
	const CudaStageExpPairSpec pair = {
		&layer->moe_w1, &layer->moe_w3, &layer->moe_w2, state->normed,
		SPARK_WEIGHT_CODEC_MXFP4_E2M1, 0u, g->hidden, g->moe_inter, rex, false
	};
	if ( !CudaStageMoeUpPair(&er, m, &pair, frame->stream) ||
			Mimo26Skl2_mimo_moe_silu_packed_256(
				LmVecBlocksC(g->moe_inter, MM_THREADS), er.routes, 1u, 0u, 1u, frame->stream,
				m->expert_gate, m->expert_up, m->group_row_offset, g->local_experts,
				m->expert_act, g->moe_inter) != SPARK_GPU_SUCCESS ||
			!CudaStageMoeDown(&er, m, &pair, frame->stream) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoMoeMma(
	const MimoState *state, const MimoFrame *frame, const MimoLayer *layer, uint32_t exp_loc)
{
	const uint32_t le = MimoCfg(state)->local_experts;
	const uint32_t max_m = ((exp_loc + le - 1u) / le) > 40u ? 4u : 1u;
	if ( MimoMxfp4Run(state, frame, layer, max_m, true) != SPARK_GPU_SUCCESS ||
			MimoMxfp4Run(state, frame, layer, max_m, false) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoMoeFfn(MimoState *state, const MimoFrame *frame, const MimoLayer *layer)
{
	const MimoConfig *g = MimoCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	const uint32_t rows = step->rows;
	const uint32_t routes = rows * g->top_k;
	const uint32_t exact = CudaStageExact(step);
	const bool pf = CudaStagePrefillUnified(step);
	CudaStageMoeBuf *m = &state->moe;
	SparkStatus st = MimoMoeRoute(state, frame, layer);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint32_t exp_loc = (uint32_t)(((uint64_t)routes * g->local_experts + g->experts - 1u) / g->experts);
	const bool mma_ok = (g->hidden % 512u) == 0u && (g->moe_inter % 512u) == 0u && exact == 0u;
	bool done = false;
	if ( mma_ok && (pf || rows >= 16u) )
		st = MimoMoeMma(state, frame, layer, exp_loc);
	else if ( !pf && (exact != 0u || rows <= 64u || exp_loc <= 4u * g->local_experts) )
		st = MimoMoeFast(state, frame, layer, &done);
	else
		st = MimoMoeFallback(state, frame, layer, (exact != 0u || pf) ? 1u : 0u);
	if ( st != SPARK_STATUS_OK || done )
		return st;
	if ( Mimo26Skl2_mimo_moe_weighted_finalize_256(
			LmVecBlocksC(g->hidden, MM_THREADS), rows, 1u, 0u, 1u, frame->stream, m->expert_out,
			m->route_packed_row, m->route_expert, m->route_weight, state->partial,
			g->top_k, g->local_experts, g->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoAddRmsNorm(MimoState *state, const MimoFrame *frame, const uint16_t *weight)
{
	const MimoConfig *g = MimoCfg(state);
	if ( Mimo26Skl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(
			frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, frame->step->hidden_bf16, state->partial,
			weight, frame->step->hidden_bf16, state->normed, g->hidden, g->hidden, g->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	MimoState *state = (MimoState *)model;
	MimoFrame *frame = (MimoFrame *)frame_void;
	const MimoConfig *g = MimoCfg(state);
	const SparkStatus st = CudaStageStepInit(MimoBaseC(state), step, frame, queue, CUDA_STEP_ALLOW_ZERO_SEQ);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( Mimo26Skl2_bf16_rmsnorm_pdl_bf16x8(
			step->rows, 1u, 1u, 0u, 1u, frame->stream, step->hidden_bf16, state->layers[0].input_norm,
			state->normed, g->hidden, g->hidden, g->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus MimoStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	MimoState *state = (MimoState *)model;
	const MimoFrame *frame = (const MimoFrame *)frame_void;
	const MimoConfig *g = MimoCfg(state);
	const MimoLayer *layer = &state->layers[index];
	(void)queue;
	SparkStatus status = MimoAttention(state, frame, layer);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(MimoBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
		status = MimoAddRmsNorm(state, frame, layer->post_attn_norm);
	if ( status == SPARK_STATUS_OK )
		status = index < g->dense_layers ? MimoDense(state, frame, layer) : MimoMoeFfn(state, frame, layer);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(MimoBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK )
	{
		const uint64_t total = (uint64_t)frame->step->rows * g->hidden;
		if ( index + 1u < g->layers )
			status = MimoAddRmsNorm(state, frame, state->layers[index + 1u].input_norm);
		else if ( Mimo26Skl2_add_elements_pdl_exact_bf16x8(
				LmVecBlocksC(total, MM_THREADS), 1u, 1u, 0u, 1u, frame->stream,
				frame->step->hidden_bf16, state->partial, total) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		else
			status = CudaStageLaunched();
	}
	if ( status == SPARK_STATUS_OK )
		CudaStageLayerDone(MimoBaseC(state), index);
	return status;
}

static inline SparkStatus MimoStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	(void)model;
	(void)frame_void;
	(void)queue;
	return status;
}

CUDA_STAGE_DEFINE_STEP(
	MimoStep, MimoStepBegin, MimoStepLayer, MimoStepEnd, MimoFrame, MimoCfg((const MimoState *)model)->layers)

static inline SparkStatus MimoKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	return CudaStageKeepMoveTwoViewsC(
		g->page_slots, MimoSlidingSlotBytes(g), state->sliding_views, MimoSlidingLayers(g),
		MimoKvElems(g, g->sliding_kv_heads), MimoFullSlotBytes(g), state->full_views,
		g->full_layers, MimoKvElems(g, g->full_kv_heads), MimoBaseC(state), step, kept, stream_void, true);
}

static inline uint64_t MimoPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	MimoState *state = (MimoState *)model;
	const CudaStageState *st = MimoBaseC(state);
	const MimoConfig *g = MimoCfg(state);
	const uint64_t rows = st->max_rows;
	const uint64_t b2 = sizeof(uint16_t);
	const uint64_t comm = (uint64_t)st->tp_degree * state->record_stride * sizeof(float);
	const uint64_t freq_b = lane == 0u ? (uint64_t)(g->rope_dim / 2u) * sizeof(float) : 0u;
	const CudaStageSlice attn[] = {
		{ (void **)&state->normed, rows * g->hidden * b2 },
		{ (void **)&state->partial, rows * g->hidden * b2 },
		{ (void **)&state->attn_local, rows * (MimoMaxFused(g) / st->tp_degree) * b2 },
		{ (void **)&state->attn_gathered, rows * MimoMaxFused(g) * b2 },
		{ (void **)&state->query, rows * MimoQuery(g) * b2 },
		{ (void **)&state->send, comm },
		{ (void **)&state->received, comm },
		{ (void **)&state->merged, rows * MimoRankWidth(g) * b2 },
		{ (void **)&state->sliding_inv_freq, freq_b },
		{ (void **)&state->full_inv_freq, freq_b },
	};
	const CudaStageMoeSpec moe = {
		.rows = rows, .hidden = g->hidden, .dense_rows = MimoDenseRows(g), .experts = g->experts,
		.local_experts = g->local_experts, .top_k = g->top_k, .moe_inter = g->moe_inter,
		.flags = CUDA_MOE_ROUTE_GLOBAL | CUDA_MOE_GATE_UP
	};
	const uint64_t off = CUDA_STAGE_PLACE(attn, base_ptr);
	return CudaStagePlaceMoe(off, &state->moe, &moe, base_ptr);
}

static inline SparkStatus MimoShapeFn(void *model)
{
	MimoState *state = (MimoState *)model;
	const CudaStageState *st = MimoBaseC(state);
	const MimoConfig *g = MimoCfg(state);
	state->record_stride = CudaStageRecordStride(
		st->max_rows, LmGqaShardRecordFloats(g->heads, g->value_dim, st->tp_degree), g->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t MimoAccepts(const SparkStageRunnerConfiguration *conf)
{
	return conf->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus MimoPrepare(void *model, const SparkStageRunnerConfiguration *conf)
{
	const MimoConfig *g = MimoCfg((const MimoState *)model);
	uint32_t pattern_full = 0u;
	(void)conf;
	for ( uint32_t i = 0u; i < g->layers; ++i )
		pattern_full += MimoFullLayer(g, i) ? 1u : 0u;
	if ( pattern_full != g->full_layers || !MimoFullLayer(g, 0u) )
	{
		fprintf(stderr, "%s: the layer pattern has %u full layers, the geometry declares %u\n",
			g->tag, pattern_full, g->full_layers);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoConfigCheck(void *model, const SparkStageRunnerConfiguration *conf)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	const bool bad_arg = state == 0 || conf == 0 || conf->tp_degree == 0u;
	if ( bad_arg || conf->tp_rank >= conf->tp_degree || (g->vocab % conf->tp_degree) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = conf->tp_rank * g->local_experts;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", conf->tp_degree }, { "tp_rank", conf->tp_rank }, { "hidden", g->hidden },
		{ "layers", g->layers }, { "full_layers", g->full_layers }, { "vocab_rows", g->vocab / conf->tp_degree },
		{ "ffn_rows", MimoDenseRows(g) }, { "sliding_window", g->window }, { "experts", g->experts },
		{ "local_experts", g->local_experts }, { "expert_first", expected_first }, { "top_k", g->top_k }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(g->tag, &state->pack.pack, checks);
	if ( status == SPARK_STATUS_OK )
		state->expert_first = expected_first;
	return status;
}

static inline SparkStatus MimoHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	geometry->tree_verify = 1u;
	return CudaStageHeadCheckC(
		g->tag, &state->pack.pack, MimoBaseC(state)->tp_degree, g->vocab, g->hidden, geometry, false, false, true);
}

static inline void MimoFfnTensors(const MimoConfig *g, MimoLayer *layer, uint32_t index, CudaStageTensors *t)
{
	if ( index < g->dense_layers )
	{
		const uint32_t dense_rows = MimoDenseRows(g);
		const uint32_t gu = 2u * dense_rows;
		CudaStageAddLin(t, "ffn_gate_up", &layer->ffn_gate_up, (const uint32_t[4]){ gu, g->hidden, 1u, gu });
		CudaStageAddLin(t, "ffn_down", &layer->ffn_down, (const uint32_t[4]){ g->hidden, dense_rows, 1u, g->hidden });
		return;
	}
	const uint32_t c = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	const uint32_t le = g->local_experts;
	CudaStageTensorsAdd(
		t, "router", "bf16", (uint64_t)g->experts * g->hidden * sizeof(uint16_t),
		(const void **)&layer->router, g->experts);
	CudaStageTensorsAdd(
		t, "router_bias", "f32", (uint64_t)g->experts * sizeof(float), (const void **)&layer->router_bias, g->experts);
	CudaStageAddMoeTriplet(
		t, &layer->moe_w1, &layer->moe_w3, &layer->moe_w2, (const uint32_t[5]){ c, le, g->moe_inter, g->hidden, le });
}

static inline SparkStatus MimoLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	MimoLayer *layer = &state->layers[index];
	const uint32_t full = MimoFullLayer(g, index) ? 1u : 0u;
	const uint32_t qkv_rows = (full != 0u ? MimoFullFused(g) : MimoSlidingFused(g)) / g->tp_degree;
	const uint64_t b2 = sizeof(uint16_t);
	CudaStageTensorsAdd(t, "input_norm", "bf16", (uint64_t)g->hidden * b2, (const void **)&layer->input_norm, 0u);
	CudaStageTensorsAdd(
		t, "post_attn_norm", "bf16", (uint64_t)g->hidden * b2, (const void **)&layer->post_attn_norm, 0u);
	CudaStageAddLin(t, "attn_qkv", &layer->qkv, (const uint32_t[4]){ qkv_rows, g->hidden, 1u, qkv_rows });
	CudaStageTensorsAdd(
		t, "attn_out", "bf16", (uint64_t)g->hidden * MimoRankWidth(g) * b2, (const void **)&layer->out, g->hidden);
	if ( full == 0u )
		CudaStageTensorsAdd(t, "sinks", "f32", (uint64_t)g->heads * sizeof(float), (const void **)&layer->sinks, g->heads);
	else
	{
		char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry entry;
		snprintf(key, sizeof(key), "layers.%u.sinks", index);
		if ( SparkNamedPackEntryLoad(&state->pack.pack, key, &entry) == SPARK_STATUS_OK )
		{
			fprintf(stderr, "%s: layer %u is a full-attention layer in the model but the pack gives it sinks\n",
				g->tag, index);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
	}
	MimoFfnTensors(g, layer, index, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoArrange(void *model)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	uint32_t sliding = 0u;
	uint32_t full = 0u;
	for ( uint32_t i = 0u; i < g->layers; ++i )
	{
		state->layers[i].full = MimoFullLayer(g, i) ? 1u : 0u;
		state->layers[i].kv_index = state->layers[i].full != 0u ? full++ : sliding++;
	}
	if ( full != g->full_layers || sliding != MimoSlidingLayers(g) )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus MimoUpload(void *model)
{
	MimoState *state = (MimoState *)model;
	const MimoConfig *g = MimoCfg(state);
	const uint32_t half = g->rope_dim / 2u;
	float inv_freq[2][MM_MAX_ROPE_HALF];
	if ( half > MM_MAX_ROPE_HALF )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t pair = 0u; pair < half; ++pair )
	{
		const float exp = (float)(2u * pair) / (float)g->rope_dim;
		inv_freq[0][pair] = 1.0f / (float)pow((double)g->sliding_theta, (double)exp);
		inv_freq[1][pair] = 1.0f / (float)pow((double)g->full_theta, (double)exp);
	}
	if ( SparkGpuMemcpy(
			state->sliding_inv_freq, inv_freq[0], (size_t)half * sizeof(float),
			SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(
				state->full_inv_freq, inv_freq[1], (size_t)half * sizeof(float),
				SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t MimoReportFields(const void *model, CudaStageReportField *fields)
{
	const MimoState *state = (const MimoState *)model;
	const CudaStageReportField extra[2] = {
		{ "expert_first", state->expert_first }, { "record_stride", state->record_stride }
	};
	return CudaStageReportExtra(MimoBaseC(state), fields, extra, 2u);
}

static inline void MimoLaneSharedCopy(void *to_void, const void *from_void)
{
	MimoState *to = (MimoState *)to_void;
	const MimoState *from = (const MimoState *)from_void;
	to->sliding_inv_freq = from->sliding_inv_freq;
	to->full_inv_freq = from->full_inv_freq;
	MimoBase(to)->kv_error = MimoBaseC(from)->kv_error;
}

static inline void MimoInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const MimoConfig *cfg)
{
	const uint32_t s_slot = MimoSlidingSlotBytes(cfg);
	const uint32_t f_slot = MimoFullSlotBytes(cfg);
	kv[0] = (CudaStageKvViewDesc){
		0u, MimoSlidingLayers(cfg), 0u, cfg->page_slots, s_slot * cfg->page_slots, s_slot, 0u,
		offsetof(MimoState, sliding_views), 0
	};
	kv[1] = (CudaStageKvViewDesc){
		1u, cfg->full_layers, 0u, cfg->page_slots, f_slot * cfg->page_slots, f_slot, 0u,
		offsetof(MimoState, full_views), 0
	};
	*spec = (SparkGpuStageSpec){
		cfg->tag, cfg->report_tag, cfg, cfg->tp_degree, cfg->hidden, cfg->vocab, cfg->layers, cfg->epsilon,
		MM_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(MimoState), SPARK_STATUS_UNSUPPORTED, kv, 2u,
		MimoAccepts, MimoPrepare, MimoConfigCheck, MimoShapeFn, MimoPlan, MimoHead, 0, MimoLayerTensors,
		0, CudaStageBindRefusal, MimoArrange, MimoUpload, 0, 0, MimoReportFields, 0, 0, MimoLaneSharedCopy, 0, 0
	};
}

#define MIMO_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, OPEN_FN) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, OPEN_FN, 2u, MimoInitSpec, CFG) \
	static const SparkStageRunnerModelInterface PREFIX##_iface = SPARK_GPU_STAGE_INTERFACE_INIT( \
		TAG_STR, NAME_STR, "official", OPEN_FN, MimoStep, MimoStepBegin, MimoStepLayer, MimoStepEnd, \
		MimoFrame, .lane = SparkGpuStageLane, .keep_rows = MimoKeepRows)
