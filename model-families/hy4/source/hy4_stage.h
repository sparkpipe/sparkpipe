#pragma once

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_stage_family_dry.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/kernels/attn.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/frame_error.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/project.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_exact_plan.h"
#include "sparkpipe/spark_hy4_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_hy4_embedded.h"

#define HY_THREADS 256u
#define HY_SCALE_GROUP 32u
#define HY_FP8_BLOCK 128u
#define HY_SELECT_CHUNK 256u
#define HY_MAX_LAYERS 80u
#define HY_MAX_INDEX_LAYERS 24u

typedef enum HyWeightCodec
{
	HY_CODEC_MXFP8 = 0u,
	HY_CODEC_FP8_BLOCK128 = 1u,
	HY_CODEC_BF16 = 2u
} HyWeightCodec;

typedef struct HyConfig
{
	const char *tag, *name, *report_tag;
	uint32_t tp_degree, hidden, layers, vocab, streams, heads, nope, rope, value_dim, latent, q_lora;
	float rope_theta;
	uint32_t index_heads, index_dim, index_topk, index_layers, dense_layers, experts, local_experts, top_k, moe_inter;
	float route_scale, swiglu_limit, epsilon, index_norm_epsilon, hc_epsilon, hc_magnitude;
	uint32_t page_slots, swa_heads, sliding_window, index_kpool, moe_hidden, sandwich_norm;
	float swa_rope_theta;
	uint32_t engram_layers, engram_heads_per_order, engram_head_dim, engram_pad_id;
} HyConfig;

#define HyIndexerLayer(l) ((l) == 0u || (l) % 4u == 1u)
#define HyLayerIsSwa(g, l) ((g)->sliding_window && !HyIndexerLayer(l))
#define HyLayerHeads(g, l) (HyLayerIsSwa(g, l) ? (g)->swa_heads : (g)->heads)
#define HyLayerRankHeads(g, l) (HyLayerHeads(g, l) / (g)->tp_degree)
#define HyMaxRankHeads(g) (((g)->swa_heads > (g)->heads ? (g)->swa_heads : (g)->heads) / (g)->tp_degree)
#define HyLayerRopeTheta(g, l) (HyLayerIsSwa(g, l) ? (g)->swa_rope_theta : (g)->rope_theta)
static inline uint32_t HyMoeHidden(const HyConfig *g)
{
	return g->moe_hidden ? g->moe_hidden : g->hidden;
}
#define HyIndexKvLayers(g) ((g)->index_kpool > 1u ? 2u * (g)->index_layers : (g)->index_layers)
#define HyEngramSlot(g, l) (((g)->engram_layers && ((l) % 10u == 1u) && (l) <= 31u) ? (int32_t)((l) / 10u) : -1)
#define HyEngramTotalHeads(g) (2u * (g)->engram_heads_per_order)
#define HyEngramLocalHeads(g) ((g)->engram_layers ? HyEngramTotalHeads(g) / (g)->tp_degree : 0u)
#define HyEngramWidth(g) (HyEngramTotalHeads(g) * (g)->engram_head_dim)
#define HyQkDim(g) ((g)->nope + (g)->rope)
#define HySlot(g) ((g)->latent + (g)->rope)
static inline uint32_t HyResidual(const HyConfig *g)
{
	return g->streams * g->hidden;
}
static inline uint32_t HyIndexWidth(const HyConfig *g)
{
	return g->index_heads * g->index_dim;
}
static inline uint32_t HyRecord(const HyConfig *g)
{
	return (uint32_t)LM_LATENT_SHARD_RECORD_FLOATS(g->latent);
}
#define HyKvSlotBytes(g) (HySlot(g) * 2u)
#define HyIndexSlotBytes(g) ((g)->index_dim * 2u)

typedef struct HyScaled
{
	const void *weight, *scale;
	uint8_t codec;
} HyScaled;

typedef struct HyLayer
{
	const float *attn_hc_fn, *attn_hc_base, *attn_hc_scale, *mlp_hc_fn, *mlp_hc_base, *mlp_hc_scale,
		*sinks, *index_k_norm, *index_k_bias, *index_k_val, *index_k_gate, *index_ape, *router_bias;
	const uint16_t *input_norm, *post_norm, *attn_post_norm, *mlp_post_norm, *q_norm, *kv_norm,
		*uk, *uv, *index_weights, *index_tok_norm, *router, *moe_down_proj, *moe_up_proj;
	const void *engram_table, *engram_table_scale;
	const uint64_t *engram_mult, *engram_primes, *engram_offsets;
	const uint16_t *engram_head_norms, *engram_kv_w, *engram_kv_b, *engram_norm_k,
		*engram_norm_q, *engram_pre_gamma, *engram_hc_scales;
	HyScaled q_a, q_b, kv_a, gate, out, index_q, index_k, ffn_gate_up, ffn_down;
	HyScaled moe_w1, moe_w3, moe_w2, shared_gate_up, shared_down;
	uint32_t index_slot;
	uint8_t engram_table_codec;
} HyLayer;

typedef struct HyState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, shared_rows, expert_first, context_capacity, local_capacity, bitmap_words;
	uint32_t indexing_units_max, collective_capacity, engram_pad_compressed, engram_table_rows[4];
	uint64_t partial_stride;
	HyLayer layers[HY_MAX_LAYERS];
	const float *head_hc_fn, *head_hc_base, *head_hc_scale;
	const uint32_t *engram_lookup_table;
	uint16_t *streams;
	float *hc_post, *hc_partial;
	uint16_t *normed, *partial, *q_resid, *q, *query, *kv, *gathered;
	float *send, *received;
	uint16_t *latent, *value, *gate, *index_q, *index_k;
	float *index_weights, *index_scores;
	uint32_t *index_bitmaps, *selected, *split_positions, *split_offsets,
		*gather_seq, *gather_offset, *gather_context, *group_pos, *group_ctx, *recalled_groups;
	uint16_t *gate_up, *intermediate;
	float *router_logits;
	uint32_t *route_expert, *route_global;
	float *route_weight;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	float *packed_weight;
	uint16_t *expert_gate, *expert_up, *expert_act, *expert_out, *routed_in, *routed_latent,
		*shared_gate_up, *shared_act, *shared_out, *engram_local, *engram_embed, *engram_kv;
	uint64_t *engram_ids;
	uint32_t *row_lane, *row_ordinal, *engram_history;
	LmKvShardView kv_views[HY_MAX_LAYERS], index_views[HY_MAX_INDEX_LAYERS];
} HyState;
static_assert(offsetof(HyState, engram_history) - offsetof(HyState, streams) == 56u * sizeof(void *),
	"HyState arena pointers must remain contiguous");

typedef struct HyFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
} HyFrame;

#define HyBase(s) ((CudaStageState *)&(s)->pack)
#define HyBaseC(s) ((const CudaStageState *)&(s)->pack)
#define HyCfg(s) StageCfg(HyConfig, (s))

#define HyToFormat(c) ((c) == HY_CODEC_BF16 ? LM_FMT_BF16 : ((c) == HY_CODEC_FP8_BLOCK128 ? LM_FMT_FP8 \
	: LM_FMT_MXFP8))

#define HyScales(w, g, r, id) ((w)->codec == HY_CODEC_FP8_BLOCK128 \
	? LmScaleTensorBuild((w)->scale, LM_SCALE_ENCODING_F32, (g), (r), (id), 1u, HY_FP8_BLOCK) \
	: ((w)->codec == HY_CODEC_MXFP8 \
		? LmScaleTensorBuild((w)->scale, LM_SCALE_ENCODING_UE8M0, (g), (r), (id), 1u, HY_SCALE_GROUP) \
		: LmScaleTensorNone()))
typedef struct HySkinnyReq
{
	uint8_t codec;
	const LmSkinnyDenseTarget *targets;
	uint32_t count;
	const uint16_t *src;
	uint32_t rows, in_dim, exact, skip_part, skip_max_ctx;
} HySkinnyReq;

#define HySkinnyRun(r, s0, s1, s2, sm) LmSkinnyDenseMultiC(HyToFormat((r)->codec), (r)->targets, \
	(r)->count, (r)->src, (r)->rows, (r)->in_dim, (sm), (r)->exact, 0u, (r)->skip_part, (s0), (s1), (s2), \
		(r)->skip_max_ctx)
typedef struct HyMultiMmaReq
{
	bool fp8_f32;
	const HyScaled *weights;
	uint16_t *const *dests;
	const uint32_t *dims;
	uint32_t count;
	const uint16_t *source;
	uint32_t rows, k_dim;
} HyMultiMmaReq;

static const uint32_t kHyMultiIds[2][4] = {
	{ HY4SKL2_hy4_multi_linear_mxfp8_64x64, HY4SKL2_hy4_multi_linear_mxfp8_128x128,
		HY4SKL2_hy4_multi_linear_mxfp8_16x64, HY4SKL2_hy4_multi_linear_mxfp8_32x64 },
	{ HY4SKL2_hy4_multi_linear_fp8_64x64, HY4SKL2_hy4_multi_linear_fp8_128x128,
		HY4SKL2_hy4_multi_linear_fp8_16x64, HY4SKL2_hy4_multi_linear_fp8_32x64 }
};

static inline int32_t HyMultiMma(const HyMultiMmaReq *r, SparkGpuStream sm)
{
	uint32_t n64 = 0u, n128 = 0u, fi = r->fp8_f32 ? 1u : 0u;
	for ( uint32_t t = 0u; t < r->count; ++t )
	{
		n64 += (r->dims[t] + 63u) / 64u;
		n128 += (r->dims[t] + 127u) / 128u;
	}
	bool u128 = r->rows > 96u && n128 * ((r->rows + 127u) / 128u) >= 24u;
	uint32_t mode = 0u, tn = u128 ? 128u : 64u;
	if ( u128 ) mode = 1u;
	else if ( r->rows <= 16u ) mode = 2u;
	else if ( r->rows <= 48u || n64 * ((r->rows + 63u) / 64u) < 48u ) mode = 3u;
	static const uint32_t kTm[4] = { 64u, 128u, 16u, 32u }, kStg[4] = { 2u, 2u, 3u, 3u };
	LmStreamMulti128Args args = { .cnt = r->count };
	for ( uint32_t t = 0u; t < r->count; ++t )
	{
		args.w[t] = r->weights[t].weight;
		args.sc[t] = r->weights[t].scale;
		args.out[t] = r->dests[t];
		args.n[t] = r->dims[t];
		args.tp[t + 1u] = args.tp[t] + (r->dims[t] + tn - 1u) / tn;
	}
	const SparkGpuArg a[4] = { SGB(&args, 136u, 8u), SGP(r->source), SGU(r->rows), SGU(r->k_dim) };
	uint32_t sh = (u128 && !r->fp8_f32) ? 101376u : kStg[mode] * (kTm[mode] * 256u + tn * 128u);
	return Hy4Skl2LaunchArgs(kHyMultiIds[fi][mode], (r->rows + kTm[mode] - 1u) / kTm[mode], args.tp[args.cnt],
		1u, 256u, 1u, sh, sm, a, 4u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define HyForceStream(st, r, od, th) (CudaStagePrefillUnified(st) || ((st)->commit && ((r) > 16u || ((r) > 8u && ( \
	od) >= (th)))))
static inline int32_t HyLinearRun(const HyScaled *w, void *const p[2],
	const uint32_t u[4], const SparkStageRunnerStep *step, SparkGpuStream sm)
{
	uint32_t rw = u[0], id = u[1], od = u[2], sk = u[3], ex = !step->commit, fs = HyForceStream(step, rw, od,
		w->codec == HY_CODEC_BF16 ? 4096u : 2048u);
	LmScaleTensor sc = HyScales(w, 1u, od, id);
	if ( !fs && sk && rw == 1u )
	{
		LmSkinnyDenseTarget t = StageScaledTgt(w->weight, p[1], od, sc);
		HySkinnyReq sr = { w->codec, &t, 1u, p[0], rw, id, ex, 0u, sk };
		int32_t st = HySkinnyRun(&sr, step->sequence_of_row, step->context_length, step->positions, sm);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	bool mok = w->codec == HY_CODEC_MXFP8 && id >= 2048u && !(id % 128u);
	if ( fs && mok && od >= 1536u && !(od & 1u) )
	{
		uint16_t *d1[1] = { p[1] };
		HyMultiMmaReq mr = { false, w, d1, &u[2], 1u, p[0], rw, id };
		return HyMultiMma(&mr, sm);
	}
	return LmLinearDispatchC(HyToFormat(w->codec), w->weight, sc, p[0], p[1], 0,
		rw, id, od, fs, ex, step->multiprocessors, sm);
}
#define HyLinear(w, src, dst, rows, in_d, out_d, step, sm, sk) \
	HyLinearRun((w), (void *const[2]){ (void *)(uintptr_t)(src), (dst) }, (const uint32_t[4]){ (rows), (in_d), ( \
		out_d), (sk) }, (step), (sm))
static inline int32_t HyDense16Run(void *const p[4], const uint32_t u[4],
	const SparkStageRunnerStep *step, SparkGpuStream sm)
{
	uint32_t ex = !step->commit, fs = HyForceStream(step, u[0], u[2], 4096u);
	if ( !fs && u[3] && u[0] == 1u )
	{
		LmSkinnyArguments a = { .weight = p[0], .activation = p[1], .output_bf16 = p[2], .output_f32 = p[3],
			.scale = LmScaleTensorNone(), .rows = u[0], .input_dimension = u[1], .output_dimension = u[2],
			.skip_sequence_of_row = step->sequence_of_row, .skip_context_length = step->context_length,
			.skip_row_position = step->positions, .skip_max_context = u[3] };
		int32_t st = LmSkinnyLaunchC(LM_FMT_BF16, &a, sm, ex, 0u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return LmLinearDispatchC(LM_FMT_BF16, p[0], LmScaleTensorNone(), p[1], p[2], p[3],
		u[0], u[1], u[2], fs, ex, step->multiprocessors, sm);
}
#define HyDense16(w, src, dst, df, rows, in_d, out_d, step, sm, sk) \
	HyDense16Run((void *const[4]){ (void *)(uintptr_t)(w), (void *)(uintptr_t)(src), (dst), (df) }, \
		(const uint32_t[4]){ (rows), (in_d), (out_d), (sk) }, (step), (sm))
static inline SparkStatus HyMergeRun(HyState *st, SparkKvShard sh, void *const p[5],
	const uint64_t u[5], SparkGpuStream sm)
{
	const SparkStageRunnerStep *step = p[1];
	for ( uint32_t f = 0u; f < (uint32_t)u[4]; f += HY_SELECT_CHUNK )
	{
		uint32_t c = (uint32_t)u[4] - f < HY_SELECT_CHUNK ? (uint32_t)u[4] - f : HY_SELECT_CHUNK, tk = (uint32_t)u[2];
		const uint8_t *src = (const uint8_t *)p[0] + (uint64_t)f * u[1] * LM_INDEX_SHARD_CANDIDATE_BYTES;
		STG_GPU(LmIndexSelectMergeLaunchC(src, u[0], sh, (uint32_t)u[1], step->sequence_of_row + u[3] + f,
			p[2], (const uint32_t *)p[3] + u[3] + f, tk, tk, c, st->bitmap_words, st->index_bitmaps,
			(uint32_t *)p[4] + (uint64_t)f * tk, HyBase(st)->kv_error, sm));
	}
	return SPARK_STATUS_OK;
}
#define HyMergeChunked(st, sh, cd, rs, kp, step, cl, rp, tk, ro, rc, ds, sm) \
	HyMergeRun((st), (sh), (void *const[5]){ (void *)(uintptr_t)(cd), (void *)(uintptr_t)(step), \
		(void *)(uintptr_t)(cl), (void *)(uintptr_t)(rp), (ds) }, \
		(const uint64_t[5]){ (rs), (kp), (tk), (ro), (rc) }, (sm))
#include "hy4_stage_attn_helpers.h"

static inline SparkStatus HyAttnFusedIn(const HyAttnCtx *ctx, bool mma, bool done[3])
{
	const HyState *st = ctx->state;
	const HyLayer *ly = ctx->layer;
	const HyConfig *g = ctx->cfg;
	bool ag = ly->gate.codec == ly->q_a.codec, ak = ctx->has_idx && ly->index_k.codec == ly->q_a.codec;
	HyScaled ws[4] = { ly->q_a, ly->kv_a };
	uint16_t *ds[4] = { st->q_resid, st->kv };
	uint32_t ns[4] = { g->q_lora, ctx->slot }, cnt = 2u;
	if ( ag )
	{
		ws[cnt] = ly->gate;
		ds[cnt] = st->gate;
		ns[cnt++] = ctx->rank_heads * g->value_dim;
	}
	if ( ak )
	{
		ws[cnt] = ly->index_k;
		ds[cnt] = st->index_k;
		ns[cnt++] = g->index_dim;
	}
	if ( mma )
	{
		HyMultiMmaReq mr = { ly->q_a.codec == HY_CODEC_FP8_BLOCK128, ws, ds, ns, cnt, st->normed, ctx->rows, g->hidden };
		STG_LM(HyMultiMma(&mr, ctx->stream));
	}
	else
	{
		LmSkinnyDenseTarget t[4];
		for ( uint32_t i = 0u; i < cnt; ++i )
			t[i] = StageScaledTgt(ws[i].weight, ds[i], ns[i], HyScales(&ws[i], 1u, ns[i], g->hidden));
		HySkinnyReq sr = { ly->q_a.codec, t, cnt, st->normed, ctx->rows, g->hidden, ctx->exact, LM_SKINNY_MULTI_MAX, 0u };
		if ( HySkinnyRun(&sr, 0, 0, 0, ctx->stream) != LM_LAUNCH_OK ) return SPARK_STATUS_OK;
	}
	done[0] = true;
	done[1] = ag;
	done[2] = ak;
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyAttnFinishIn(const HyAttnCtx *ctx, const bool done[3], bool kv_only, bool prefill)
{
	const HyLayer *ly = ctx->layer;
	const HyConfig *g = ctx->cfg;
	const SparkStageRunnerStep *sp = ctx->step;
	SparkGpuStream sm = ctx->stream;
	uint16_t *nm = ctx->state->normed;
	uint32_t rw = ctx->rows, h = g->hidden;
	if ( !done[0] )
	{
		STG_LM(HyLinear(&ly->q_a, nm, ctx->state->q_resid, rw, h, g->q_lora, sp, sm, 0u));
		if ( !kv_only ) STG_LM(HyLinear(&ly->kv_a, nm, ctx->state->kv, rw, h, ctx->slot, sp, sm, 0u));
	}
	if ( !done[1] ) STG_LM(HyLinear(&ly->gate, nm, ctx->state->gate, rw, h, ctx->rank_heads * g->value_dim, sp, sm, 0u));
	if ( !ctx->has_idx ) return SPARK_STATUS_OK;
	if ( !done[2] ) STG_LM(HyLinear(&ly->index_k, nm, ctx->state->index_k, rw, h, g->index_dim, sp, sm, 0u));
	if ( ctx->host_dense ) return SPARK_STATUS_OK;
	if ( !prefill && (rw <= 64u || ctx->exact) )
	{
		STG_GPU(Hy4Skl2_glm52_index_head_skip_256(S2D(g->index_heads, (rw + 7u) / 8u, sm), ly->index_weights,
			nm, ctx->state->index_weights, sp->sequence_of_row, sp->context_length, sp->positions, rw, h, g->index_heads,
				g->index_topk));
		return SPARK_STATUS_OK;
	}
	STG_LM(HyDense16(ly->index_weights, nm, 0, ctx->state->index_weights, rw, h, g->index_heads, sp, sm, rw == 1u
		? g->index_topk : 0u));
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyProjectAttnIn(const HyAttnCtx *ctx)
{
	HyState *st = ctx->state;
	const HyLayer *ly = ctx->layer;
	const HyConfig *g = ctx->cfg;
	uint32_t rw = ctx->rows, h = g->hidden, qc = ly->q_a.codec;
	bool pf = CudaStagePrefillUnified(ctx->step), sq = qc == ly->kv_a.codec, um = pf || (!ctx->exact && rw > 8u);
	bool kvi = !pf && !ctx->exact && rw <= 16u, done[3] = { false, false, false }, kv_only = false;
	if ( !pf && sq && (rw <= (qc == HY_CODEC_BF16 ? 16u : 8u) || ctx->exact) )
		(void)HyAttnFusedIn(ctx, false, done);
	else if ( sq && qc != HY_CODEC_BF16 && !(h % 128u) && um )
		STG_OK(HyAttnFusedIn(ctx, true, done));
	else if ( kvi && ctx->has_idx && ly->kv_a.codec == ly->index_k.codec )
	{
		const LmSkinnyDenseTarget t[2] = {
			StageScaledTgt(ly->kv_a.weight, st->kv, ctx->slot, HyScales(&ly->kv_a, 1u, ctx->slot, h)),
			StageScaledTgt(ly->index_k.weight, st->index_k, g->index_dim, HyScales(&ly->index_k, 1u, g->index_dim, h)) };
		HySkinnyReq sr = { ly->kv_a.codec, t, 2u, st->normed, rw, h, 0u, LM_SKINNY_MULTI_MAX, 0u };
		kv_only = done[2] = HySkinnyRun(&sr, 0, 0, 0, ctx->stream) == LM_LAUNCH_OK;
	}
	return HyAttnFinishIn(ctx, done, kv_only, pf);
}
#include "hy4_stage_moe.h"
static inline SparkStatus HyAttention(
	HyState *state, const HyFrame *frame, const HyLayer *layer, uint32_t index)
{
	if ( index > 0u && HyEngramSlot(HyCfg(state), index) >= 0 )
	{
		STG_OK(HyEngram(state, frame, layer));
		STG_OK(HyHyperStep(state, frame, layer, HY_ATTENTION_PART, false));
	}
	HyAttnCtx ctx;
	HyAttnCtxInit(&ctx, state, frame, layer, index);
	STG_REQ(ctx.base->kv_attached && ctx.partial_stride <= state->partial_stride,
		SPARK_STATUS_INVALID_ARGUMENT);
	STG_OK(HyProjectAttnIn(&ctx));
	STG_OK(HyAttnProjectQ(&ctx));
	STG_OK(HyAttnRunIndexQ(&ctx));
	STG_OK(HyAttnQueryRope(&ctx));
	STG_OK(HyAttnKvStore(&ctx));
	STG_OK(ctx.use_kv_gather ? HyAttnGatherPrefill(&ctx) : HyAttnShardAttend(&ctx));
	return HyAttnValueOut(&ctx);
}


static inline SparkStatus HyStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	HyState *st = (HyState *)model;
	HyFrame *fr = (HyFrame *)frame_void;
	const CudaStageState *base = HyBaseC(st);
	const HyConfig *g = HyCfg(st);
	STG_OK(CudaStageCheckTreeBeginC(step, false, 0));
	STG_REQ(step->rows && step->rows <= base->max_rows && step->sequences <= base->slots,
		SPARK_STATUS_CAPACITY_EXCEEDED);
	fr->step = step;
	fr->stream = (SparkGpuStream)queue;
	STG_GPU(Hy4Skl2_hy4_hc_expand_256(S2D(LmVecBlocksC(g->hidden, HY_THREADS), step->rows, fr->stream),
		step->hidden_bf16, st->streams, g->hidden));
	if ( g->engram_layers && !step->tree )
		STG_GPU(Hy4Skl2_ngram_row_lanes_256(S1D(step->sequences, fr->stream),
			step->sequence_row_begin, step->sequence_row_indices, st->row_lane, st->row_ordinal));
	if ( HyEngramSlot(g, 0u) >= 0 ) STG_OK(HyEngram(st, fr, &st->layers[0]));
	return HyHyperStep(st, fr, &st->layers[0], HY_ATTENTION_PART, false);
}

static inline SparkStatus HyStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	HyState *st = (HyState *)model;
	const HyFrame *fr = (const HyFrame *)frame_void;
	const HyConfig *g = HyCfg(st);
	const CudaStageState *bs = HyBaseC(st);
	const HyLayer *ly = &st->layers[index];
	SparkGpuStream sm = fr->stream;
	uint32_t rw = fr->step->rows, h = g->hidden;
	(void)queue;
	STG_OK(HyAttention(st, fr, ly, index));
	STG_OK(CudaStageAllReduceSum(bs, sm, st->partial, rw));
	if ( g->sandwich_norm ) STG_GPU(Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(S1D(rw, sm), st->partial, ly->attn_post_norm,
		st->partial, h, h, g->epsilon));
	STG_OK(HyHyperStep(st, fr, ly, HY_FFN_PART, true));
	if ( index < g->dense_layers )
	{
		STG_LM(HyLinear(&ly->ffn_gate_up, st->normed, st->gate_up, rw, h, 2u * st->ffn_rows, fr->step, sm, 0u));
		STG_GPU(Hy4Skl2_ling_silu_mul_limit_256(S1D(rw, sm), st->gate_up, st->intermediate, st->ffn_rows, 0u, INFINITY));
		STG_LM(HyLinear(&ly->ffn_down, st->intermediate, st->partial, rw, st->ffn_rows, h, fr->step, sm, 0u));
	}
	else STG_OK(HyExperts(st, fr, ly));
	STG_OK(CudaStageAllReduceSum(bs, sm, st->partial, rw));
	if ( g->sandwich_norm ) STG_GPU(Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(S1D(rw, sm), st->partial, ly->mlp_post_norm,
		st->partial, h, h, g->epsilon));
	if ( index + 1u < g->layers && HyEngramSlot(g, index + 1u) < 0 )
		STG_OK(HyHyperStep(st, fr, &st->layers[index + 1u], HY_ATTENTION_PART, true));
	else
		STG_GPU(Hy4Skl2_hy4_hc_post_256(S2D(LmVecBlocksC(h, HY_THREADS), rw, sm), st->streams, st->partial, st->hc_post, h));
	STG_OK(CudaStageLaunched());
	CudaStageLayerDone(bs, index);
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	HyState *st = (HyState *)model;
	const HyFrame *fr = (const HyFrame *)frame_void;
	const SparkStageRunnerStep *sp = fr->step;
	const HyConfig *g = HyCfg(st);
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( g->engram_layers && sp->commit )
		STG_GPU(Hy4Skl2_ngram_history_64(S1D((sp->sequences + 63u) / 64u, fr->stream), sp->token_ids, st->engram_lookup_table,
			sp->sequence_row_begin, sp->sequence_row_indices, sp->recurrent_index, st->engram_history, 4u, sp->sequences, 2u,
				1u, 0));
	STG_GPU(LmHcMixC(g->streams, g->streams, g->hidden, st->streams, st->head_hc_fn, st->head_hc_scale,
		st->head_hc_base, st->hc_partial, 0, sp->hidden_bf16, sp->rows, g->epsilon, g->hc_epsilon, 0.0f, fr->stream));
	return CudaStageLaunched();
}
CUDA_STAGE_DEFINE_STEP(HyStep, HyStepBegin, HyStepLayer, HyStepEnd, HyFrame, HyCfg((const HyState *)model)->layers)

static inline SparkStatus HyKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	HyState *st = (HyState *)model;
	const HyConfig *g = HyCfg(st);
	STG_OK(CudaStageKeepMoveTwoViewsC(g->page_slots, HyKvSlotBytes(g), st->kv_views, g->layers,
		HySlot(g), HyIndexSlotBytes(g), st->index_views, HyIndexKvLayers(g), g->index_dim,
		HyBaseC(st), step, kept, stream_void, true));
	if ( g->engram_layers )
		STG_GPU(Hy4Skl2_ngram_history_64(S1D((step->sequences + 63u) / 64u, (SparkGpuStream)stream_void),
			step->token_ids, st->engram_lookup_table, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, st->engram_history,
			4u, step->sequences, 2u, 1u, kept));
	return SPARK_STATUS_OK;
}

static inline void HyPlanAttn(const HyState *s, uint64_t sz[29])
{
	const CudaStageState *st = HyBaseC(s);
	const HyConfig *g = HyCfg(s);
	uint64_t r = st->max_rows, ub = (uint64_t)g->hidden * 2u, w = r * ub, rh = HyMaxRankHeads(g),
		ch = r < HY_SELECT_CHUNK ? r : HY_SELECT_CHUNK, sl4 = (uint64_t)st->slots * 4u,
		sr = ((r + st->tp_degree - 1u) / st->tp_degree) * st->tp_degree,
		c0 = (uint64_t)st->tp_degree * s->partial_stride * 4u, c1 = sr * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES,
		cm = c0 > c1 ? c0 : c1, kp = g->index_kpool > 1u;
	const uint64_t a[29] = { r * HyResidual(g) * 2u, r * g->streams * 4u, LmHcMixPartialBytes(r, 2u * g->streams),
		w, w, r * g->q_lora * 2u, r * rh * HyQkDim(g) * 2u, (uint64_t)s->indexing_units_max * ub,
		r * HySlot(g) * 2u, (uint64_t)st->tp_degree * s->indexing_units_max * ub, cm, cm,
		r * rh * g->latent * 2u, r * rh * g->value_dim * 2u, r * rh * g->value_dim * 2u,
		r * HyIndexWidth(g) * 2u, r * g->index_dim * 2u, r * g->index_heads * 4u,
		r * s->local_capacity * 4u, ch * 2u * s->bitmap_words * 4u, sr * g->index_topk * 4u,
		sr * g->index_topk * 4u, r * (st->tp_degree + 1u) * 4u, 4u, sl4, sl4,
		kp * r * 4u, kp * sl4, kp ? sr * (g->index_topk / g->index_kpool) * 4u : 0u };
	memcpy(sz, a, sizeof(a));
}
static inline uint64_t HyPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	HyState *s = (HyState *)model;
	const CudaStageState *st = HyBaseC(s);
	const HyConfig *g = HyCfg(s);
	uint64_t r = st->max_rows, rt4 = r * g->top_k * 4u, g4 = (g->local_experts + 2u) * 4u, ub = (uint64_t)g->hidden * 2u,
		mh = HyMoeHidden(g), mi2 = r * g->top_k * g->moe_inter * 2u, lm = g->moe_hidden ? r * mh * 2u : 0u,
		eg = g->engram_layers != 0u, eu = eg ? (r * HyEngramLocalHeads(g) * g->engram_head_dim + g->hidden
			- 1u) / g->hidden : 0u, sz[57];
	HyPlanAttn(s, sz);
	const uint64_t b[28] = { r * 4u * s->ffn_rows, r * 2u * s->ffn_rows, r * g->experts * 4u,
		rt4, rt4, rt4, g4, rt4, rt4, g4, g4, rt4, mi2, mi2, mi2, r * g->top_k * mh * 2u, lm, lm,
		r * 4u * s->shared_rows, r * 2u * s->shared_rows, r * ub, eu * ub,
		eg * r * HyEngramWidth(g) * 2u, eg * r * (g->streams + 1u) * g->hidden * 2u,
		eg * r * HyEngramTotalHeads(g) * 8u, eg * r * 4u, eg * r * 4u, (eg && !lane) ? (uint64_t)st->slots * 16u : 0u };
	memcpy(sz + 29, b, sizeof(b));
	return StagePlaceSpan(s, offsetof(HyState, streams), sz, 57u, base_ptr);
}
static inline SparkStatus HyShapeFn(void *model)
{
	HyState *s = (HyState *)model;
	const CudaStageState *st = HyBaseC(s);
	const HyConfig *g = HyCfg(s);
	uint64_t ub = (uint64_t)g->hidden * 2u, rows = st->max_rows;
	CudaStageIdxCap(&s->context_capacity, &s->local_capacity, &s->bitmap_words, st->tp_degree, g->index_topk);
	uint64_t qk_b = rows * HyMaxRankHeads(g) * HySlot(g) * 2u,
		cd_b = rows * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	s->indexing_units_max = (uint32_t)((qk_b + cd_b + ub - 1u) / ub);
	if ( g->engram_layers )
	{
		uint32_t eu = (uint32_t)((rows * HyEngramLocalHeads(g) * g->engram_head_dim + g->hidden - 1u) / g->hidden);
		if ( eu > s->indexing_units_max ) s->indexing_units_max = eu;
	}
	s->partial_stride = CudaStageRecordStride(st->max_rows, (uint64_t)HyMaxRankHeads(g) * HyRecord(g), g->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t HyAccepts(const SparkStageRunnerConfiguration *conf)
{
	return conf->kv_pages_per_sequence ? 1u : 0u;
}

static inline SparkStatus HyPrepare(void *model, const SparkStageRunnerConfiguration *conf)
{
	HyState *s = (HyState *)model;
	s->context_capacity = conf->kv_pages_per_sequence * HyCfg(s)->page_slots;
	s->collective_capacity = conf->device_collective ? conf->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyConfigCheck(void *model, const SparkStageRunnerConfiguration *conf)
{
	HyState *s = (HyState *)model;
	const HyConfig *g = HyCfg(s);
	const SparkNamedPack *pk = &s->pack.pack;
	const uint32_t bd[3] = { g->hidden, g->layers, g->vocab }, md[3] = { g->experts, g->local_experts, g->top_k };
	STG_OK(StageCheckBasePack(g->tag, pk, conf, bd));
	STG_OK(StageCheckMoePack(g->tag, pk, conf->tp_rank, md, &s->expert_first));
	const CudaStagePackValue widths[] = { { "ffn_rows", &s->ffn_rows }, { "shared_rows", &s->shared_rows } };
	STG_REQ(CUDA_STAGE_PACK_VALUES(pk, widths) == SPARK_STATUS_OK, SPARK_STATUS_PARSE_ERROR);
	STG_REQ(s->ffn_rows % 32u == 0u && s->shared_rows % 32u == 0u, SPARK_STATUS_TARGET_MISMATCH);
	if ( g->engram_layers )
	{
		const CudaStagePackValue ev[] = {
			{ "engram_pad_compressed", &s->engram_pad_compressed },
			{ "engram_table_rows_0", &s->engram_table_rows[0] },
			{ "engram_table_rows_1", &s->engram_table_rows[1] },
			{ "engram_table_rows_2", &s->engram_table_rows[2] },
			{ "engram_table_rows_3", &s->engram_table_rows[3] }
		};
		STG_REQ(CUDA_STAGE_PACK_VALUES(pk, ev) == SPARK_STATUS_OK, SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyHead(void *model, SparkStageRunnerModelGeometry *geom)
{
	HyState *s = (HyState *)model;
	const HyConfig *g = HyCfg(s);
	geom->tree_verify = 1u;
	geom->sparse_context_threshold = g->index_topk;
	if ( g->index_kpool > 1u ) geom->tree_slot_grain = g->tp_degree * g->index_kpool;
	return CudaStageHeadCheckC(g->tag, &s->pack.pack, HyBaseC(s)->tp_degree, g->vocab, g->hidden,
		geom, false, false, true);
}

static inline SparkStatus HyArrange(void *model)
{
	HyState *s = (HyState *)model;
	const HyConfig *g = HyCfg(s);
	uint32_t idx = 0u;
	for ( uint32_t i = 0u; i < g->layers; ++i )
	{
		if ( HyIndexerLayer(i) ) s->layers[i].index_slot = idx++;
		else s->layers[i].index_slot = !idx ? 0u : idx - 1u;
	}
	if ( idx != g->index_layers || !HyIndexerLayer(0u) )
	{
		fprintf(stderr, "%s: %u indexer layers, the model has %u and the first layer must run one\n",
			g->tag, idx, g->index_layers);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyIndexShardOf(const void *model, const SparkStageRunnerKv *kv, SparkKvShard *shard)
{
	const HyConfig *g = HyCfg((const HyState *)model);
	*shard = kv->context_shard;
	if ( g->index_kpool > 1u ) shard->grain = g->index_kpool;
	return SPARK_STATUS_OK;
}

static inline uint32_t HyRecurrentParts(const void *model, CudaStageRecurrent *parts)
{
	const HyState *s = (const HyState *)model;
	if ( !HyCfg(s)->engram_layers ) return 0u;
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->engram_history, 16u, 1u };
	return 1u;
}

static inline uint32_t HyReportFields(const void *model, CudaStageReportField *fields)
{
	const HyState *s = (const HyState *)model;
	const CudaStageReportField ex[] = {
		{ "ffn_rows", s->ffn_rows }, { "shared_rows", s->shared_rows },
		{ "expert_first", s->expert_first }, { "context", s->context_capacity }
	};
	return CudaStageReportExtra(HyBaseC(s), fields, ex, 4u);
}

static inline void HyLaneSharedCopy(void *to_void, const void *from_void)
{
	HyState *to = (HyState *)to_void;
	const HyState *from = (const HyState *)from_void;
	HyBase(to)->kv_error = HyBaseC(from)->kv_error;
	to->engram_history = from->engram_history;
}

static inline void HyInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const HyConfig *cfg)
{
	uint32_t kv_s = HyKvSlotBytes(cfg), idx_s = HyIndexSlotBytes(cfg);
	kv[0] = (CudaStageKvViewDesc){ 0u, cfg->layers, 0u, cfg->page_slots,
		kv_s * cfg->page_slots, kv_s, 0u, offsetof(HyState, kv_views), 0 };
	kv[1] = (CudaStageKvViewDesc){ 1u, HyIndexKvLayers(cfg), 0u, cfg->page_slots,
		idx_s * cfg->page_slots, idx_s, 0u, offsetof(HyState, index_views),
		cfg->index_kpool > 1u ? HyIndexShardOf : 0 };
	*spec = (SparkGpuStageSpec){
		cfg->tag, cfg->report_tag, cfg, cfg->tp_degree, cfg->hidden, cfg->vocab, cfg->layers, cfg->epsilon,
		HY_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(HyState), SPARK_STATUS_UNSUPPORTED, kv, 2u,
		HyAccepts, HyPrepare, HyConfigCheck, HyShapeFn, HyPlan, HyHead, HyGlobalTensors, HyLayerTensors, 0, 0,
		HyArrange, 0, 0, cfg->engram_layers ? HyRecurrentParts : 0, HyReportFields, 0, 0, HyLaneSharedCopy, 0, 0
	};
}
