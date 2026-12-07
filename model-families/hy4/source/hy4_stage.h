#pragma once

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "inference/kernels/attn.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/formats/mxfp8.h"
#include "inference/kernels/frame_error.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/topk_group.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_hy4_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_hy4_embedded.h"

#define HY_THREADS 256u
#define HY_SCALE_GROUP 32u
#define HY_FP8_BLOCK 128u
#define HY_SELECT_CHUNK 256u
#define HY_MAX_LAYERS 80u
#define HY_MAX_INDEX_LAYERS 24u

typedef enum HyWeightCodec { HY_CODEC_MXFP8 = 0u, HY_CODEC_FP8_BLOCK128 = 1u, HY_CODEC_BF16 = 2u } HyWeightCodec;

typedef struct HyConfig
{
	const char *tag, *name, *report_tag;
	uint32_t tp_degree, hidden, layers, vocab, streams, heads, nope, rope, value_dim, latent, q_lora;
	float rope_theta;
	uint32_t index_heads, index_dim, index_topk, index_layers, dense_layers, experts, local_experts, top_k, moe_inter;
	float route_scale, swiglu_limit, epsilon, index_norm_epsilon, hc_epsilon, hc_magnitude;
	uint32_t page_slots;
	uint32_t swa_heads, sliding_window, index_kpool, moe_hidden, sandwich_norm;
	float swa_rope_theta;
	uint32_t engram_layers, engram_heads_per_order, engram_head_dim, engram_pad_id;
} HyConfig;

static inline bool HyIndexerLayer(uint32_t layer) { return layer == 0u || layer % 4u == 1u; }
static inline bool HyLayerIsSwa(const HyConfig *g, uint32_t layer) { return g->sliding_window != 0u && !HyIndexerLayer(layer); }
static inline uint32_t HyLayerHeads(const HyConfig *g, uint32_t layer) { return HyLayerIsSwa(g, layer) ? g->swa_heads : g->heads; }
static inline uint32_t HyLayerRankHeads(const HyConfig *g, uint32_t layer) { return HyLayerHeads(g, layer) / g->tp_degree; }
static inline uint32_t HyMaxRankHeads(const HyConfig *g) { return (g->swa_heads > g->heads ? g->swa_heads : g->heads) / g->tp_degree; }
static inline float HyLayerRopeTheta(const HyConfig *g, uint32_t layer) { return HyLayerIsSwa(g, layer) ? g->swa_rope_theta : g->rope_theta; }
static inline uint32_t HyMoeHidden(const HyConfig *g) { return g->moe_hidden != 0u ? g->moe_hidden : g->hidden; }
static inline uint32_t HyIndexKvLayers(const HyConfig *g) { return g->index_kpool > 1u ? 2u * g->index_layers : g->index_layers; }
static inline int32_t HyEngramSlot(const HyConfig *g, uint32_t layer) { return (g->engram_layers != 0u && (layer == 1u || layer == 11u || layer == 21u || layer == 31u)) ? (int32_t)(layer / 10u) : -1; }
static inline uint32_t HyEngramTotalHeads(const HyConfig *g) { return 2u * g->engram_heads_per_order; }
static inline uint32_t HyEngramLocalHeads(const HyConfig *g) { return g->engram_layers != 0u ? HyEngramTotalHeads(g) / g->tp_degree : 0u; }
static inline uint32_t HyEngramWidth(const HyConfig *g) { return HyEngramTotalHeads(g) * g->engram_head_dim; }
static inline uint32_t HyQkDim(const HyConfig *g) { return g->nope + g->rope; }
static inline uint32_t HySlot(const HyConfig *g) { return g->latent + g->rope; }
static inline uint32_t HyResidual(const HyConfig *g) { return g->streams * g->hidden; }
static inline uint32_t HyIndexWidth(const HyConfig *g) { return g->index_heads * g->index_dim; }
static inline uint32_t HyRecord(const HyConfig *g) { return LM_LATENT_SHARD_RECORD_FLOATS(g->latent); }
static inline uint32_t HyKvSlotBytes(const HyConfig *g) { return HySlot(g) * 2u; }
static inline uint32_t HyIndexSlotBytes(const HyConfig *g) { return g->index_dim * 2u; }

typedef struct HyScaled { const void *weight, *scale; uint8_t codec; } HyScaled;

typedef struct HyLayer
{
	const float *attn_hc_fn, *attn_hc_base, *attn_hc_scale, *mlp_hc_fn, *mlp_hc_base, *mlp_hc_scale;
	const float *sinks, *index_k_norm, *index_k_bias, *index_k_val, *index_k_gate, *index_ape, *router_bias;
	const uint16_t *input_norm, *post_norm, *attn_post_norm, *mlp_post_norm, *q_norm, *kv_norm, *uk, *uv, *index_weights, *index_tok_norm, *router;
	const uint16_t *moe_down_proj, *moe_up_proj;
	const void *engram_table, *engram_table_scale;
	const uint64_t *engram_mult, *engram_primes, *engram_offsets;
	const uint16_t *engram_head_norms, *engram_kv_w, *engram_kv_b, *engram_norm_k, *engram_norm_q, *engram_pre_gamma, *engram_hc_scales;
	HyScaled q_a, q_b, kv_a, gate, out, index_q, index_k, ffn_gate_up, ffn_down, moe_w1, moe_w3, moe_w2, shared_gate_up, shared_down;
	uint32_t index_slot;
	uint8_t engram_table_codec;
} HyLayer;

typedef struct HyState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, shared_rows, expert_first, context_capacity, local_capacity, bitmap_words, indexing_units_max, collective_capacity, engram_pad_compressed;
	uint32_t engram_table_rows[4];
	uint64_t partial_stride;
	HyLayer layers[HY_MAX_LAYERS];
	const float *head_hc_fn, *head_hc_base, *head_hc_scale;
	const uint32_t *engram_lookup_table;
	uint16_t *streams, *normed, *partial, *q_resid, *q, *query, *kv, *gathered, *latent, *value, *gate, *index_q, *index_k;
	uint16_t *gate_up, *intermediate, *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gate_up, *shared_act, *shared_out;
	uint16_t *routed_in, *routed_latent, *engram_local, *engram_embed, *engram_kv;
	float *hc_post, *hc_partial, *send, *received, *index_weights, *index_scores, *router_logits, *route_weight, *packed_weight;
	uint32_t *index_bitmaps, *selected, *split_positions, *split_offsets, *gather_seq, *gather_offset, *gather_context;
	uint32_t *group_pos, *group_ctx, *recalled_groups, *engram_history, *row_lane, *row_ordinal;
	uint64_t *engram_ids;
	uint32_t *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView kv_views[HY_MAX_LAYERS], index_views[HY_MAX_INDEX_LAYERS];
} HyState;

typedef struct HyFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } HyFrame;

static inline CudaStageState *HyBase(HyState *s) { return (CudaStageState *)&s->pack; }
static inline const CudaStageState *HyBaseC(const HyState *s) { return (const CudaStageState *)&s->pack; }
static inline const HyConfig *HyCfg(const HyState *s) { return (const HyConfig *)HyBaseC(s)->spec->cfg; }
static inline LmWeightFormat HyToFormat(uint8_t c) { return c == HY_CODEC_BF16 ? LM_FMT_BF16 : (c == HY_CODEC_FP8_BLOCK128 ? LM_FMT_FP8 : LM_FMT_MXFP8); }

static inline LmScaleTensor HyScales(const HyScaled *w, uint32_t groups, uint32_t rows, uint32_t in_dim)
{
	if ( w->codec == HY_CODEC_FP8_BLOCK128 ) return LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, groups, rows, in_dim, 1u, HY_FP8_BLOCK);
	if ( w->codec == HY_CODEC_MXFP8 ) return LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_UE8M0, groups, rows, in_dim, 1u, HY_SCALE_GROUP);
	return LmScaleTensorNone();
}

static inline int32_t HySkinnyMulti(uint8_t codec, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *src, uint32_t rows,
	uint32_t in_dim, SparkGpuStream stream, uint32_t exact, uint32_t skip_part, const SparkStageRunnerStep *skip_step, uint32_t skip_max_ctx)
{
	return LmSkinnyDenseMultiC(HyToFormat(codec), targets, count, src, rows, in_dim, stream, exact, 0u, skip_part,
		skip_step != 0 ? skip_step->sequence_of_row : 0, skip_step != 0 ? skip_step->context_length : 0,
		skip_step != 0 ? skip_step->positions : 0, skip_max_ctx);
}

static inline int32_t HyDispatchMultiLinearMma(bool fp8_f32, const HyScaled *weights, uint16_t *const *dests, const uint32_t *dims, uint32_t count,
	const uint16_t *source, uint32_t rows, uint32_t K, SparkGpuStream stream)
{
	uint32_t n64 = 0u, n128 = 0u;
	for ( uint32_t t = 0u; t < count; ++t ) { n64 += (dims[t] + 63u) / 64u; n128 += (dims[t] + 127u) / 128u; }
	const bool use_128 = rows > 96u && n128 * ((rows + 127u) / 128u) >= 24u;
	const uint32_t tile_n = use_128 ? 128u : 64u;
	LmStreamMulti128Args args;
	memset(&args, 0, sizeof(args));
	args.cnt = count;
	for ( uint32_t t = 0u; t < count; ++t ) { args.w[t] = (const uint8_t *)weights[t].weight; args.sc[t] = weights[t].scale; args.out[t] = dests[t]; args.n[t] = dims[t]; args.tp[t + 1u] = args.tp[t] + (dims[t] + tile_n - 1u) / tile_n; }
	uint32_t tm = 64u, stg = 2u, id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_64x64 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_64x64;
	if ( use_128 ) { tm = 128u; id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_128x128 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_128x128; }
	else if ( rows <= 16u ) { tm = 16u; stg = 3u; id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_16x64 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_16x64; }
	else if ( rows <= 48u || n64 * ((rows + 63u) / 64u) < 48u ) { tm = 32u; stg = 3u; id = fp8_f32 ? (uint32_t)HY4SKL2_hy4_multi_linear_fp8_32x64 : (uint32_t)HY4SKL2_hy4_multi_linear_mxfp8_32x64; }
	const SparkGpuArg a[4] = { SparkGpuArgBuf(&args, 136u, 8u), SparkGpuArgP(source), SparkGpuArgU32(rows), SparkGpuArgU32(K) };
	const uint32_t sh = (use_128 && !fp8_f32) ? 101376u : stg * (tm * 256u + tile_n * 128u);
	return Hy4Skl2LaunchArgs(id, (rows + tm - 1u) / tm, args.tp[args.cnt], 1u, 256u, 1u, sh, stream, a, 4u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t HyLinear(const HyScaled *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim,
	uint32_t out_dim, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t skip_max_ctx)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= (w->codec == HY_CODEC_BF16 ? 4096u : 2048u))));
	const LmScaleTensor sc = HyScales(w, 1u, out_dim, in_dim);
	if ( !force_stream && skip_max_ctx != 0u && rows == 1u )
	{
		const LmSkinnyDenseTarget t = { w->weight, dst, 0, out_dim, out_dim, 0u, sc };
		const int32_t st = HySkinnyMulti(w->codec, &t, 1u, src, rows, in_dim, stream, exact, 0u, step, skip_max_ctx);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	if ( force_stream && w->codec == HY_CODEC_MXFP8 && in_dim >= 2048u && (in_dim % 128u) == 0u && out_dim >= 1536u && (out_dim & 1u) == 0u )
	{
		uint16_t *d1[1] = { dst };
		const uint32_t n1[1] = { out_dim };
		return HyDispatchMultiLinearMma(false, w, d1, n1, 1u, src, rows, in_dim, stream);
	}
	return LmLinearDispatchC(HyToFormat(w->codec), w->weight, sc, src, dst, 0, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline int32_t HyLinearPair(const HyScaled *a, const HyScaled *b, const uint16_t *src, uint16_t *da, uint16_t *db,
	uint32_t rows, uint32_t in_dim, uint32_t na, uint32_t nb, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	if ( !CudaStagePrefillUnified(step) && a->codec == b->codec && (rows <= (a->codec == HY_CODEC_BF16 ? 16u : 8u) || exact != 0u) )
	{
		const LmSkinnyDenseTarget t[2] = { { a->weight, da, 0, na, na, 0u, HyScales(a, 1u, na, in_dim) }, { b->weight, db, 0, nb, nb, 0u, HyScales(b, 1u, nb, in_dim) } };
		const int32_t st = HySkinnyMulti(a->codec, t, 2u, src, rows, in_dim, stream, exact, LM_SKINNY_MULTI_MAX, 0, 0u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	const int32_t st = HyLinear(a, src, da, rows, in_dim, na, step, stream, 0u);
	return st != LM_LAUNCH_OK ? st : HyLinear(b, src, db, rows, in_dim, nb, step, stream, 0u);
}

static inline int32_t HyDense16(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows,
	uint32_t in_dim, uint32_t out_dim, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t skip_max_ctx)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool force_stream = CudaStagePrefillUnified(step) || (exact == 0u && (rows > 16u || (rows > 8u && out_dim >= 4096u)));
	if ( !force_stream && skip_max_ctx != 0u && rows == 1u )
	{
		LmSkinnyArguments args;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)w; args.activation = src; args.output_bf16 = dst; args.output_f32 = dst_f32;
		args.scale = LmScaleTensorNone(); args.rows = rows; args.input_dimension = in_dim; args.output_dimension = out_dim;
		args.skip_sequence_of_row = step->sequence_of_row; args.skip_context_length = step->context_length;
		args.skip_row_position = step->positions; args.skip_max_context = skip_max_ctx;
		const int32_t st = LmSkinnyLaunchC(LM_FMT_BF16, &args, stream, exact, 0u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_dim, out_dim, force_stream, exact, step->multiprocessors, stream);
}

static inline int32_t HyExpertProjection(const HyConfig *g, const LmLocalExpertRoutes *routes, const HyScaled *w, const uint16_t *act,
	uint16_t *out, uint32_t down, uint32_t in_dim, uint32_t out_dim, uint32_t exact, SparkGpuStream stream, uint32_t force_stream)
{
	const LmWeightFormat fmt = HyToFormat(w->codec);
	const LmScaleTensor scale = HyScales(w, g->local_experts, out_dim, in_dim);
	if ( exact == 0u && (routes->rows >= 16u || force_stream != 0u) )
	{
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes->routes * g->local_experts + g->experts - 1u) / g->experts);
		const int32_t launch = LmStreamGemmGroupedC(fmt, w->weight, scale, act, out, routes->group_row_offset,
			down != 0u ? (const uint32_t *)0 : routes->route_source_token, routes->local_experts, expected_local, in_dim, out_dim, routes->multiprocessors, stream);
		if ( launch != LM_LAUNCH_ERR_SHAPE ) return launch;
	}
	return down != 0u ? LmLocalExpertsDownC(fmt, routes, w->weight, scale, act, out, in_dim, out_dim, stream, exact)
		: LmLocalExpertsUpC(fmt, routes, w->weight, scale, act, out, in_dim, out_dim, stream, exact);
}

static inline SparkStatus HyMergeChunked(HyState *state, SparkKvShard shard, const void *cands, uint64_t rank_stride, uint32_t keep,
	const SparkStageRunnerStep *step, const uint32_t *ctx_len, const uint32_t *row_pos, uint32_t top_k, uint32_t row_off, uint32_t row_cnt,
	uint32_t *dst_sel, SparkGpuStream stream)
{
	for ( uint32_t first = 0u; first < row_cnt; first += HY_SELECT_CHUNK )
	{
		const uint32_t count = row_cnt - first < HY_SELECT_CHUNK ? row_cnt - first : HY_SELECT_CHUNK;
		if ( LmIndexSelectMergeLaunchC((const uint8_t *)cands + (uint64_t)first * keep * LM_INDEX_SHARD_CANDIDATE_BYTES, rank_stride, shard, keep,
				step->sequence_of_row + row_off + first, ctx_len, row_pos + row_off + first, top_k, top_k, count,
				state->bitmap_words, state->index_bitmaps, dst_sel + (uint64_t)first * top_k, HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyProjectAttnIn(HyState *state, const HyLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t rank_heads, bool has_idx, bool host_dense)
{
	const HyConfig *g = HyCfg(state);
	const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u, slot = HySlot(g);
	const bool prefill = CudaStagePrefillUnified(step);
	bool gate_done = false, idx_k_done = false, q_kv_done = false, kv_done = false;
	if ( !prefill && (rows <= (layer->q_a.codec == HY_CODEC_BF16 ? 16u : 8u) || exact != 0u) && layer->q_a.codec == layer->kv_a.codec )
	{
		LmSkinnyDenseTarget t[4];
		uint32_t cnt = 0u;
		t[cnt++] = (LmSkinnyDenseTarget){ layer->q_a.weight, state->q_resid, 0, g->q_lora, g->q_lora, 0u, HyScales(&layer->q_a, 1u, g->q_lora, g->hidden) };
		t[cnt++] = (LmSkinnyDenseTarget){ layer->kv_a.weight, state->kv, 0, slot, slot, 0u, HyScales(&layer->kv_a, 1u, slot, g->hidden) };
		const bool add_gate = layer->gate.codec == layer->q_a.codec, add_ik = has_idx && layer->index_k.codec == layer->q_a.codec;
		if ( add_gate ) t[cnt++] = (LmSkinnyDenseTarget){ layer->gate.weight, state->gate, 0, rank_heads * g->value_dim, rank_heads * g->value_dim, 0u, HyScales(&layer->gate, 1u, rank_heads * g->value_dim, g->hidden) };
		if ( add_ik ) t[cnt++] = (LmSkinnyDenseTarget){ layer->index_k.weight, state->index_k, 0, g->index_dim, g->index_dim, 0u, HyScales(&layer->index_k, 1u, g->index_dim, g->hidden) };
		if ( HySkinnyMulti(layer->q_a.codec, t, cnt, state->normed, rows, g->hidden, stream, exact, LM_SKINNY_MULTI_MAX, 0, 0u) == LM_LAUNCH_OK )
			{ q_kv_done = kv_done = true; gate_done = add_gate; idx_k_done = add_ik; }
	}
	else if ( (prefill || (exact == 0u && rows > 8u)) && layer->q_a.codec != HY_CODEC_BF16 && layer->q_a.codec == layer->kv_a.codec && (g->hidden % 128u) == 0u )
	{
		HyScaled ws[4]; uint16_t *ds[4]; uint32_t ns[4], cnt = 0u;
		ws[cnt] = layer->q_a; ds[cnt] = state->q_resid; ns[cnt++] = g->q_lora;
		ws[cnt] = layer->kv_a; ds[cnt] = state->kv; ns[cnt++] = slot;
		const bool add_gate = layer->gate.codec == layer->q_a.codec, add_ik = has_idx && layer->index_k.codec == layer->q_a.codec;
		if ( add_gate ) { ws[cnt] = layer->gate; ds[cnt] = state->gate; ns[cnt++] = rank_heads * g->value_dim; }
		if ( add_ik ) { ws[cnt] = layer->index_k; ds[cnt] = state->index_k; ns[cnt++] = g->index_dim; }
		if ( HyDispatchMultiLinearMma(layer->q_a.codec == HY_CODEC_FP8_BLOCK128, ws, ds, ns, cnt, state->normed, rows, g->hidden, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		q_kv_done = kv_done = true; gate_done = add_gate; idx_k_done = add_ik;
	}
	else if ( !prefill && exact == 0u && rows <= 16u && has_idx && layer->kv_a.codec == layer->index_k.codec )
	{
		const LmSkinnyDenseTarget t[2] = {
			{ layer->kv_a.weight, state->kv, 0, slot, slot, 0u, HyScales(&layer->kv_a, 1u, slot, g->hidden) },
			{ layer->index_k.weight, state->index_k, 0, g->index_dim, g->index_dim, 0u, HyScales(&layer->index_k, 1u, g->index_dim, g->hidden) }
		};
		if ( HySkinnyMulti(layer->kv_a.codec, t, 2u, state->normed, rows, g->hidden, stream, 0u, LM_SKINNY_MULTI_MAX, 0, 0u) == LM_LAUNCH_OK )
			kv_done = idx_k_done = true;
	}
	if ( !q_kv_done && (kv_done
			? HyLinear(&layer->q_a, state->normed, state->q_resid, rows, g->hidden, g->q_lora, step, stream, 0u)
			: HyLinearPair(&layer->q_a, &layer->kv_a, state->normed, state->q_resid, state->kv, rows, g->hidden, g->q_lora, slot, step, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !gate_done && HyLinear(&layer->gate, state->normed, state->gate, rows, g->hidden, rank_heads * g->value_dim, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( has_idx && !idx_k_done && HyLinear(&layer->index_k, state->normed, state->index_k, rows, g->hidden, g->index_dim, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( has_idx && !host_dense )
	{
		if ( !prefill && (rows <= 64u || exact != 0u) )
		{
			if ( Hy4Skl2_glm52_index_head_skip_256(g->index_heads, (rows + 7u) / 8u, 1u, 0u, 1u, stream, layer->index_weights, state->normed, state->index_weights, step->sequence_of_row, step->context_length, step->positions, rows, g->hidden, g->index_heads, g->index_topk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( HyDense16(layer->index_weights, state->normed, 0, state->index_weights, rows, g->hidden, g->index_heads, step, stream, rows == 1u ? g->index_topk : 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyAttention(HyState *state, const HyFrame *frame, const HyLayer *layer, uint32_t index)
{
	const HyConfig *g = HyCfg(state);
	const CudaStageState *base = HyBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t rank_heads = HyLayerRankHeads(g, index), qk_dim = HyQkDim(g), slot = HySlot(g), idx_w = HyIndexWidth(g);
	const uint32_t kv_slot_b = HyKvSlotBytes(g), kv_page_b = kv_slot_b * g->page_slots, idx_slot_b = HyIndexSlotBytes(g);
	const bool prefill_unified = CudaStagePrefillUnified(step), has_idx = HyIndexerLayer(index), is_swa = HyLayerIsSwa(g, index);
	const bool is_compressed = g->index_kpool > 1u && has_idx;
	const bool host_dense = !is_swa && ((step->gather_context != 0u && step->gather_context <= g->index_topk) || (step->context != 0u && step->context <= g->index_topk)), run_idx = has_idx && !host_dense;
	const uint64_t unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * rank_heads * HyRecord(g) + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *view = &state->kv_views[index];
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > state->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = HyProjectAttnIn(state, layer, step, stream, rank_heads, has_idx, host_dense)) != SPARK_STATUS_OK ) return status;
	const float log2_theta = log2f(HyLayerRopeTheta(g, index)), qk_scale = (float)(1.0 / sqrt((double)qk_dim));
	if ( Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->q_resid, layer->q_norm, state->q_resid, g->q_lora, g->q_lora, g->epsilon) != SPARK_GPU_SUCCESS ||
		HyLinear(&layer->q_b, state->q_resid, state->q, rows, g->q_lora, rank_heads * qk_dim, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( run_idx )
	{
		if ( !prefill_unified && (rows <= 8u || exact != 0u) )
		{
			const uint32_t gx = (idx_w + 7u) / 8u, gy = (rows + 7u) / 8u;
			const SparkGpuError err = layer->index_q.codec == HY_CODEC_BF16
				? Hy4Skl2_g5n_index_q_exact_skip_128(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk)
				: (layer->index_q.codec == HY_CODEC_FP8_BLOCK128
					? Hy4Skl2_glm52_index_q_exact_skip_fp8_128(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk)
					: Hy4Skl2_hy4_index_q_exact_skip_mxfp8_128(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk));
			if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( !prefill_unified && exact == 0u && rows <= 64u )
		{
			const uint32_t gx = idx_w / 64u, gy = (rows + 15u) / 16u;
			const SparkGpuError err = layer->index_q.codec == HY_CODEC_BF16
				? Hy4Skl2_hy4_index_q_mma_skip_bf16_256(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk)
				: (layer->index_q.codec == HY_CODEC_FP8_BLOCK128
					? Hy4Skl2_hy4_index_q_mma_skip_fp8_256(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk)
					: Hy4Skl2_hy4_index_q_mma_skip_mxfp8_256(gx, gy, 1u, 0u, 1u, stream, layer->index_q.weight, layer->index_q.scale, state->q_resid, state->index_q, step->sequence_of_row, step->context_length, step->positions, rows, g->q_lora, idx_w, g->index_topk));
			if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( HyLinear(&layer->index_q, state->q_resid, state->index_q, rows, g->q_lora, idx_w, step, stream, 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( rows == 1u && !prefill_unified )
	{
		if ( Hy4Skl2_glm52_kv_b_key_rope_b1_32(g->latent / 16u, rank_heads, 1u, 0u, 1u, stream, state->q, layer->uk, step->positions, 0, state->query, g->nope, g->latent, qk_dim, 0u, 3u, log2_theta) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmPerHeadProjectChainLaunchC(g->nope, g->latent, qk_dim, 0u, slot, state->q, layer->uk, state->query, rank_heads, rows, stream, exact, prefill_unified ? 1u : 0u) != SPARK_GPU_SUCCESS ||
		(rank_heads == 4u
			? Hy4Skl2_glm52_prefill_extract_rope_256((rows + 1u) / 2u, 1u, 1u, 0u, 1u, stream, state->q, state->query, step->positions, 0, rows, qk_dim, g->nope, slot, g->latent, log2_theta, 6u)
			: Hy4Skl2_hy4_flash_extract_rope_32(rows, rank_heads, 1u, 0u, 1u, stream, state->q, state->query, step->positions, rows, rank_heads, qk_dim, g->nope, slot, g->latent, log2_theta)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t gather_ctx = step->gather_context != 0u && step->gather_context <= state->context_capacity ? step->gather_context : 0u;
	const uint32_t old_ctx = gather_ctx > rows ? gather_ctx - rows : 0u;
	const uint64_t comm_min = (uint64_t)degree * state->partial_stride * sizeof(float);
	const uint64_t cand_min = (((uint64_t)base->max_rows + degree - 1u) / degree) * degree * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t send_cap_bytes = comm_min > cand_min ? comm_min : cand_min;
	const uint32_t sparse_blocks = (rows + 3u) / 4u, union_cap = 4u * g->index_topk;
	const uint64_t union_entries = (uint64_t)sparse_blocks * union_cap;
	const uint64_t pos_bytes = ((union_entries * sizeof(uint32_t) + 127u) / 128u) * 128u, mask_bytes = ((union_entries + 127u) / 128u) * 128u;
	const bool union_fits = !is_swa && rank_heads == 4u && (pos_bytes + mask_bytes + (uint64_t)sparse_blocks * sizeof(uint32_t) <= send_cap_bytes);
	const uint32_t prior_ctx = (!host_dense && !union_fits) || is_swa || rank_heads != 4u ? gather_ctx : old_ctx;
	const uint32_t prior_local_keys = prior_ctx != 0u ? SparkKvShardGatherKeys(view->shard, prior_ctx) : 0u;
	const uint32_t kv_pack_units = prior_local_keys != 0u ? (uint32_t)(((uint64_t)prior_local_keys * kv_slot_b + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
	const uint32_t select_slice = (rows + degree - 1u) / degree;
	const uint32_t idx_keep = gather_ctx != 0u ? (SparkKvShardGatherKeys(view->shard, gather_ctx) < g->index_topk ? SparkKvShardGatherKeys(view->shard, gather_ctx) : g->index_topk) : 0u;
	const bool use_kv_gather = prefill_unified && gather_ctx >= rows && kv_pack_units <= state->indexing_units_max && (state->collective_capacity == 0u || kv_pack_units <= state->collective_capacity) &&
		kv_rank_stride <= send_cap_bytes && (host_dense || is_swa || (uint64_t)degree * select_slice * idx_keep * LM_INDEX_SHARD_CANDIDATE_BYTES <= send_cap_bytes);
	const uint32_t *store_pos = step->tree != 0u ? step->slots : step->positions;
	CudaStageRowState(base, index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( Hy4Skl2_hy4_kv_prep_store_256(rows, 1u, 1u, 0u, 1u, stream, state->kv, layer->kv_norm, step->positions, store_pos, step->sequence_of_row, view, (uint32_t)(use_kv_gather ? 1u : 0u), g->epsilon, log2_theta) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( is_compressed )
	{
		const LmKvShardView *tok_view = &state->index_views[layer->index_slot], *grp_view = &state->index_views[g->index_layers + layer->index_slot];
		if ( Hy4Skl2_hy4_flash_index_tok_store_128(host_dense ? rows : g->index_heads + 1u, host_dense ? 1u : rows, 1u, 0u, 1u, stream, state->index_q, state->index_k, layer->index_tok_norm, state->index_weights, step->positions, store_pos, step->sequence_of_row, step->context_length, tok_view, (uint32_t)(host_dense ? 1u : 0u), g->index_heads, g->index_topk, (float)(1.0 / sqrt((double)g->index_heads) / sqrt((double)g->index_dim)), g->epsilon, log2_theta) != SPARK_GPU_SUCCESS ||
			Hy4Skl2_hy4_flash_index_pool_group_128(rows, 1u, 1u, 0u, 1u, stream, layer->index_k_val, layer->index_k_gate, layer->index_ape, layer->index_k_norm, step->positions, store_pos, step->sequence_of_row, tok_view, grp_view, g->epsilon, log2_theta) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( has_idx && Hy4Skl2_hy4_index_prep_store_128(host_dense ? rows : g->index_heads + 1u, host_dense ? 1u : rows, 1u, 0u, 1u, stream, state->index_q, state->index_k, layer->index_k_norm, layer->index_k_bias, state->index_weights, step->positions, store_pos, step->sequence_of_row, step->context_length, &state->index_views[layer->index_slot], (uint32_t)(host_dense ? 1u : 0u), g->index_heads, g->index_topk, (float)(1.0 / sqrt((double)g->index_heads) / sqrt((double)g->index_dim)), g->index_norm_epsilon, log2_theta) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	const uint32_t sel_limit = is_swa ? g->sliding_window : g->index_topk;
	if ( is_swa && Hy4Skl2_hy4_flash_window_list_256(rows, 1u, 1u, 0u, 1u, stream, step->positions, state->selected, rows, g->sliding_window) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( use_kv_gather )
	{
		if ( run_idx )
		{
			const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
			const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, gather_ctx);
			const uint32_t group_recall = is_compressed ? (g->index_topk / g->index_kpool - 1u) : g->index_topk;
			const SparkKvShard sel_shard = is_compressed ? (SparkKvShard){ degree, base->tp_rank, 1u } : idx_view->shard;
			const uint32_t local_units = is_compressed ? (local_keys + g->index_kpool - 1u) / g->index_kpool : local_keys;
			const uint32_t score_stride = local_units > 0u && local_units <= state->local_capacity ? local_units : state->local_capacity;
			const uint32_t keep = score_stride < group_recall ? score_stride : group_recall;
			uint8_t *cand_local = (uint8_t *)state->received;
			const uint32_t *sel_ctx = is_compressed ? state->group_ctx : step->context_length, *sel_pos = is_compressed ? state->group_pos : step->positions;
			uint32_t *merge_dst = is_compressed ? state->recalled_groups : state->selected;
			if ( is_compressed )
			{
				const uint32_t bn = rows > base->slots ? rows : base->slots, gb = (score_stride + 7u) / 8u;
				if ( Hy4Skl2_hy4_flash_group_bounds_256((bn + 255u) / 256u, 1u, 1u, 0u, 1u, stream, step->positions, step->context_length, state->group_pos, state->group_ctx, rows, base->slots) != SPARK_GPU_SUCCESS ||
					Hy4Skl2_hy4_flash_index_score_groups_256(gb < 64u ? gb : 64u, rows, 1u, 0u, 1u, stream, state->index_q, state->index_weights, &state->index_views[g->index_layers + layer->index_slot], step->sequence_of_row, step->context_length, step->positions, rows, score_stride, score_stride, state->index_scores, 0, 0, g->index_topk) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( LmWeightedSparseScoreLaunchC(g->page_slots, idx_slot_b, g->index_heads, g->index_dim, 0u, 1u, 0, *idx_view, state->index_q, state->index_weights, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f, state->index_scores, stream, 0, 0, g->index_topk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( LmIndexSelectLocalLaunchC(sel_shard, state->index_scores, score_stride, step->sequence_of_row, sel_ctx, sel_pos, keep, group_recall, rows, cand_local, HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( degree > 1u )
			{
				const uint32_t padded_rows = select_slice * degree, own_first = base->tp_rank * select_slice;
				const uint32_t own_rows = own_first < rows ? (rows - own_first < select_slice ? rows - own_first : select_slice) : 0u;
				if ( padded_rows > rows && Hy4Skl2_g5n_pad_candidates_256((uint32_t)(((uint64_t)(padded_rows - rows) * keep + HY_THREADS - 1u) / HY_THREADS), 1u, 1u, 0u, 1u, stream, cand_local, rows, padded_rows, keep) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 2u * select_slice, 2u * keep, state->received, state->send)) != SPARK_STATUS_OK ) return status;
				if ( (status = HyMergeChunked(state, sel_shard, state->send, (uint64_t)select_slice * keep, keep, step, sel_ctx, sel_pos, group_recall, own_first, own_rows, state->split_positions, stream)) != SPARK_STATUS_OK ) return status;
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, select_slice, 2u * group_recall, state->split_positions, merge_dst)) != SPARK_STATUS_OK ) return status;
			}
			else if ( (status = HyMergeChunked(state, sel_shard, cand_local, (uint64_t)rows * keep, keep, step, sel_ctx, sel_pos, group_recall, 0u, rows, merge_dst, stream)) != SPARK_STATUS_OK ) return status;
			if ( is_compressed && Hy4Skl2_hy4_flash_expand_groups_256(rows, 1u, 1u, 0u, 1u, stream, state->recalled_groups, step->sequence_of_row, step->context_length, step->positions, state->selected, rows, group_recall, g->index_topk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		LmKvShardGatherAllView all_view;
		memset(&all_view, 0, sizeof(all_view));
		if ( prior_ctx != 0u )
		{
			if ( Hy4Skl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, step->sequence_of_row, prior_ctx, state->gather_seq, state->gather_offset, state->gather_context) != SPARK_GPU_SUCCESS ||
				LmKvShardGatherPackRangeLaunchC(*view, state->gather_seq, state->gather_offset, state->gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL, prior_local_keys, (uint8_t *)state->send, g->page_slots, kv_page_b, kv_slot_b, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, state->send, state->gathered)) != SPARK_STATUS_OK ) return status;
			if ( LmKvShardGatherAllViewInitC(&all_view, g->page_slots, 1u, view->pages, view->shard, (const uint8_t *)state->gathered, kv_rank_stride, state->gather_offset, state->gather_context) != 0 )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const float *rank_sinks = layer->sinks + (uint64_t)base->tp_rank * rank_heads;
		const uint32_t prefill_shared = LmPrefillAttnSharedBytesC(slot, LM_PREFILL_ATTN_QUERIES);
		if ( host_dense && rank_heads == 4u )
		{
			if ( Hy4Skl2_hy4_gather_prefill_dense_256((rows + 3u) / 4u, 1u, 1u, prefill_shared, 1u, stream, state->query, &all_view, state->kv, old_ctx, step->sequence_of_row, step->positions, rank_sinks, qk_scale, state->latent, rows, 0, 0, 0, 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( union_fits )
		{
			uint8_t *ubase = (uint8_t *)state->received;
			uint32_t *u_pos = (uint32_t *)ubase, *u_cnt = (uint32_t *)(ubase + pos_bytes + mask_bytes);
			uint8_t *u_mask = ubase + pos_bytes;
			if ( (has_idx && (Hy4Skl2_k3_fill_dense_selected_256(rows, 1u, 1u, 0u, 1u, stream, step->sequence_of_row, step->context_length, step->positions, state->selected, g->index_topk) != SPARK_GPU_SUCCESS ||
					LmPrefillSparseUnionLaunchC(4u, g->index_topk, sparse_blocks, state->selected, step->positions, rows, 0, union_cap, u_pos, u_mask, u_cnt, stream) != SPARK_GPU_SUCCESS)) ||
				Hy4Skl2_hy4_gather_prefill_sparse_256(sparse_blocks, 1u, 1u, prefill_shared, 1u, stream, state->query, &all_view, state->kv, old_ctx, step->sequence_of_row, step->positions, rank_sinks, qk_scale, state->latent, rows, u_pos, u_mask, u_cnt, union_cap) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( (!host_dense && Hy4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, all_view.shard.degree, all_view.shard.rank, all_view.shard.grain, state->selected, step->sequence_of_row, step->context_length, step->positions, sel_limit, state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS) ||
			LmLatentShardAttendHeadsLaunchC(g->page_slots, kv_page_b, kv_slot_b, g->latent, g->rope, LmKvShardGatherAllToAnyView(all_view), state->query, (uint64_t)rows * rank_heads * slot, rank_heads, rank_heads, step->sequence_of_row, step->context_length, step->positions, host_dense ? 0 : state->selected, sel_limit, sel_limit, qk_scale, state->send, (uint64_t)rows * rank_heads * HyRecord(g), rank_heads, 1u, rows, stream, host_dense ? 0 : state->split_positions, host_dense ? 0 : state->split_offsets, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
			LmLatentShardMergeLaunchC(g->latent, state->send, (uint64_t)rows * rank_heads * HyRecord(g), 1u, rank_heads, state->latent, rows, stream, rank_sinks) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		uint64_t query_stride = (uint64_t)rows * rank_heads * slot;
		if ( run_idx )
		{
			const LmKvShardView *idx_view = &state->index_views[layer->index_slot];
			const uint32_t ctx = step->gather_context != 0u && step->gather_context <= state->context_capacity ? step->gather_context : state->context_capacity;
			const uint32_t local_keys = SparkKvShardGatherKeys(idx_view->shard, ctx);
			const uint32_t group_recall = is_compressed ? (g->index_topk / g->index_kpool - 1u) : g->index_topk;
			const SparkKvShard sel_shard = is_compressed ? (SparkKvShard){ degree, base->tp_rank, 1u } : idx_view->shard;
			const uint32_t local_units = is_compressed ? (local_keys + g->index_kpool - 1u) / g->index_kpool : local_keys;
			const uint32_t score_stride = local_units > 0u && local_units <= state->local_capacity ? local_units : state->local_capacity;
			const uint32_t keep = score_stride < group_recall ? score_stride : group_recall;
			const uint64_t cand_offset = query_stride * sizeof(uint16_t);
			const uint32_t gather_units = (uint32_t)((cand_offset + (uint64_t)rows * keep * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
			const uint32_t *forks = step->tree != 0u ? step->fork_positions : 0, *offs = step->tree != 0u ? step->slot_offsets : 0;
			const uint32_t *sel_ctx = is_compressed ? state->group_ctx : step->context_length, *sel_pos = is_compressed ? state->group_pos : step->positions;
			uint32_t *merge_dst = is_compressed ? state->recalled_groups : state->selected;
			if ( is_compressed )
			{
				const uint32_t bn = rows > base->slots ? rows : base->slots, gb = (score_stride + 7u) / 8u;
				if ( Hy4Skl2_hy4_flash_group_bounds_256((bn + 255u) / 256u, 1u, 1u, 0u, 1u, stream, step->positions, step->context_length, state->group_pos, state->group_ctx, rows, base->slots) != SPARK_GPU_SUCCESS ||
					Hy4Skl2_hy4_flash_index_score_groups_256(gb < 64u ? gb : 64u, rows, 1u, 0u, 1u, stream, state->index_q, state->index_weights, &state->index_views[g->index_layers + layer->index_slot], step->sequence_of_row, step->context_length, step->positions, rows, score_stride, score_stride, state->index_scores, forks, offs, g->index_topk) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
			{
				const uint32_t raw_bx = rows <= 8u
					? (score_stride + LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS - 1u) / (LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS)
					: (score_stride + LM_INDEX_SCORE_TILE_POSITIONS - 1u) / LM_INDEX_SCORE_TILE_POSITIONS;
				const SparkGpuError score_err = rows <= 8u
					? Hy4Skl2_glm52_index_score_skip_h32_r1(raw_bx < 48u ? raw_bx : 48u, rows, 1u, 0u, 1u, stream, state->index_q, state->index_weights, idx_view, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f, state->index_scores, forks, offs, g->index_topk)
					: Hy4Skl2_glm52_index_score_skip_h32_r8(raw_bx < 48u ? raw_bx : 48u, (rows + LM_INDEX_SCORE_WARPS - 1u) / LM_INDEX_SCORE_WARPS, 1u, 0u, 1u, stream, state->index_q, state->index_weights, idx_view, step->sequence_of_row, step->context_length, step->positions, rows, score_stride, 1.0f, state->index_scores, forks, offs, g->index_topk);
				if ( score_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			if ( LmIndexSelectLocalLaunchC(sel_shard, state->index_scores, score_stride, step->sequence_of_row, sel_ctx, sel_pos, keep, group_recall, rows, (uint8_t *)state->query + cand_offset, HyBase(state)->kv_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, gather_units, 0u, state->query, state->gathered)) != SPARK_STATUS_OK ) return status;
			query_stride = (uint64_t)gather_units * g->hidden;
			if ( (status = HyMergeChunked(state, sel_shard, (const uint8_t *)state->gathered + cand_offset, (uint64_t)gather_units * (unit_bytes / LM_INDEX_SHARD_CANDIDATE_BYTES), keep, step, sel_ctx, sel_pos, group_recall, 0u, rows, merge_dst, stream)) != SPARK_STATUS_OK ) return status;
			if ( is_compressed && Hy4Skl2_hy4_flash_expand_groups_256(rows, 1u, 1u, 0u, 1u, stream, state->recalled_groups, step->sequence_of_row, step->context_length, step->positions, state->selected, rows, group_recall, g->index_topk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( Hy4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, view->shard.degree, view->shard.rank, view->shard.grain, state->selected, step->sequence_of_row, step->context_length, step->positions, g->index_topk, state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( is_swa && Hy4Skl2_hy4_split_selected_256(rows, 1u, 1u, 0u, 1u, stream, view->shard.degree, view->shard.rank, view->shard.grain, state->selected, step->sequence_of_row, step->context_length, step->positions, g->sliding_window, state->split_positions, state->split_offsets) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, rank_heads * slot, state->query, state->gathered)) != SPARK_STATUS_OK ) return status;
		}
		if ( LmLatentShardAttendHeadsLaunchC(g->page_slots, kv_page_b, kv_slot_b, g->latent, g->rope, LmKvShardToAnyView(*view), state->gathered, query_stride, rank_heads, rank_heads * degree, step->sequence_of_row, step->context_length, step->positions, host_dense ? 0 : state->selected, sel_limit, sel_limit, qk_scale, state->send, partial_stride, rank_heads, 1u, rows, stream, host_dense ? 0 : state->split_positions, host_dense ? 0 : state->split_offsets, 4u, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->send, state->received)) != SPARK_STATUS_OK ) return status;
		if ( LmLatentShardMergeLaunchC(g->latent, state->received, partial_stride, degree, rank_heads, state->latent, rows, stream, layer->sinks + (uint64_t)base->tp_rank * rank_heads) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkGpuError uv_err = SPARK_GPU_SUCCESS;
	if ( rows == 1u && !prefill_unified )
		uv_err = Hy4Skl2_glm52_kv_b_value_b1_gate_32(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, g->latent, g->value_dim, g->value_dim, 0u, 2u);
	else if ( !prefill_unified && rows <= LM_PROJECT_CHAIN_ROWS )
		uv_err = rows == 2u ? Hy4Skl2_glm52_kv_b_value_chain_r2(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u)
			: (rows <= 4u ? Hy4Skl2_glm52_kv_b_value_chain_r4(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u)
			: Hy4Skl2_glm52_kv_b_value_chain_r8(g->value_dim / 16u, rank_heads, 1u, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u));
	else if ( exact == 0u )
		uv_err = Hy4Skl2_glm52_kv_b_value_mma_gate_128(g->value_dim / LM_PROJECT_MMA_OUTPUTS, rank_heads, (rows + LM_PROJECT_MMA_ROWS - 1u) / LM_PROJECT_MMA_ROWS, 0u, 1u, stream, state->latent, layer->uv, state->gate, state->value, rank_heads, rows, g->latent, g->value_dim, g->value_dim, 0u, 2u);
	else
	{
		if ( LmPerHeadProjectChainLaunchC(g->latent, g->value_dim, g->latent, 0u, g->value_dim, state->latent, layer->uv, state->value, rank_heads, rows, stream, exact, prefill_unified ? 1u : 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		uv_err = Hy4Skl2_ling_output_gate_256(rows, 1u, 1u, 0u, 1u, stream, state->value, state->gate, rank_heads * g->value_dim);
	}
	if ( uv_err != SPARK_GPU_SUCCESS || HyLinear(&layer->out, state->value, state->partial, rows, rank_heads * g->value_dim, g->hidden, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyDense(HyState *state, const HyFrame *frame, const HyLayer *layer)
{
	const HyConfig *g = HyCfg(state);
	if ( HyLinear(&layer->ffn_gate_up, state->normed, state->gate_up, frame->step->rows, g->hidden, 2u * state->ffn_rows, frame->step, frame->stream, 0u) != LM_LAUNCH_OK ||
		Hy4Skl2_ling_silu_mul_limit_256(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, state->gate_up, state->intermediate, state->ffn_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS ||
		HyLinear(&layer->ffn_down, state->intermediate, state->partial, frame->step->rows, state->ffn_rows, g->hidden, frame->step, frame->stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyDispatchFusedMoePair(const HyConfig *g, bool fp8_f32, const HyState *state, const HyLayer *layer, const uint16_t *normed,
	uint32_t expected_local, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t moe_h = HyMoeHidden(g);
	const uint32_t mean = (expected_local + g->local_experts - 1u) / g->local_experts;
	const uint32_t idx = mean > 40u ? 3u : (mean > 24u ? 2u : (mean > 10u ? 1u : 0u));
	static const uint32_t kTm[4] = { 16u, 32u, 64u, 96u }, kSt1[4] = { 2u, 2u, 3u, 2u }, kSt2[4] = { 2u, 2u, 3u, 3u }, kTn2[4] = { 128u, 128u, 128u, 64u };
	static const uint32_t kId1[2][4] = {
		{ HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m16, HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m32, HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m64, HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m96 },
		{ HY4SKL2_hy4_moe_mma_w1w3_fp8_m16, HY4SKL2_hy4_moe_mma_w1w3_fp8_m32, HY4SKL2_hy4_moe_mma_w1w3_fp8_m64, HY4SKL2_hy4_moe_mma_w1w3_fp8_m96 }
	};
	static const uint32_t kId2[2][4] = {
		{ HY4SKL2_hy4_moe_mma_w2_mxfp8_m16, HY4SKL2_hy4_moe_mma_w2_mxfp8_m32, HY4SKL2_hy4_moe_mma_w2_mxfp8_m64, HY4SKL2_hy4_moe_mma_w2_mxfp8_m96 },
		{ HY4SKL2_hy4_moe_mma_w2_fp8_m16, HY4SKL2_hy4_moe_mma_w2_fp8_m32, HY4SKL2_hy4_moe_mma_w2_fp8_m64, HY4SKL2_hy4_moe_mma_w2_fp8_m96 }
	};
	const uint32_t tm = kTm[idx], tn2 = kTn2[idx], extra = (g->local_experts + 1u) * (uint32_t)sizeof(uint32_t);
	const uint32_t sh1 = kSt1[idx] * (tm * 256u + 16384u) + extra, sh2 = kSt2[idx] * (tm * 256u + tn2 * 128u) + extra;
	uint32_t b1 = CudaStagePersistentBlocks(sms, sh1), b2 = CudaStagePersistentBlocks(sms, sh2);
	const uint64_t tb1 = ((uint64_t)expected_local / tm + g->local_experts) * (g->moe_inter / 64u), tb2 = ((uint64_t)expected_local / tm + g->local_experts) * (moe_h / tn2);
	if ( tb1 < b1 ) b1 = (uint32_t)tb1;
	if ( tb2 < b2 ) b2 = (uint32_t)tb2;
	const SparkGpuArg a1[13] = {
		SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w1.scale), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(layer->moe_w3.scale),
		SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->expert_act), SparkGpuArgU32(g->local_experts), SparkGpuArgU32(moe_h), SparkGpuArgU32(g->moe_inter), SparkGpuArgF32(g->swiglu_limit)
	};
	const SparkGpuArg a2[8] = {
		SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(layer->moe_w2.scale), SparkGpuArgP(state->expert_act),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(g->local_experts), SparkGpuArgU32(g->moe_inter), SparkGpuArgU32(moe_h)
	};
	if ( Hy4Skl2LaunchArgs(kId1[fp8_f32 ? 1u : 0u][idx], b1, 1u, 1u, 256u, 1u, sh1, stream, a1, 13u) != SPARK_GPU_SUCCESS ||
		Hy4Skl2LaunchArgs(kId2[fp8_f32 ? 1u : 0u][idx], b2, 1u, 1u, 256u, 1u, sh2, stream, a2, 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HySharedFfn(HyState *state, const HyLayer *layer, const uint16_t *normed, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const HyConfig *g = HyCfg(state);
	const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
	if ( !CudaStagePrefillUnified(step) && (rows <= 8u || exact != 0u) )
	{
		const uint32_t blocks = (state->shared_rows + 1u) / 2u;
		const SparkGpuError err = layer->shared_gate_up.codec == HY_CODEC_BF16
			? Hy4Skl2_hy4_shared_gate_up_silu_bf16_64(blocks, 1u, 1u, 0u, 1u, stream, layer->shared_gate_up.weight, normed, state->shared_act, g->hidden, state->shared_rows, rows)
			: (layer->shared_gate_up.codec == HY_CODEC_FP8_BLOCK128
				? Hy4Skl2_hy4_shared_gate_up_silu_fp8_64(blocks, 1u, 1u, 0u, 1u, stream, layer->shared_gate_up.weight, layer->shared_gate_up.scale, normed, state->shared_act, g->hidden, state->shared_rows, rows)
				: Hy4Skl2_hy4_shared_gate_up_silu_mxfp8_64(blocks, 1u, 1u, 0u, 1u, stream, layer->shared_gate_up.weight, layer->shared_gate_up.scale, normed, state->shared_act, g->hidden, state->shared_rows, rows));
		if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( HyLinear(&layer->shared_gate_up, normed, state->shared_gate_up, rows, g->hidden, 2u * state->shared_rows, step, stream, 0u) != LM_LAUNCH_OK ||
		Hy4Skl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, state->shared_gate_up, state->shared_act, state->shared_rows, 0u, INFINITY) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( HyLinear(&layer->shared_down, state->shared_act, state->shared_out, rows, state->shared_rows, g->hidden, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyExperts(HyState *state, const HyFrame *frame, const HyLayer *layer)
{
	const HyConfig *g = HyCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, routes = rows * g->top_k, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t moe_h = HyMoeHidden(g);
	const bool latent_moe = g->moe_hidden != 0u;
	const uint16_t *normed = state->normed, *moe_in = normed;
	if ( HyDense16(layer->router, normed, 0, state->router_logits, rows, g->hidden, g->experts, step, stream, 0u) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, g->top_k, g->local_experts + 1u);
	const uint32_t n_up = (g->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N, n_down = (moe_h + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( g->top_k > 8u )
	{
		if ( Hy4Skl2_hy4_flash_sigmoid_topk16_32(rows, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, g->top_k, state->expert_first, g->local_experts, g->route_scale, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
			Hy4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, g->top_k, g->local_experts + 1u, state->group_row_offset, state->route_packed_row, state->route_source_token, state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( routes <= 32u )
	{
		if ( Hy4Skl2_hy4_sigmoid_route_small_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, state->expert_first, g->local_experts, g->route_scale, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( Hy4Skl2_ling_group_topk_256((rows + (HY_THREADS / LM_WARP_LANES) - 1u) / (HY_THREADS / LM_WARP_LANES), 1u, 1u, 0u, 1u, stream, state->router_logits, layer->router_bias, rows, g->experts, 1u, 1u, state->expert_first, g->local_experts, g->route_scale, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
		Hy4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, g->top_k, g->local_experts + 1u, state->group_row_offset, state->route_packed_row, state->route_source_token, state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( HySharedFfn(state, layer, normed, step, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( latent_moe )
	{
		if ( HyDense16(layer->moe_down_proj, normed, state->routed_in, 0, rows, g->hidden, moe_h, step, stream, 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		moe_in = state->routed_in;
	}
	const uint32_t force_stream = CudaStagePrefillUnified(step) ? 1u : 0u, sms = step->multiprocessors != 0u ? step->multiprocessors : 48u;
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * g->local_experts + g->experts - 1u) / g->experts);
	const bool uniform_quant = layer->moe_w1.codec != HY_CODEC_BF16 && layer->moe_w1.codec == layer->moe_w3.codec && layer->moe_w1.codec == layer->moe_w2.codec;
	if ( force_stream == 0u && (exact != 0u || rows <= 8u) && uniform_quant )
	{
		const uint32_t pblk = sms * 4u, dn_lanes = (g->moe_inter / 16u) >= 32u ? 32u : 16u, dn_cols = (128u / dn_lanes) * 4u;
		const bool fp8_f32 = layer->moe_w1.codec == HY_CODEC_FP8_BLOCK128;
		const SparkGpuError w13_err = fp8_f32
			? Hy4Skl2_hy4_moe_fast_w1w3_fp8_128(pblk, 1u, 1u, 0u, 1u, stream, layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale, moe_in, state->packed_weight, state->route_source_token, state->group_row_offset, state->expert_act, g->local_experts, moe_h, g->moe_inter, rows, g->swiglu_limit)
			: Hy4Skl2_hy4_moe_fast_w1w3_mxfp8_128(pblk, 1u, 1u, 0u, 1u, stream, layer->moe_w1.weight, layer->moe_w1.scale, layer->moe_w3.weight, layer->moe_w3.scale, moe_in, state->packed_weight, state->route_source_token, state->group_row_offset, state->expert_act, g->local_experts, moe_h, g->moe_inter, rows, g->swiglu_limit);
		if ( w13_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( rows == 1u && !latent_moe )
		{
			const uint32_t gx = (moe_h + dn_cols - 1u) / dn_cols;
			const SparkGpuError ferr = dn_lanes == 32u
				? (fp8_f32 ? Hy4Skl2_hy4_moe_small_w2_finalize_fp8_l32_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, moe_h)
					: Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l32_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, moe_h))
				: (fp8_f32 ? Hy4Skl2_hy4_moe_small_w2_finalize_fp8_l16_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, moe_h)
					: Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l16_128(gx, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->route_packed_row, state->route_expert, state->shared_out, state->partial, g->top_k, g->local_experts, g->moe_inter, moe_h));
			return ferr == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
		}
		const SparkGpuError w2_err = dn_lanes == 32u
			? (fp8_f32 ? Hy4Skl2_hy4_moe_fast_w2_fp8_l32_128(pblk, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, moe_h)
				: Hy4Skl2_hy4_moe_fast_w2_mxfp8_l32_128(pblk, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, moe_h))
			: (fp8_f32 ? Hy4Skl2_hy4_moe_fast_w2_fp8_l16_128(pblk, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, moe_h)
				: Hy4Skl2_hy4_moe_fast_w2_mxfp8_l16_128(pblk, 1u, 1u, 0u, 1u, stream, layer->moe_w2.weight, layer->moe_w2.scale, state->expert_act, state->group_row_offset, state->expert_out, g->local_experts, g->moe_inter, moe_h));
		if ( w2_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( exact == 0u && (force_stream != 0u || rows > 8u) && uniform_quant )
	{
		const SparkStatus st = HyDispatchFusedMoePair(g, layer->moe_w1.codec == HY_CODEC_FP8_BLOCK128, state, layer, moe_in, expected_local, sms, stream);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	else
	{
		const LmLocalExpertRoutes er = { state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down, rows, routes, g->top_k, g->local_experts, step->multiprocessors };
		if ( HyExpertProjection(g, &er, &layer->moe_w1, moe_in, state->expert_gate, 0u, moe_h, g->moe_inter, exact, stream, force_stream) != LM_LAUNCH_OK ||
			HyExpertProjection(g, &er, &layer->moe_w3, moe_in, state->expert_up, 0u, moe_h, g->moe_inter, exact, stream, force_stream) != LM_LAUNCH_OK ||
			Hy4Skl2_ling_silu_clamp_packed_256(LmVecBlocksC(g->moe_inter, HY_THREADS), routes, 1u, 0u, 1u, stream, state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, g->local_experts, state->expert_act, g->moe_inter, 6u, g->swiglu_limit) != SPARK_GPU_SUCCESS ||
			HyExpertProjection(g, &er, &layer->moe_w2, state->expert_act, state->expert_out, 1u, g->moe_inter, moe_h, exact, stream, force_stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( latent_moe )
	{
		if ( Hy4Skl2_g4_moe_local_finalize_256(LmVecBlocksC(moe_h, HY_THREADS), rows, 1u, 0u, 1u, stream, state->expert_out, state->route_packed_row, state->route_expert, state->routed_latent, state->routed_latent, g->top_k, g->local_experts, moe_h, 0u) != SPARK_GPU_SUCCESS ||
			HyDense16(layer->moe_up_proj, state->routed_latent, state->partial, 0, rows, moe_h, g->hidden, step, stream, 0u) != LM_LAUNCH_OK ||
			Hy4Skl2_hy4_flash_add_bf16_256((rows * g->hidden + HY_THREADS - 1u) / HY_THREADS, 1u, 1u, 0u, 1u, stream, state->partial, state->shared_out, rows * g->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	return Hy4Skl2_ling_moe_local_finalize_256(LmVecBlocksC(g->hidden, HY_THREADS), rows, 1u, 0u, 1u, stream, state->expert_out, state->route_packed_row, state->route_expert, 0, state->shared_out, state->partial, g->top_k, g->local_experts, g->hidden, 0u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus HyEngram(HyState *state, const HyFrame *frame, const HyLayer *layer)
{
	const HyConfig *g = HyCfg(state);
	const CudaStageState *base = HyBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, total_heads = HyEngramTotalHeads(g), local_heads = HyEngramLocalHeads(g);
	const uint32_t head_dim = g->engram_head_dim, local_cols = local_heads * head_dim, width = HyEngramWidth(g);
	const uint32_t head_first = base->tp_rank * local_heads;
	if ( !step->token_ids ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkGpuError herr = step->tree != 0u
		? Hy4Skl2_d41_tree_ngram_hash_64((rows + 63u) / 64u, 1u, 1u, 0u, 1u, stream, step->token_ids, state->engram_lookup_table, step->positions, step->parent_rows, step->recurrent_index, state->engram_history, 4u, layer->engram_mult, layer->engram_primes, layer->engram_offsets, state->engram_ids, rows, 2u, g->engram_heads_per_order, state->engram_pad_compressed)
		: Hy4Skl2_ngram_hash_64((rows + 63u) / 64u, 1u, 1u, 0u, 1u, stream, step->token_ids, state->engram_lookup_table, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, state->engram_history, 4u, layer->engram_mult, layer->engram_primes, layer->engram_offsets, state->engram_ids, rows, 2u, g->engram_heads_per_order, state->engram_pad_compressed, 0xFFFFFFFFu, 99u);
	if ( herr != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkGpuError gerr = layer->engram_table_codec == HY_CODEC_FP8_BLOCK128
		? Hy4Skl2_hy4_flash_engram_gather_norm_fp8_128(rows, local_heads, 1u, 0u, 1u, stream, state->engram_ids, layer->engram_table, layer->engram_table_scale, layer->engram_head_norms, state->engram_local, head_first, local_heads, total_heads, head_dim)
		: Hy4Skl2_hy4_flash_engram_gather_norm_bf16_128(rows, local_heads, 1u, 0u, 1u, stream, state->engram_ids, layer->engram_table, layer->engram_head_norms, state->engram_local, head_first, local_heads, total_heads, head_dim);
	if ( gerr != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint16_t *embed_src = state->engram_local;
	if ( base->tp_degree > 1u )
	{
		const uint32_t units = (uint32_t)(((uint64_t)rows * local_cols + g->hidden - 1u) / g->hidden);
		SparkStatus st = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, units, 0u, state->engram_local, state->gathered);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( Hy4Skl2_hy4_flash_engram_unpack_256(rows, base->tp_degree, 1u, 0u, 1u, stream, state->gathered, state->engram_embed, rows, base->tp_degree, local_cols, (uint64_t)units * g->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		embed_src = state->engram_embed;
	}
	if ( HyDense16(layer->engram_kv_w, embed_src, state->engram_kv, 0, rows, width, (g->streams + 1u) * g->hidden, step, stream, 0u) != LM_LAUNCH_OK ||
		Hy4Skl2_hy4_flash_engram_gate_add_256(rows, 1u, 1u, 0u, 1u, stream, state->streams, state->engram_kv, layer->engram_kv_b, layer->engram_norm_k, layer->engram_norm_q, layer->engram_pre_gamma, layer->engram_hc_scales, step->token_ids, rows, g->hidden, g->streams, g->engram_pad_id) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyHyperStep(HyState *state, const HyFrame *frame, const HyLayer *layer, HyHyperPart part, bool has_post)
{
	const HyConfig *g = HyCfg(state);
	const bool ffn = part == HY_FFN_PART;
	const uint32_t rows = frame->step->rows;
	const float *fn = ffn ? layer->mlp_hc_fn : layer->attn_hc_fn, *hc_scale = ffn ? layer->mlp_hc_scale : layer->attn_hc_scale, *hc_base = ffn ? layer->mlp_hc_base : layer->attn_hc_base;
	const uint16_t *norm_w = ffn ? layer->post_norm : layer->input_norm;
	if ( g->streams == 4u && (g->hidden % (HY_THREADS * 8u)) == 0u && rows > 512u )
	{
		const uint32_t hc_smem = g->streams * g->hidden * (uint32_t)sizeof(uint16_t);
		const SparkGpuError err = has_post
			? Hy4Skl2_hy4_hc_fused_single_pass_p1(rows, 1u, 1u, hc_smem, 1u, frame->stream, state->streams, state->hc_post, state->partial, fn, hc_base, hc_scale, state->hc_post, norm_w, state->normed, g->hidden, g->epsilon, g->hc_epsilon, g->hc_magnitude)
			: Hy4Skl2_hy4_hc_fused_single_pass_p0(rows, 1u, 1u, hc_smem, 1u, frame->stream, state->streams, fn, hc_base, hc_scale, state->hc_post, norm_w, state->normed, g->hidden, g->epsilon, g->hc_epsilon, g->hc_magnitude);
		return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	float *hc_buf = rows <= LM_HC_MIX_SPLIT_ROWS ? state->hc_partial : (float *)state->expert_out;
	const SparkGpuError dot_err = rows <= 16u
		? (has_post ? Hy4Skl2_hy4_hc_post_dot_small_p1(rows, 16u, 1u, 0u, 1u, frame->stream, state->streams, state->hc_post, state->partial, fn, hc_buf, g->hidden)
			: Hy4Skl2_hy4_hc_post_dot_small_p0(rows, 16u, 1u, 0u, 1u, frame->stream, state->streams, fn, hc_buf, g->hidden))
		: (has_post ? Hy4Skl2_hy4_hc_post_dot_tile_p1((rows + 7u) / 8u, 16u, 1u, 0u, 1u, frame->stream, state->streams, state->hc_post, state->partial, fn, hc_buf, g->hidden, rows)
			: Hy4Skl2_hy4_hc_post_dot_tile_p0((rows + 7u) / 8u, 16u, 1u, 0u, 1u, frame->stream, state->streams, fn, hc_buf, g->hidden, rows));
	if ( dot_err != SPARK_GPU_SUCCESS ||
		Hy4Skl2_hy4_hc_mix_norm_256(rows, 1u, 1u, 0u, 1u, frame->stream, state->streams, hc_buf, hc_base, hc_scale, state->hc_post, norm_w, state->normed, g->hidden, g->epsilon, g->hc_epsilon, g->hc_magnitude) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	HyState *state = (HyState *)model;
	HyFrame *frame = (HyFrame *)frame_void;
	const CudaStageState *base = HyBaseC(state);
	const HyConfig *g = HyCfg(state);
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences > base->slots ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	frame->step = step; frame->stream = (SparkGpuStream)queue;
	if ( Hy4Skl2_hy4_hc_expand_256(LmVecBlocksC(g->hidden, HY_THREADS), step->rows, 1u, 0u, 1u, frame->stream, step->hidden_bf16, state->streams, g->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( g->engram_layers != 0u && step->tree == 0u )
	{
		if ( Hy4Skl2_ngram_row_lanes_256(step->sequences, 1u, 1u, 0u, 1u, frame->stream, step->sequence_row_begin, step->sequence_row_indices, state->row_lane, state->row_ordinal) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( HyEngramSlot(g, 0u) >= 0 )
	{
		status = HyEngram(state, frame, &state->layers[0]);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return HyHyperStep(state, frame, &state->layers[0], HY_ATTENTION_PART, false);
}

static inline SparkStatus HyStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	HyState *state = (HyState *)model;
	const HyFrame *frame = (const HyFrame *)frame_void;
	const HyConfig *g = HyCfg(state);
	const HyLayer *layer = &state->layers[index];
	SparkStatus status = SPARK_STATUS_OK;
	(void)queue;
	if ( index > 0u && HyEngramSlot(g, index) >= 0 )
	{
		status = HyEngram(state, frame, layer);
		if ( status == SPARK_STATUS_OK ) status = HyHyperStep(state, frame, layer, HY_ATTENTION_PART, false);
	}
	if ( status == SPARK_STATUS_OK ) status = HyAttention(state, frame, layer, index);
	if ( status == SPARK_STATUS_OK ) status = CudaStageAllReduceSum(HyBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK && g->sandwich_norm != 0u &&
		Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, state->partial, layer->attn_post_norm, state->partial, g->hidden, g->hidden, g->epsilon) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	if ( status == SPARK_STATUS_OK ) status = HyHyperStep(state, frame, layer, HY_FFN_PART, true);
	if ( status == SPARK_STATUS_OK ) status = index < g->dense_layers ? HyDense(state, frame, layer) : HyExperts(state, frame, layer);
	if ( status == SPARK_STATUS_OK ) status = CudaStageAllReduceSum(HyBaseC(state), frame->stream, state->partial, frame->step->rows);
	if ( status == SPARK_STATUS_OK && g->sandwich_norm != 0u &&
		Hy4Skl2_bf16_rmsnorm_pdl_bf16x8(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, state->partial, layer->mlp_post_norm, state->partial, g->hidden, g->hidden, g->epsilon) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	if ( status == SPARK_STATUS_OK )
	{
		if ( index + 1u < g->layers && HyEngramSlot(g, index + 1u) < 0 )
			status = HyHyperStep(state, frame, &state->layers[index + 1u], HY_ATTENTION_PART, true);
		else if ( Hy4Skl2_hy4_hc_post_256(LmVecBlocksC(g->hidden, HY_THREADS), frame->step->rows, 1u, 0u, 1u, frame->stream, state->streams, state->partial, state->hc_post, g->hidden) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status == SPARK_STATUS_OK ) status = CudaStageLaunched();
	if ( status == SPARK_STATUS_OK ) CudaStageLayerDone(HyBaseC(state), index);
	return status;
}

static inline SparkStatus HyStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	HyState *state = (HyState *)model;
	const HyFrame *frame = (const HyFrame *)frame_void;
	const HyConfig *g = HyCfg(state);
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( g->engram_layers != 0u && frame->step->commit != 0u )
	{
		if ( Hy4Skl2_ngram_history_64((frame->step->sequences + 63u) / 64u, 1u, 1u, 0u, 1u, frame->stream, frame->step->token_ids, state->engram_lookup_table, frame->step->sequence_row_begin, frame->step->sequence_row_indices, frame->step->recurrent_index, state->engram_history, 4u, frame->step->sequences, 2u, 1u, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmHcMixC(g->streams, g->streams, g->hidden, state->streams, state->head_hc_fn, state->head_hc_scale, state->head_hc_base, state->hc_partial, 0, frame->step->hidden_bf16, frame->step->rows, g->epsilon, g->hc_epsilon, 0.0f, frame->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(HyStep, HyStepBegin, HyStepLayer, HyStepEnd, HyFrame, HyCfg((const HyState *)model)->layers)

static inline SparkStatus HyKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	SparkStatus st = CudaStageKeepMoveTwoViewsC(g->page_slots, HyKvSlotBytes(g), state->kv_views, g->layers, HySlot(g),
		HyIndexSlotBytes(g), state->index_views, HyIndexKvLayers(g), g->index_dim, HyBaseC(state), step, kept, stream_void, true);
	if ( st == SPARK_STATUS_OK && g->engram_layers != 0u )
	{
		if ( Hy4Skl2_ngram_history_64((step->sequences + 63u) / 64u, 1u, 1u, 0u, 1u, (SparkGpuStream)stream_void, step->token_ids, state->engram_lookup_table, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, state->engram_history, 4u, step->sequences, 2u, 1u, kept) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return st;
}

static inline uint64_t HyPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	HyState *state = (HyState *)model;
	CudaStageState *st = HyBase(state);
	const HyConfig *g = HyCfg(state);
	const uint64_t rows = st->max_rows, routes = rows * g->top_k, groups = g->local_experts + 2u, b2 = sizeof(uint16_t);
	const uint64_t unit_bytes = (uint64_t)g->hidden * b2, width = rows * unit_bytes, chunk = rows < HY_SELECT_CHUNK ? rows : HY_SELECT_CHUNK;
	const uint64_t select_rows = ((rows + st->tp_degree - 1u) / st->tp_degree) * st->tp_degree;
	const uint64_t comm_min = (uint64_t)st->tp_degree * state->partial_stride * sizeof(float), cand_min = select_rows * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	const uint64_t comm_bytes = comm_min > cand_min ? comm_min : cand_min;
	const uint32_t rh = HyMaxRankHeads(g), moe_h = HyMoeHidden(g);
	const uint64_t engram_units = g->engram_layers != 0u ? (rows * HyEngramLocalHeads(g) * g->engram_head_dim + g->hidden - 1u) / g->hidden : 0u;
	const CudaStageSlice plan[] = {
		{ (void **)&state->streams, rows * HyResidual(g) * b2 }, { (void **)&state->hc_post, rows * g->streams * sizeof(float) },
		{ (void **)&state->hc_partial, LmHcMixPartialBytes(rows, 2u * g->streams) }, { (void **)&state->normed, width }, { (void **)&state->partial, width },
		{ (void **)&state->q_resid, rows * g->q_lora * b2 }, { (void **)&state->q, rows * rh * HyQkDim(g) * b2 },
		{ (void **)&state->query, (uint64_t)state->indexing_units_max * unit_bytes }, { (void **)&state->kv, rows * HySlot(g) * b2 },
		{ (void **)&state->gathered, (uint64_t)st->tp_degree * state->indexing_units_max * unit_bytes }, { (void **)&state->send, comm_bytes }, { (void **)&state->received, comm_bytes },
		{ (void **)&state->latent, rows * rh * g->latent * b2 }, { (void **)&state->value, rows * rh * g->value_dim * b2 }, { (void **)&state->gate, rows * rh * g->value_dim * b2 },
		{ (void **)&state->index_q, rows * HyIndexWidth(g) * b2 }, { (void **)&state->index_k, rows * g->index_dim * b2 },
		{ (void **)&state->index_weights, rows * g->index_heads * sizeof(float) }, { (void **)&state->index_scores, rows * state->local_capacity * sizeof(float) },
		{ (void **)&state->index_bitmaps, chunk * 2u * state->bitmap_words * sizeof(uint32_t) }, { (void **)&state->selected, select_rows * g->index_topk * sizeof(uint32_t) },
		{ (void **)&state->split_positions, select_rows * g->index_topk * sizeof(uint32_t) }, { (void **)&state->split_offsets, rows * (st->tp_degree + 1u) * sizeof(uint32_t) },
		{ (void **)&state->gather_seq, sizeof(uint32_t) }, { (void **)&state->gather_offset, (uint64_t)st->slots * sizeof(uint32_t) }, { (void **)&state->gather_context, (uint64_t)st->slots * sizeof(uint32_t) },
		{ (void **)&state->group_pos, g->index_kpool > 1u ? rows * sizeof(uint32_t) : 0u },
		{ (void **)&state->group_ctx, g->index_kpool > 1u ? (uint64_t)st->slots * sizeof(uint32_t) : 0u },
		{ (void **)&state->recalled_groups, g->index_kpool > 1u ? select_rows * (g->index_topk / g->index_kpool) * sizeof(uint32_t) : 0u },
		{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * b2 }, { (void **)&state->intermediate, rows * state->ffn_rows * b2 },
		{ (void **)&state->router_logits, rows * g->experts * sizeof(float) }, { (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) }, { (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) }, { (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) }, { (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) }, { (void **)&state->packed_weight, routes * sizeof(float) },
		{ (void **)&state->expert_gate, routes * g->moe_inter * b2 }, { (void **)&state->expert_up, routes * g->moe_inter * b2 },
		{ (void **)&state->expert_act, routes * g->moe_inter * b2 }, { (void **)&state->expert_out, routes * moe_h * b2 },
		{ (void **)&state->routed_in, g->moe_hidden != 0u ? rows * moe_h * b2 : 0u }, { (void **)&state->routed_latent, g->moe_hidden != 0u ? rows * moe_h * b2 : 0u },
		{ (void **)&state->shared_gate_up, rows * 2u * state->shared_rows * b2 }, { (void **)&state->shared_act, rows * state->shared_rows * b2 }, { (void **)&state->shared_out, width },
		{ (void **)&state->engram_local, engram_units * unit_bytes },
		{ (void **)&state->engram_embed, g->engram_layers != 0u ? rows * HyEngramWidth(g) * b2 : 0u },
		{ (void **)&state->engram_kv, g->engram_layers != 0u ? rows * (g->streams + 1u) * g->hidden * b2 : 0u },
		{ (void **)&state->engram_ids, g->engram_layers != 0u ? rows * HyEngramTotalHeads(g) * sizeof(uint64_t) : 0u },
		{ (void **)&state->row_lane, g->engram_layers != 0u ? rows * sizeof(uint32_t) : 0u },
		{ (void **)&state->row_ordinal, g->engram_layers != 0u ? rows * sizeof(uint32_t) : 0u },
		{ (void **)&state->engram_history, (g->engram_layers != 0u && lane == 0u) ? (uint64_t)st->slots * 4u * sizeof(uint32_t) : 0u },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus HyShapeFn(void *model)
{
	HyState *state = (HyState *)model;
	const CudaStageState *st = HyBaseC(state);
	const HyConfig *g = HyCfg(state);
	const uint64_t unit_bytes = (uint64_t)g->hidden * sizeof(uint16_t);
	state->local_capacity = ((state->context_capacity + st->tp_degree - 1u) / st->tp_degree + 63u) / 64u * 64u;
	state->context_capacity = (state->context_capacity + 63u) / 64u * 64u;
	if ( state->local_capacity < g->index_topk ) state->local_capacity = g->index_topk;
	if ( state->context_capacity < g->index_topk ) state->context_capacity = g->index_topk;
	state->bitmap_words = LmIndexSelectBitmapWords(state->context_capacity);
	state->indexing_units_max = (uint32_t)(((uint64_t)st->max_rows * HyMaxRankHeads(g) * HySlot(g) * sizeof(uint16_t) + (uint64_t)st->max_rows * g->index_topk * LM_INDEX_SHARD_CANDIDATE_BYTES + unit_bytes - 1u) / unit_bytes);
	if ( g->engram_layers != 0u )
	{
		const uint32_t eu = (uint32_t)(((uint64_t)st->max_rows * HyEngramLocalHeads(g) * g->engram_head_dim + g->hidden - 1u) / g->hidden);
		if ( eu > state->indexing_units_max ) state->indexing_units_max = eu;
	}
	state->partial_stride = CudaStageRecordStride(st->max_rows, (uint64_t)HyMaxRankHeads(g) * HyRecord(g), g->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t HyAccepts(const SparkStageRunnerConfiguration *conf) { return conf->kv_pages_per_sequence != 0u ? 1u : 0u; }
static inline SparkStatus HyPrepare(void *model, const SparkStageRunnerConfiguration *conf)
{
	HyState *s = (HyState *)model;
	s->context_capacity = conf->kv_pages_per_sequence * HyCfg(s)->page_slots;
	s->collective_capacity = conf->device_collective != 0 ? conf->device_collective->max_active_sequence_count : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyConfigCheck(void *model, const SparkStageRunnerConfiguration *conf)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	if ( conf == 0 || conf->tp_degree == 0u || conf->tp_rank >= conf->tp_degree || (g->vocab % conf->tp_degree) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = conf->tp_rank * g->local_experts;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", conf->tp_degree }, { "tp_rank", conf->tp_rank }, { "hidden", g->hidden }, { "layers", g->layers },
		{ "vocab_rows", g->vocab / conf->tp_degree }, { "experts", g->experts }, { "local_experts", g->local_experts },
		{ "expert_first", expected_first }, { "top_k", g->top_k }
	};
	const CudaStagePackValue widths[] = { { "ffn_rows", &state->ffn_rows }, { "shared_rows", &state->shared_rows } };
	SparkStatus status = CUDA_STAGE_PACK_EXPECT(g->tag, &state->pack.pack, checks);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( CUDA_STAGE_PACK_VALUES(&state->pack.pack, widths) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( state->ffn_rows % 32u != 0u || state->shared_rows % 32u != 0u ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if ( g->engram_layers != 0u )
	{
		const CudaStagePackValue evals[] = {
			{ "engram_pad_compressed", &state->engram_pad_compressed },
			{ "engram_table_rows_0", &state->engram_table_rows[0] }, { "engram_table_rows_1", &state->engram_table_rows[1] },
			{ "engram_table_rows_2", &state->engram_table_rows[2] }, { "engram_table_rows_3", &state->engram_table_rows[3] }
		};
		if ( CUDA_STAGE_PACK_VALUES(&state->pack.pack, evals) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	state->expert_first = expected_first;
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyHead(void *model, SparkStageRunnerModelGeometry *geometry)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	geometry->tree_verify = 1u; geometry->sparse_context_threshold = g->index_topk;
	if ( g->index_kpool > 1u ) geometry->tree_slot_grain = g->tp_degree * g->index_kpool;
	return CudaStageHeadCheckC(g->tag, &state->pack.pack, HyBaseC(state)->tp_degree, g->vocab, g->hidden, geometry, false, false, true);
}

static inline SparkStatus HyGlobalTensors(void *model, CudaStageTensors *t)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	CudaStageTensorsAdd(t, "head_hc_fn", "f32", (uint64_t)g->streams * HyResidual(g) * sizeof(float), (const void **)&state->head_hc_fn, 0u);
	CudaStageTensorsAdd(t, "head_hc_base", "f32", (uint64_t)g->streams * sizeof(float), (const void **)&state->head_hc_base, 0u);
	CudaStageTensorsAdd(t, "head_hc_scale", "f32", (uint64_t)sizeof(float), (const void **)&state->head_hc_scale, 0u);
	if ( g->engram_layers != 0u )
		CudaStageTensorsAdd(t, "engram_lookup_table", "u32", (uint64_t)g->vocab * sizeof(uint32_t), (const void **)&state->engram_lookup_table, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyAddScaled(HyState *state, CudaStageTensors *t, uint32_t index, const char *name, HyScaled *field, uint64_t rows, uint32_t cols)
{
	const HyConfig *g = HyCfg(state);
	char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(full_name, sizeof(full_name), "layers.%u.%s", index, name);
	if ( SparkNamedPackEntryLoad(&state->pack.pack, full_name, &entry) == SPARK_STATUS_OK )
	{
		if ( strcmp(entry.kind, "bf16") == 0 )
		{
			field->codec = HY_CODEC_BF16; field->scale = 0;
			CudaStageTensorsAdd(t, name, "bf16", rows * cols * sizeof(uint16_t), &field->weight, 0u);
			return SPARK_STATUS_OK;
		}
		if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
		{
			field->codec = HY_CODEC_FP8_BLOCK128;
			return CudaStageTensorsAddFp8BlockChecked(t, g->tag, index, name, rows, cols, HY_FP8_BLOCK, &field->weight, &field->scale);
		}
	}
	if ( cols % HY_SCALE_GROUP != 0u )
	{
		fprintf(stderr, "%s: layer %u %s has %u columns, not whole %u-column scale groups\n", g->tag, index, name, cols, HY_SCALE_GROUP);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	field->codec = HY_CODEC_MXFP8;
	CudaStageTensorsAdd(t, name, "fp8", rows * cols, &field->weight, 0u);
	CudaStageTensorsAddScaled(t, name, "_scale", "u8", rows * (cols / HY_SCALE_GROUP), &field->scale, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyLayerTensors(void *model, uint32_t index, CudaStageTensors *t)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	HyLayer *layer = &state->layers[index];
	const uint32_t heads = HyLayerHeads(g, index), rh = HyLayerRankHeads(g, index), qk = HyQkDim(g), sl = HySlot(g), res = HyResidual(g), moe_h = HyMoeHidden(g);
	const int32_t eslot = HyEngramSlot(g, index);
	SparkStatus status = SPARK_STATUS_OK;
	CudaStageTensorsAdd(t, "attn_hc_fn", "f32", (uint64_t)2u * g->streams * res * sizeof(float), (const void **)&layer->attn_hc_fn, 0u);
	CudaStageTensorsAdd(t, "attn_hc_base", "f32", (uint64_t)2u * g->streams * sizeof(float), (const void **)&layer->attn_hc_base, 0u);
	CudaStageTensorsAdd(t, "attn_hc_scale", "f32", 2u * sizeof(float), (const void **)&layer->attn_hc_scale, 0u);
	CudaStageTensorsAdd(t, "mlp_hc_fn", "f32", (uint64_t)2u * g->streams * res * sizeof(float), (const void **)&layer->mlp_hc_fn, 0u);
	CudaStageTensorsAdd(t, "mlp_hc_base", "f32", (uint64_t)2u * g->streams * sizeof(float), (const void **)&layer->mlp_hc_base, 0u);
	CudaStageTensorsAdd(t, "mlp_hc_scale", "f32", 2u * sizeof(float), (const void **)&layer->mlp_hc_scale, 0u);
	CudaStageTensorsAdd(t, "input_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->post_norm, 0u);
	if ( g->sandwich_norm != 0u )
	{
		CudaStageTensorsAdd(t, "attn_post_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->attn_post_norm, 0u);
		CudaStageTensorsAdd(t, "mlp_post_norm", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->mlp_post_norm, 0u);
	}
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "q_a", &layer->q_a, g->q_lora, g->hidden);
	CudaStageTensorsAdd(t, "q_norm", "bf16", (uint64_t)g->q_lora * sizeof(uint16_t), (const void **)&layer->q_norm, 0u);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "q_b", &layer->q_b, (uint64_t)rh * qk, g->q_lora);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "kv_a", &layer->kv_a, sl, g->hidden);
	CudaStageTensorsAdd(t, "kv_norm", "bf16", (uint64_t)g->latent * sizeof(uint16_t), (const void **)&layer->kv_norm, 0u);
	CudaStageTensorsAdd(t, "uk", "bf16", (uint64_t)rh * g->latent * g->nope * sizeof(uint16_t), (const void **)&layer->uk, 0u);
	CudaStageTensorsAdd(t, "uv", "bf16", (uint64_t)rh * g->value_dim * g->latent * sizeof(uint16_t), (const void **)&layer->uv, 0u);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "gate", &layer->gate, (uint64_t)rh * g->value_dim, g->hidden);
	if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "out", &layer->out, g->hidden, rh * g->value_dim);
	CudaStageTensorsAdd(t, "sinks", "f32", (uint64_t)heads * sizeof(float), (const void **)&layer->sinks, 0u);
	if ( HyIndexerLayer(index) )
	{
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "index_q", &layer->index_q, HyIndexWidth(g), g->q_lora);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "index_k", &layer->index_k, g->index_dim, g->hidden);
		CudaStageTensorsAdd(t, "index_k_norm", "f32", (uint64_t)g->index_dim * sizeof(float), (const void **)&layer->index_k_norm, 0u);
		if ( g->index_kpool > 1u )
		{
			CudaStageTensorsAdd(t, "index_tok_norm", "bf16", (uint64_t)g->index_dim * sizeof(uint16_t), (const void **)&layer->index_tok_norm, 0u);
			CudaStageTensorsAdd(t, "index_k_val", "f32", (uint64_t)g->index_dim * g->index_dim * sizeof(float), (const void **)&layer->index_k_val, 0u);
			CudaStageTensorsAdd(t, "index_k_gate", "f32", (uint64_t)g->index_dim * g->index_dim * sizeof(float), (const void **)&layer->index_k_gate, 0u);
			CudaStageTensorsAdd(t, "index_ape", "f32", (uint64_t)g->index_kpool * g->index_dim * sizeof(float), (const void **)&layer->index_ape, 0u);
		}
		else CudaStageTensorsAdd(t, "index_k_bias", "f32", (uint64_t)g->index_dim * sizeof(float), (const void **)&layer->index_k_bias, 0u);
		CudaStageTensorsAdd(t, "index_weights", "bf16", (uint64_t)g->index_heads * g->hidden * sizeof(uint16_t), (const void **)&layer->index_weights, 0u);
	}
	if ( index < g->dense_layers )
	{
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "ffn_gate_up", &layer->ffn_gate_up, 2u * (uint64_t)state->ffn_rows, g->hidden);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "ffn_down", &layer->ffn_down, g->hidden, state->ffn_rows);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)g->experts * g->hidden * sizeof(uint16_t), (const void **)&layer->router, 0u);
		CudaStageTensorsAdd(t, "router_bias", "f32", (uint64_t)g->experts * sizeof(float), (const void **)&layer->router_bias, 0u);
		if ( g->moe_hidden != 0u )
		{
			CudaStageTensorsAdd(t, "moe_down_proj", "bf16", (uint64_t)moe_h * g->hidden * sizeof(uint16_t), (const void **)&layer->moe_down_proj, 0u);
			CudaStageTensorsAdd(t, "moe_up_proj", "bf16", (uint64_t)g->hidden * moe_h * sizeof(uint16_t), (const void **)&layer->moe_up_proj, 0u);
		}
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "moe_w1", &layer->moe_w1, (uint64_t)g->local_experts * g->moe_inter, moe_h);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "moe_w3", &layer->moe_w3, (uint64_t)g->local_experts * g->moe_inter, moe_h);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "moe_w2", &layer->moe_w2, (uint64_t)g->local_experts * moe_h, g->moe_inter);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "shared_gate_up", &layer->shared_gate_up, 2u * (uint64_t)state->shared_rows, g->hidden);
		if ( status == SPARK_STATUS_OK ) status = HyAddScaled(state, t, index, "shared_down", &layer->shared_down, g->hidden, state->shared_rows);
	}
	if ( eslot >= 0 )
	{
		const uint64_t erows = state->engram_table_rows[eslot];
		const uint32_t total_h = HyEngramTotalHeads(g), loc_h = HyEngramLocalHeads(g), ew = HyEngramWidth(g);
		char ename[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry eentry;
		snprintf(ename, sizeof(ename), "layers.%u.engram_table", index);
		if ( SparkNamedPackEntryLoad(&state->pack.pack, ename, &eentry) == SPARK_STATUS_OK && strcmp(eentry.kind, "bf16") == 0 )
		{
			layer->engram_table_codec = HY_CODEC_BF16; layer->engram_table_scale = 0;
			CudaStageTensorsAdd(t, "engram_table", "bf16", erows * g->engram_head_dim * sizeof(uint16_t), &layer->engram_table, 0u);
		}
		else
		{
			layer->engram_table_codec = HY_CODEC_FP8_BLOCK128;
			CudaStageTensorsAdd(t, "engram_table", "fp8", erows * g->engram_head_dim, &layer->engram_table, 0u);
			CudaStageTensorsAdd(t, "engram_table_scale", "f32", erows * sizeof(float), &layer->engram_table_scale, 0u);
		}
		CudaStageTensorsAdd(t, "engram_mult", "i64", 3u * sizeof(uint64_t), (const void **)&layer->engram_mult, 0u);
		CudaStageTensorsAdd(t, "engram_primes", "i64", (uint64_t)total_h * sizeof(uint64_t), (const void **)&layer->engram_primes, 0u);
		CudaStageTensorsAdd(t, "engram_offsets", "i64", (uint64_t)total_h * sizeof(uint64_t), (const void **)&layer->engram_offsets, 0u);
		CudaStageTensorsAdd(t, "engram_head_norms", "bf16", (uint64_t)loc_h * g->engram_head_dim * sizeof(uint16_t), (const void **)&layer->engram_head_norms, 0u);
		CudaStageTensorsAdd(t, "engram_kv_w", "bf16", (uint64_t)(g->streams + 1u) * g->hidden * ew * sizeof(uint16_t), (const void **)&layer->engram_kv_w, 0u);
		CudaStageTensorsAdd(t, "engram_kv_b", "bf16", (uint64_t)(g->streams + 1u) * g->hidden * sizeof(uint16_t), (const void **)&layer->engram_kv_b, 0u);
		CudaStageTensorsAdd(t, "engram_norm_k", "bf16", (uint64_t)g->streams * g->hidden * sizeof(uint16_t), (const void **)&layer->engram_norm_k, 0u);
		CudaStageTensorsAdd(t, "engram_norm_q", "bf16", (uint64_t)g->streams * g->hidden * sizeof(uint16_t), (const void **)&layer->engram_norm_q, 0u);
		CudaStageTensorsAdd(t, "engram_pre_gamma", "bf16", (uint64_t)g->hidden * sizeof(uint16_t), (const void **)&layer->engram_pre_gamma, 0u);
		CudaStageTensorsAdd(t, "engram_hc_scales", "bf16", (uint64_t)g->streams * g->hidden * sizeof(uint16_t), (const void **)&layer->engram_hc_scales, 0u);
	}
	return status;
}

static inline SparkStatus HyArrange(void *model)
{
	HyState *state = (HyState *)model;
	const HyConfig *g = HyCfg(state);
	uint32_t indexers = 0u;
	for ( uint32_t i = 0u; i < g->layers; ++i )
		state->layers[i].index_slot = HyIndexerLayer(i) ? indexers++ : (indexers == 0u ? 0u : indexers - 1u);
	if ( indexers != g->index_layers || !HyIndexerLayer(0u) )
	{
		fprintf(stderr, "%s: %u indexer layers, the model has %u and the first layer must run one\n", g->tag, indexers, g->index_layers);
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
	const HyState *state = (const HyState *)model;
	if ( HyCfg(state)->engram_layers == 0u ) return 0u;
	parts[0] = (CudaStageRecurrent){ (uint8_t *)state->engram_history, 4u * sizeof(uint32_t), 1u };
	return 1u;
}

static inline uint32_t HyReportFields(const void *model, CudaStageReportField *fields)
{
	const HyState *state = (const HyState *)model;
	const CudaStageState *st = HyBaseC(state);
	const CudaStageReportField report[] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows }, { "ffn_rows", state->ffn_rows },
		{ "shared_rows", state->shared_rows }, { "expert_first", state->expert_first }, { "context", state->context_capacity }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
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
	const uint32_t kv_s = HyKvSlotBytes(cfg), idx_s = HyIndexSlotBytes(cfg);
	kv[0] = (CudaStageKvViewDesc){ 0u, cfg->layers, 0u, cfg->page_slots, kv_s * cfg->page_slots, kv_s, 0u, offsetof(HyState, kv_views), 0 };
	kv[1] = (CudaStageKvViewDesc){ 1u, HyIndexKvLayers(cfg), 0u, cfg->page_slots, idx_s * cfg->page_slots, idx_s, 0u, offsetof(HyState, index_views), cfg->index_kpool > 1u ? HyIndexShardOf : 0 };
	*spec = (SparkGpuStageSpec){
		cfg->tag, cfg->report_tag, cfg, cfg->tp_degree, cfg->hidden, cfg->vocab, cfg->layers, cfg->epsilon,
		HY_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(HyState), SPARK_STATUS_UNSUPPORTED, kv, 2u,
		HyAccepts, HyPrepare, HyConfigCheck, HyShapeFn, HyPlan, HyHead, HyGlobalTensors, HyLayerTensors, 0, 0,
		HyArrange, 0, 0, cfg->engram_layers != 0u ? HyRecurrentParts : 0, HyReportFields, 0, 0, HyLaneSharedCopy, 0, 0
	};
}
