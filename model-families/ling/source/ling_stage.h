#pragma once

#include <math.h>
#include <assert.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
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
#include "inference/kernels/gqa_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/topk_group.h"
#include "inference/kernels/weight_codec.h"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_ling_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_ling_embedded.h"

#define LG_THREADS 256u
#define LG_FP8_BLOCK 128u
#define LG_PREFILL_MAX_SEQS 64u
#define LG_MAX_LAYERS 96u
#define LG_MAX_ATTN_LAYERS 24u

typedef float (*LingLayerLimitFn)(uint32_t layer);

typedef struct LingConfig
{
	uint32_t tp_degree, hidden, layers, vocab, period, phase, dense_layers;
	uint32_t kda_heads, kda_dim, kda_rank, conv, mla_heads, nope, rope, value_dim, latent, q_lora;
	uint32_t gqa_heads, gqa_kv_heads, gqa_head_dim, experts, local_experts, top_k, groups, topk_groups;
	uint32_t moe_inter, shared_rows, verify_rows, page_slots, attention;
	uint32_t norm_round_first, kda_doubled_beta, kda_conv_rounded_sum, kda_norm_round_once, ffn_silu_rounded, expert_weight_after_down;
	float kda_lower_bound, rope_theta, route_scale, norm_epsilon;
	LingLayerLimitFn routed_limit, shared_limit;
	const char *tag, *name, *report_tag;
} LingConfig;

static inline bool LingIsGqa(const LingConfig *c) { return c->attention == LING_ATTENTION_GQA; }
static inline bool LingIsAttnLayer(const LingConfig *c, uint32_t index) { return (index % c->period) == c->phase; }
static inline uint32_t LingAttnLayers(const LingConfig *c) { return c->layers / c->period; }
static inline uint32_t LingKdaLayers(const LingConfig *c) { return c->layers - LingAttnLayers(c); }
static inline uint32_t LingKdaRankHeads(const LingConfig *c) { return c->kda_heads / c->tp_degree; }
static inline uint32_t LingKdaWidth(const LingConfig *c) { return LingKdaRankHeads(c) * c->kda_dim; }
static inline uint32_t LingKdaChannels(const LingConfig *c) { return 3u * LingKdaWidth(c); }
static inline uint32_t LingMlaRankHeads(const LingConfig *c) { return c->mla_heads / c->tp_degree; }
static inline uint32_t LingQkDim(const LingConfig *c) { return c->nope + c->rope; }
static inline uint32_t LingGqaWidth(const LingConfig *c) { return c->gqa_heads * c->gqa_head_dim; }
static inline uint32_t LingGqaKvWidth(const LingConfig *c) { return c->gqa_kv_heads * c->gqa_head_dim; }
static inline uint32_t LingGqaFused(const LingConfig *c) { return LingGqaWidth(c) + 2u * LingGqaKvWidth(c); }
static inline uint32_t LingGqaRankFused(const LingConfig *c) { return LingGqaFused(c) / c->tp_degree; }
static inline uint32_t LingGqaRankWidth(const LingConfig *c) { return LingGqaWidth(c) / c->tp_degree; }
static inline uint32_t LingSlot(const LingConfig *c) { return LingIsGqa(c) ? 2u * LingGqaKvWidth(c) : c->latent + c->rope; }
static inline uint32_t LingRecord(const LingConfig *c) { return LM_LATENT_SHARD_RECORD_FLOATS(c->latent); }
static inline uint32_t LingKvSlotBytes(const LingConfig *c) { return LingSlot(c) * 2u; }

typedef struct LingGqaPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[LG_PREFILL_MAX_SEQS], row_begin[LG_PREFILL_MAX_SEQS], row_len[LG_PREFILL_MAX_SEQS], old_ctx[LG_PREFILL_MAX_SEQS];
	uint32_t prior_off[LG_PREFILL_MAX_SEQS], peer_off[LG_PREFILL_MAX_SEQS], peer_keys[LG_PREFILL_MAX_SEQS], ctx_off[LG_PREFILL_MAX_SEQS];
} LingGqaPrefillSeqPlan;

typedef struct LingMultiDensePlan
{
	uint32_t count, tile_prefix[4];
	const uint16_t *weight[3];
	uint16_t *out_bf16[3];
	float *out_f32[3];
	uint32_t out_dim[3];
} LingMultiDensePlan;

static_assert(sizeof(LingMultiDensePlan) == 112u && alignof(LingMultiDensePlan) == 8u &&
	offsetof(LingMultiDensePlan, weight) == 24u && offsetof(LingMultiDensePlan, out_bf16) == 48u &&
	offsetof(LingMultiDensePlan, out_f32) == 72u && offsetof(LingMultiDensePlan, out_dim) == 96u,
	"LingMultiDensePlan matches skl2 blob[112, 8] ABI");

typedef struct LingWeight { const void *weight; const void *scale; uint32_t codec; } LingWeight;

typedef struct LingLayer
{
	const float *input_norm, *post_norm, *kda_a_log, *kda_dt_bias, *mla_q_norm, *mla_kv_norm, *expert_bias;
	LingWeight kda_qkv, kda_f_a, kda_f, kda_g_a, kda_g, kda_out, mla_q, mla_q_a, mla_q_b, mla_kv_a, mla_out;
	LingWeight ffn_gate_up, ffn_down, moe_w1, moe_w3, moe_w2;
	const uint16_t *kda_beta, *kda_conv, *kda_norm, *mla_uk, *mla_uv, *mla_gate, *gqa_qkv, *gqa_gate, *gqa_out;
	const uint16_t *router, *shared_gate_up, *shared_down;
	uint32_t recurrent_index, kv_index;
} LingLayer;

typedef struct LingState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, expert_first;
	uint64_t partial_stride, kda_state_bytes, kda_window_bytes;
	LingLayer layers[LG_MAX_LAYERS];
	uint16_t *normed, *partial, *qkv, *kda_low_f, *kda_low_g, *decay_logit, *kda_gate, *beta, *query, *key, *value;
	uint16_t *kda_mixed, *replay_qkv, *mla_q_resid, *mla_q, *mla_latent_query, *mla_query, *mla_kv, *mla_gathered;
	uint16_t *mla_latent, *mla_value, *mla_gate, *gqa_local, *gqa_gathered, *gqa_full, *gqa_query, *gqa_slot, *gqa_gate, *gqa_merged;
	uint16_t *gate_up, *intermediate, *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gate_up, *shared_act, *shared_out, *kda_window;
	float *retention, *write_gate, *replay_retention, *replay_write_gate, *kda_snapshots, *attn_send, *attn_received;
	float *router_logits, *route_weight, *packed_weight;
	uint32_t *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down, *active_experts;
	uint32_t *gather_seq, *gather_offset, *gather_prior_ctx, *gather_total_ctx;
	uint8_t *kda_state;
	LmKvShardView kv_views[LG_MAX_ATTN_LAYERS];
} LingState;

typedef struct LingFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } LingFrame;

static inline CudaStageState *LingBase(LingState *s) { return &s->pack.base; }
static inline const CudaStageState *LingBaseC(const LingState *s) { return &s->pack.base; }
static inline const LingConfig *LingCfg(const LingState *s) { return (const LingConfig *)s->pack.base.spec->cfg; }

static inline SparkStatus LingLaunchStagedGateOut(const uint16_t *primary, const uint16_t *gate, const uint16_t *norm_w,
	const void *out_w, const void *out_s, uint16_t *output, uint32_t rows, uint32_t k_dim, uint32_t n_dim, uint32_t mode, float eps, SparkGpuStream stream)
{
	const bool is_fp8 = out_s != 0;
	const uint32_t lanes = is_fp8 ? ((k_dim >> 4u) >= 32u ? 32u : 16u) : 32u;
	uint32_t id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r1, rg = 1u, cpg = 2u;
	if ( is_fp8 )
	{
		rg = rows == 1u ? 1u : 4u;
		id = lanes == 16u ? (rg == 1u ? (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l16_r1 : (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l16_r4)
			: (rg == 1u ? (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l32_r1 : (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l32_r4);
	}
	else if ( rows > 4u ) { rg = 8u; cpg = 1u; id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r8; }
	else if ( rows > 1u ) { rg = 4u; id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r4; }
	const uint32_t cols = (LG_THREADS / lanes) * cpg;
	const SparkGpuArg a[11] = {
		SparkGpuArgP(primary), SparkGpuArgP(gate), SparkGpuArgP(norm_w), SparkGpuArgP(out_w), SparkGpuArgP(out_s), SparkGpuArgP(output),
		SparkGpuArgU32(rows), SparkGpuArgU32(k_dim), SparkGpuArgU32(n_dim), SparkGpuArgU32(mode), SparkGpuArgF32(eps)
	};
	return LingSkl2LaunchArgs(id, (n_dim + cols - 1u) / cols, (rows + rg - 1u) / rg, 1u, LG_THREADS, 1u, 0u, stream, a, 11u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline LmScaleTensor LingScaleOf(LingWeight w, uint32_t groups, uint32_t rows, uint32_t in_dim)
{
	return LmWeightCodecScaleTensorC(w.codec, w.scale, groups, rows, in_dim);
}

static inline int32_t LingLinearBf16Ex(const LingConfig *c, const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool pw = CudaStagePrefillWave(step);
	if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE ) LmWeightPrefetchNote(stream, w, (uint64_t)out_dim * in_dim * sizeof(uint16_t));
	if ( exact == 0u && (pw || rows > LM_SKINNY_ROWS_WIDE) && out_dim <= 8u && !dst_f32 && in_dim == c->hidden )
		return LingSkl2_ling_small_n_proj_128(rows, 1u, 1u, 0u, 1u, stream, w, src, dst, rows, in_dim, out_dim) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_dim, out_dim, pw, exact, step->multiprocessors, stream);
}

static inline int32_t LingLinearBf16(const LingConfig *c, const uint16_t *w, const uint16_t *src, uint16_t *dst,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, const SparkStageRunnerStep *step, SparkGpuStream stream)
{ return LingLinearBf16Ex(c, w, src, dst, 0, rows, in_dim, out_dim, step, stream); }

static inline int32_t LingLinearWeight(LingWeight w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE ) LmWeightPrefetchNote(stream, w.weight, (uint64_t)out_dim * in_dim * (w.scale != 0 ? 1u : 2u));
	return LmLinearDispatchC(w.scale != 0 ? LM_FMT_FP8 : LM_FMT_BF16, w.weight, LingScaleOf(w, 1u, out_dim, in_dim), src, dst, 0,
		rows, in_dim, out_dim, CudaStagePrefillWave(step), exact, step->multiprocessors, stream);
}

static inline int32_t LingLaunchMultiDenseBf16(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *src, uint32_t rows,
	uint32_t K, uint32_t sms, SparkGpuStream stream)
{
	if ( count < 2u || count > 3u || (K & 63u) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	uint32_t n128 = 0u;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( targets[i].output_dimension <= 8u || (targets[i].output_dimension & 1u) != 0u ) return LM_LAUNCH_ERR_SHAPE;
		n128 += (targets[i].output_dimension + 127u) / 128u;
	}
	const bool use_128 = rows >= 256u && ((rows + 63u) / 64u) * n128 >= sms;
	const uint32_t tm = use_128 ? 64u : (rows <= 32u ? 32u : 64u), tn = use_128 ? 128u : 64u, sh = 3u * (tm + tn) * 128u;
	LingMultiDensePlan plan;
	memset(&plan, 0, sizeof(plan));
	plan.count = count;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( rows > LM_SKINNY_ROWS_WIDE ) LmWeightPrefetchNote(stream, targets[i].weight, (uint64_t)targets[i].output_dimension * K * sizeof(uint16_t));
		plan.weight[i] = (const uint16_t *)targets[i].weight; plan.out_bf16[i] = targets[i].output_bf16;
		plan.out_f32[i] = targets[i].output_f32; plan.out_dim[i] = targets[i].output_dimension;
		plan.tile_prefix[i + 1u] = plan.tile_prefix[i] + (targets[i].output_dimension + tn - 1u) / tn;
	}
	const uint32_t id = use_128 ? (uint32_t)LINGSKL2_ling_multi_dense_mma_64x128 : (tm == 64u ? (uint32_t)LINGSKL2_ling_multi_dense_mma_64x64 : (uint32_t)LINGSKL2_ling_multi_dense_mma_32x64);
	const SparkGpuArg a[4] = { SparkGpuArgBuf(&plan, 112u, 8u), SparkGpuArgP(src), SparkGpuArgU32(rows), SparkGpuArgU32(K) };
	return LingSkl2LaunchArgs(id, CudaStagePersistentBlocks(sms, sh), 1u, 1u, 256u, 1u, sh, stream, a, 4u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LingLinearMulti(const LingConfig *c, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *src,
	uint32_t rows, uint32_t in_dim, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool pw = CudaStagePrefillWave(step);
	if ( !pw && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
		return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, src, rows, in_dim, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
	if ( (pw || exact == 0u) && rows >= 32u && (in_dim & 63u) == 0u )
	{
		LmSkinnyDenseTarget big[3];
		uint32_t small_idx[4], big_cnt = 0u, small_cnt = 0u;
		bool can_fuse = true;
		for ( uint32_t i = 0u; i < count; ++i )
		{
			if ( targets[i].output_dimension <= 8u && !targets[i].output_f32 && in_dim == c->hidden && small_cnt < 4u ) small_idx[small_cnt++] = i;
			else if ( big_cnt < 3u ) big[big_cnt++] = targets[i];
			else can_fuse = false;
		}
		if ( can_fuse && big_cnt >= 2u )
		{
			const int32_t st = LingLaunchMultiDenseBf16(big, big_cnt, src, rows, in_dim, step->multiprocessors, stream);
			if ( st == LM_LAUNCH_OK )
			{
				for ( uint32_t s = 0u; s < small_cnt; ++s )
					if ( LingLinearBf16Ex(c, (const uint16_t *)targets[small_idx[s]].weight, src, targets[small_idx[s]].output_bf16, targets[small_idx[s]].output_f32, rows, in_dim, targets[small_idx[s]].output_dimension, step, stream) != LM_LAUNCH_OK )
						SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				return LM_LAUNCH_OK;
			}
			if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		}
	}
	for ( uint32_t i = 0u; i < count; ++i )
		if ( LingLinearBf16Ex(c, (const uint16_t *)targets[i].weight, src, targets[i].output_bf16, targets[i].output_f32, rows, in_dim, targets[i].output_dimension, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t LingLinearMultiFp8(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *src, uint32_t rows, uint32_t in_dim,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool pw = CudaStagePrefillWave(step);
	if ( !pw && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		const int32_t st = LmSkinnyDenseMultiC(LM_FMT_FP8, targets, count, src, rows, in_dim, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	if ( exact == 0u && count >= 2u && count <= 4u && rows > 96u && (in_dim & 127u) == 0u && (((uintptr_t)src) & 15u) == 0u ) {
		LmStreamMulti128Args ma; uint32_t ok = 1u; memset(&ma, 0, sizeof(ma)); ma.cnt = count;
		for ( uint32_t i = 0u; i < count; ++i ) {
			if ( !targets[i].weight || !targets[i].output_bf16 || targets[i].output_f32 || targets[i].output_column_offset || (targets[i].output_row_stride && targets[i].output_row_stride != targets[i].output_dimension) || (targets[i].output_dimension & 1u) || (((uintptr_t)targets[i].weight) & 15u) || (((uintptr_t)targets[i].output_bf16) & 7u) || !LmStreamScaleFitsC(LM_FMT_FP8, &targets[i].scale, 1u, targets[i].output_dimension, in_dim) || targets[i].scale.row_group_stride_entries != in_dim / 128u ) { ok = 0u; break; }
			ma.w[i] = (const uint8_t *)targets[i].weight; ma.sc[i] = targets[i].scale.data; ma.out[i] = targets[i].output_bf16; ma.n[i] = targets[i].output_dimension; ma.tp[i + 1u] = ma.tp[i] + (targets[i].output_dimension + 127u) / 128u;
		}
		if ( ok && ((rows + 127u) / 128u) * ma.tp[count] * 2u >= step->multiprocessors ) return LmStreamGemmMulti128LaunchC(LM_FMT_FP8, &ma, src, rows, in_dim, stream);
	}
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE ) LmWeightPrefetchNote(stream, targets[i].weight, (uint64_t)targets[i].output_dimension * in_dim);
		if ( LmLinearDispatchC(LM_FMT_FP8, targets[i].weight, targets[i].scale, src, targets[i].output_bf16, targets[i].output_f32, rows, in_dim, targets[i].output_dimension, pw, exact, step->multiprocessors, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LingExpertProjection(const LingConfig *c, const LmLocalExpertRoutes *routes, LingWeight w, const uint16_t *src, uint16_t *dst,
	uint32_t down, uint32_t in_dim, uint32_t out_dim, uint32_t exact, SparkGpuStream stream, bool force_stream)
{
	const LmWeightFormat fmt = LmWeightCodecFormatC(w.codec);
	const LmScaleTensor scale = LingScaleOf(w, c->local_experts, out_dim, in_dim);
	if ( w.codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1 && exact == 0u && (force_stream || (c->local_experts == c->experts ? routes->rows >= 64u : routes->rows >= 32u)) )
	{
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes->routes * c->local_experts + c->experts - 1u) / c->experts);
		const int32_t launch = LmStreamGemmGroupedC(fmt, w.weight, scale, src, dst, routes->group_row_offset,
			down != 0u ? 0 : routes->route_source_token, routes->local_experts, expected_local > 0u ? expected_local : 1u, in_dim, out_dim, routes->multiprocessors, stream);
		if ( launch != LM_LAUNCH_ERR_SHAPE ) return launch;
	}
	return down != 0u ? LmLocalExpertsDownC(fmt, routes, w.weight, scale, src, dst, in_dim, out_dim, stream, exact)
		: LmLocalExpertsUpC(fmt, routes, w.weight, scale, src, dst, in_dim, out_dim, stream, exact);
}

static inline uint16_t *LingReplayQkv(LingState *s, const LingLayer *l) { const LingConfig *c = LingCfg(s); return s->replay_qkv + (uint64_t)l->recurrent_index * c->verify_rows * LingKdaChannels(c); }
static inline float *LingReplayRetention(LingState *s, const LingLayer *l) { const LingConfig *c = LingCfg(s); return s->replay_retention + (uint64_t)l->recurrent_index * c->verify_rows * LingKdaWidth(c); }
static inline float *LingReplayWriteGate(LingState *s, const LingLayer *l) { const LingConfig *c = LingCfg(s); return s->replay_write_gate + (uint64_t)l->recurrent_index * c->verify_rows * LingKdaRankHeads(c); }

static inline void LingLaunchKdaGates(LingState *state, const LingLayer *layer, uint32_t rows, bool replay, bool beta_fused, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const SparkGpuArg a[16] = {
		SparkGpuArgP(state->decay_logit), SparkGpuArgP(layer->kda_dt_bias), SparkGpuArgP(layer->kda_a_log), SparkGpuArgP(state->beta),
		SparkGpuArgP(layer->kda_beta), SparkGpuArgP(state->normed), SparkGpuArgP(state->retention), SparkGpuArgP(state->write_gate),
		SparkGpuArgP(replay ? LingReplayRetention(state, layer) : 0), SparkGpuArgP(replay ? LingReplayWriteGate(state, layer) : 0),
		SparkGpuArgU32(LingKdaWidth(c)), SparkGpuArgU32(LingKdaRankHeads(c)), SparkGpuArgU32(c->hidden), SparkGpuArgU32(rows),
		SparkGpuArgU32(c->kda_doubled_beta != 0u ? 1u : 0u), SparkGpuArgF32(c->kda_lower_bound)
	};
	(void)LingSkl2LaunchArgs(beta_fused ? (uint32_t)LINGSKL2_ling_kda_gates_beta_256 : (uint32_t)LINGSKL2_ling_kda_gates_64,
		rows, 1u, 1u, beta_fused ? LG_THREADS : 64u, 1u, 0u, stream, a, 16u);
}

static inline SparkStatus LingKda(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const LingLayer *layer)
{
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, sequences = step->sequences, kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	const bool pw = CudaStagePrefillWave(step), pu = CudaStagePrefillUnified(step);
	bool beta_fused = false;
	uint8_t *state_pool = state->kda_state + (uint64_t)layer->recurrent_index * base->slots * state->kda_state_bytes;
	uint16_t *window = state->kda_window + (uint64_t)layer->recurrent_index * base->slots * (state->kda_window_bytes / sizeof(uint16_t));
	if ( c->kda_rank != 0u )
	{
		const LmSkinnyDenseTarget t[4] = {
			{ layer->kda_qkv.weight, state->qkv, 0, kda_ch, 0u, 0u, LmScaleTensorNone() }, { layer->kda_beta, state->beta, 0, kda_rh, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_f_a.weight, state->kda_low_f, 0, c->kda_rank, 0u, 0u, LmScaleTensorNone() }, { layer->kda_g_a.weight, state->kda_low_g, 0, c->kda_rank, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LingLinearMulti(c, t, 4u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( !pw && rows <= 8u && c->kda_rank == 128u && !layer->kda_f.scale && !layer->kda_g.scale )
		{
			const uint32_t bx = (kda_w + 7u) / 8u;
			const SparkGpuError err = rows == 1u
				? LingSkl2_ling_kda_low_rank_pair_r1(bx, 2u, 1u, 0u, 1u, stream, layer->kda_f.weight, state->kda_low_f, state->decay_logit, layer->kda_g.weight, state->kda_low_g, state->kda_gate, rows, kda_w)
				: LingSkl2_ling_kda_low_rank_pair_r4(bx, (rows + 3u) / 4u, 2u, 0u, 1u, stream, layer->kda_f.weight, state->kda_low_f, state->decay_logit, layer->kda_g.weight, state->kda_low_g, state->kda_gate, rows, kda_w);
			if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LingLinearWeight(layer->kda_f, state->kda_low_f, state->decay_logit, rows, c->kda_rank, kda_w, step, stream) != LM_LAUNCH_OK ||
			LingLinearWeight(layer->kda_g, state->kda_low_g, state->kda_gate, rows, c->kda_rank, kda_w, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( layer->kda_qkv.scale != 0 )
	{
		const LmSkinnyDenseTarget t[3] = {
			{ layer->kda_qkv.weight, state->qkv, 0, kda_ch, kda_ch, 0u, LingScaleOf(layer->kda_qkv, 1u, kda_ch, c->hidden) },
			{ layer->kda_f.weight, state->decay_logit, 0, kda_w, kda_w, 0u, LingScaleOf(layer->kda_f, 1u, kda_w, c->hidden) },
			{ layer->kda_g.weight, state->kda_gate, 0, kda_w, kda_w, 0u, LingScaleOf(layer->kda_g, 1u, kda_w, c->hidden) }
		};
		if ( LingLinearMultiFp8(t, 3u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( kda_rh <= 8u ) beta_fused = true;
		else if ( LingLinearBf16(c, layer->kda_beta, state->normed, state->beta, rows, c->hidden, kda_rh, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const LmSkinnyDenseTarget t[4] = {
			{ layer->kda_qkv.weight, state->qkv, 0, kda_ch, 0u, 0u, LmScaleTensorNone() }, { layer->kda_beta, state->beta, 0, kda_rh, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_f.weight, state->decay_logit, 0, kda_w, 0u, 0u, LmScaleTensorNone() }, { layer->kda_g.weight, state->kda_gate, 0, kda_w, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LingLinearMulti(c, t, 4u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const bool replay = c->verify_rows != 0u && step->commit == 0u;
	if ( step->commit == 0u && (c->verify_rows == 0u || rows > c->verify_rows) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( step->tree != 0u )
	{
		if ( replay && SparkGpuMemcpyAsync(LingReplayQkv(state, layer), state->qkv, (uint64_t)rows * kda_ch * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LingSkl2_ling_kda_conv_split_serial_256(sequences, (kda_ch + LG_THREADS - 1u) / LG_THREADS, 1u, 0u, 1u, stream, window, step->recurrent_index, step->sequence_row_begin, 0, LingReplayQkv(state, layer), layer->kda_conv, state->query, state->key, state->value, kda_ch, kda_w, sequences, step->commit, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices, step->parent_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		LingLaunchKdaGates(state, layer, rows, replay, beta_fused, stream);
	}
	else if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
	{
		const uint32_t pflags = (beta_fused ? 2u : 0u) | (c->kda_conv_rounded_sum != 0u ? 4u : 0u) | (c->kda_doubled_beta != 0u ? 8u : 0u);
		if ( LingSkl2_ling_kda_prep_serial_256(sequences, (kda_ch + LG_THREADS - 1u) / LG_THREADS + (kda_w + LG_THREADS - 1u) / LG_THREADS, 1u, 0u, 1u, stream, window, step->recurrent_index, step->sequence_row_begin, step->sequence_row_indices, state->qkv, layer->kda_conv, state->decay_logit, layer->kda_dt_bias, layer->kda_a_log, state->beta, layer->kda_beta, state->normed, state->query, state->key, state->value, state->retention, state->write_gate, replay ? LingReplayQkv(state, layer) : 0, replay ? LingReplayRetention(state, layer) : 0, replay ? LingReplayWriteGate(state, layer) : 0, kda_ch, kda_w, kda_rh, c->hidden, sequences, rows, step->commit, pflags, c->kda_lower_bound) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( pu && !replay && !beta_fused && !step->sequence_row_indices && rows >= 256u )
	{
		const uint32_t conv_blks = (kda_ch + LG_THREADS - 1u) / LG_THREADS, gflags = (c->kda_conv_rounded_sum != 0u ? 1u : 0u) | (c->kda_doubled_beta != 0u ? 2u : 0u);
		if ( LingSkl2_ling_kda_conv_gates_prefill_256((rows + 31u) / 32u, conv_blks + 1u, 1u, 0u, 1u, stream, window, step->recurrent_index, state->qkv, layer->kda_conv, state->decay_logit, layer->kda_dt_bias, layer->kda_a_log, state->beta, state->query, state->key, state->value, state->retention, state->write_gate, kda_ch, kda_w, kda_rh, rows, gflags, c->kda_lower_bound) != SPARK_GPU_SUCCESS ||
			LingSkl2_ling_kda_window_commit_256(conv_blks, 1u, 1u, 0u, 1u, stream, window, step->recurrent_index, state->qkv, kda_ch, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( LingSkl2_ling_kda_conv_split_tiled_256(sequences, (kda_ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream, window, step->recurrent_index, step->sequence_row_begin, 0, state->qkv, layer->kda_conv, state->query, state->key, state->value, replay ? LingReplayQkv(state, layer) : 0, kda_ch, kda_w, sequences, step->commit, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		LingLaunchKdaGates(state, layer, rows, replay, beta_fused, stream);
	}
	const SparkGpuError delta_err = pw
		? LmDeltaRuleChunkLaunchC(c->kda_dim, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index, step->sequence_row_begin, 0, state->query, state->key, state->value, state->retention, state->write_gate, state->kda_mixed, kda_rh, 1u, sequences, step->commit, step->sequence_row_indices, stream)
		: LmDeltaRuleLaunchC(c->kda_dim, step->rows, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index, step->sequence_row_begin, 0, state->query, state->key, state->value, state->retention, state->write_gate, state->kda_mixed, kda_rh, 1u, sequences, step->commit, step->sequence_row_indices, stream, step->tree != 0u ? step->state_loads : 0, step->tree != 0u ? step->state_saves : 0, step->tree != 0u ? state->kda_snapshots : 0);
	if ( delta_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( kda_w <= 1024u && !pw && rows <= 8u && (!layer->kda_out.scale || (kda_w % LG_FP8_BLOCK) == 0u) )
		return LingLaunchStagedGateOut(state->kda_mixed, state->kda_gate, layer->kda_norm, layer->kda_out.weight, layer->kda_out.scale, state->partial, rows, kda_w, c->hidden, c->kda_norm_round_once != 0u ? 1u : 0u, c->norm_epsilon, stream);
	const uint32_t th = rows * kda_rh;
	const SparkGpuError ng_err = c->kda_norm_round_once != 0u
		? LingSkl2_ling_kda_norm_gate_once_128((th + 3u) / 4u, 1u, 1u, 0u, 1u, stream, state->kda_mixed, state->kda_gate, layer->kda_norm, kda_rh, c->norm_epsilon, rows)
		: LingSkl2_ling_kda_norm_gate_128((th + 3u) / 4u, 1u, 1u, 0u, 1u, stream, state->kda_mixed, state->kda_gate, layer->kda_norm, kda_rh, c->norm_epsilon, rows);
	if ( ng_err != SPARK_GPU_SUCCESS || LingLinearWeight(layer->kda_out, state->kda_mixed, state->partial, rows, kda_w, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct LingScanCtx { LingGqaPrefillSeqPlan *plan; SparkKvShard shard; uint32_t degree, total_ctx_sum, max_chunks; } LingScanCtx;

static inline void LingOnPrefillRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	LingScanCtx *x = (LingScanCtx *)vctx;
	LingGqaPrefillSeqPlan *p = x->plan;
	const uint32_t peer_keys = (x->degree > 1u && old_ctx != 0u) ? SparkKvShardGatherKeys(x->shard, old_ctx) : 0u;
	const uint32_t nc = (old_ctx + len + 511u) / 512u;
	p->seq_id[s] = seq_id; p->row_begin[s] = r0; p->row_len[s] = len; p->old_ctx[s] = old_ctx;
	p->prior_off[s] = p->total_prior; p->peer_off[s] = p->total_peer; p->peer_keys[s] = peer_keys; p->ctx_off[s] = x->total_ctx_sum;
	p->total_prior += old_ctx; p->total_peer += peer_keys; x->total_ctx_sum += old_ctx + len;
	if ( nc > x->max_chunks ) x->max_chunks = nc;
}

static inline SparkStatus LingMla(LingState *state, const LingLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t mla_rh = LingMlaRankHeads(c), qk_dim = LingQkDim(c), slot = LingSlot(c), rec = LingRecord(c);
	const uint32_t kv_slot_bytes = LingKvSlotBytes(c), kv_page_bytes = c->page_slots * kv_slot_bytes;
	const bool pw = CudaStagePrefillWave(step);
	const uint64_t query_stride = (uint64_t)rows * mla_rh * slot, unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * mla_rh * rec + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *view = &state->kv_views[layer->kv_index];
	const float scale = 1.0f / sqrtf((float)qk_dim);
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > state->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( c->q_lora != 0u )
	{
		if ( layer->mla_q_a.scale != 0 && layer->mla_kv_a.scale != 0 )
		{
			const LmSkinnyDenseTarget t[2] = {
				{ layer->mla_q_a.weight, state->mla_q_resid, 0, c->q_lora, c->q_lora, 0u, LingScaleOf(layer->mla_q_a, 1u, c->q_lora, c->hidden) },
				{ layer->mla_kv_a.weight, state->mla_kv, 0, slot, slot, 0u, LingScaleOf(layer->mla_kv_a, 1u, slot, c->hidden) }
			};
			if ( LingLinearMultiFp8(t, 2u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ||
				LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LingLinearWeight(layer->mla_q_a, state->normed, state->mla_q_resid, rows, c->hidden, c->q_lora, step, stream) != LM_LAUNCH_OK ||
			LingLinearWeight(layer->mla_kv_a, state->normed, state->mla_kv, rows, c->hidden, slot, step, stream) != LM_LAUNCH_OK ||
			LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const SparkGpuError qn_err = c->norm_round_first != 0u
			? LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->mla_q_resid, 0, layer->mla_q_norm, 0, state->mla_q_resid, c->q_lora, c->q_lora, c->norm_epsilon)
			: LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->mla_q_resid, 0, layer->mla_q_norm, 0, state->mla_q_resid, c->q_lora, c->q_lora, c->norm_epsilon);
		if ( qn_err != SPARK_GPU_SUCCESS || LingLinearWeight(layer->mla_q_b, state->mla_q_resid, state->mla_q, rows, c->q_lora, mla_rh * qk_dim, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( layer->mla_q.scale != 0 && layer->mla_kv_a.scale != 0 )
	{
		const LmSkinnyDenseTarget t[2] = {
			{ layer->mla_q.weight, state->mla_q, 0, mla_rh * qk_dim, mla_rh * qk_dim, 0u, LingScaleOf(layer->mla_q, 1u, mla_rh * qk_dim, c->hidden) },
			{ layer->mla_kv_a.weight, state->mla_kv, 0, slot, slot, 0u, LingScaleOf(layer->mla_kv_a, 1u, slot, c->hidden) }
		};
		if ( LingLinearMultiFp8(t, 2u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ||
			LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( !layer->mla_q.scale && !layer->mla_kv_a.scale )
	{
		const LmSkinnyDenseTarget t[3] = {
			{ layer->mla_q.weight, state->mla_q, 0, mla_rh * qk_dim, 0u, 0u, LmScaleTensorNone() },
			{ layer->mla_kv_a.weight, state->mla_kv, 0, slot, 0u, 0u, LmScaleTensorNone() },
			{ layer->mla_gate, state->mla_gate, 0, mla_rh, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LingLinearMulti(c, t, 3u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LingLinearWeight(layer->mla_q, state->normed, state->mla_q, rows, c->hidden, mla_rh * qk_dim, step, stream) != LM_LAUNCH_OK ||
		LingLinearWeight(layer->mla_kv_a, state->normed, state->mla_kv, rows, c->hidden, slot, step, stream) != LM_LAUNCH_OK ||
		LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmPerHeadProjectChainLaunchC(c->nope, c->latent, qk_dim, 0u, slot, state->mla_q, layer->mla_uk, state->mla_query, mla_rh, rows, stream, exact, pw ? 1u : 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	LingGqaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	LingScanCtx scan = { &plan, view->shard, degree, 0u, 1u };
	const bool plan_ok = pw && CudaStageScanPrefillRunsC(step, LG_PREFILL_MAX_SEQS, &plan.count, LingOnPrefillRun, &scan);
	const uint32_t kv_pack_units = (degree > 1u && plan.total_peer != 0u) ? (uint32_t)(((uint64_t)plan.total_peer * kv_slot_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes, kv_all_bytes = (uint64_t)scan.total_ctx_sum * kv_slot_bytes;
	const uint64_t recv_cap_bytes = (uint64_t)degree * state->partial_stride * sizeof(float);
	const float log2_theta = log2f(c->rope_theta);
	const uint32_t round_f = c->norm_round_first != 0u ? 1u : 0u;
	if ( plan_ok && kv_all_bytes <= recv_cap_bytes && kv_rank_stride <= recv_cap_bytes &&
		(uint64_t)degree * kv_rank_stride <= (uint64_t)degree * base->max_rows * mla_rh * slot * sizeof(uint16_t) )
	{
		uint16_t *kv_all = (uint16_t *)state->attn_received;
		const uint32_t use_seq_row = plan.count == 1u ? 1u : 0u;
		for ( uint32_t s = 0u; s < plan.count; ++s )
			if ( LingSkl2_ling_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, step->sequence_of_row, plan.seq_id[s], use_seq_row, plan.ctx_off[s], plan.old_ctx[s] + plan.row_len[s], state->gather_offset, state->gather_total_ctx) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuError prep_err = (mla_rh <= 7u && (c->rope / 2u) <= 32u)
			? LingSkl2_ling_mla_prep_store_local_fast_256(rows, 1u, 1u, 0u, 1u, stream, state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->sequence_of_row, view, state->mla_query, kv_all, state->gather_offset, state->gather_total_ctx, mla_rh, qk_dim, c->nope, round_f, c->norm_epsilon, log2_theta)
			: LingSkl2_ling_mla_prep_store_local_256(mla_rh + 1u, rows, 1u, 0u, 1u, stream, state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->sequence_of_row, view, state->mla_query, kv_all, state->gather_offset, state->gather_total_ctx, mla_rh, qk_dim, c->nope, round_f, c->norm_epsilon, log2_theta);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( prep_err != SPARK_GPU_SUCCESS || CudaStageLaunched() != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				for ( uint32_t s = 0u; s < plan.count; ++s )
					if ( plan.peer_keys[s] != 0u && LingSkl2_ling_mla_pack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, 1u, 1u, 0u, 1u, stream, view, step->sequence_of_row, state->attn_send, plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.ctx_off[s], plan.peer_off[s], plan.peer_keys[s]) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, state->attn_send, state->mla_gathered)) != SPARK_STATUS_OK ) return status;
				for ( uint32_t s = 0u; s < plan.count; ++s )
					if ( plan.peer_keys[s] != 0u && LingSkl2_ling_mla_unpack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, degree, 1u, 0u, 1u, stream, view->shard.degree, view->shard.grain, state->mla_gathered, kv_rank_stride, kv_all, plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.ctx_off[s], plan.peer_off[s], plan.peer_keys[s]) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
				for ( uint32_t s = 0u; s < plan.count; ++s )
					if ( plan.old_ctx[s] != 0u && LingSkl2_ling_mla_direct_prior_kv_128((plan.old_ctx[s] + 3u) / 4u, 1u, 1u, 0u, 1u, stream, view, step->sequence_of_row, kv_all, plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.ctx_off[s]) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const SparkKvShard flat_shard = { 1u, 0u, 1u };
		LmKvShardGatherAllView all_view;
		if ( LmKvShardGatherAllViewInitC(&all_view, c->page_slots, 1u, view->pages, flat_shard, (const uint8_t *)kv_all, kv_all_bytes, state->gather_offset, state->gather_total_ctx) != 0 )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		LmWeightPrefetchNote(stream, layer->mla_uv, (uint64_t)mla_rh * c->value_dim * c->latent * sizeof(uint16_t));
		for ( uint32_t s = 0u; s < plan.count; ++s )
			if ( LmLatentGatherPrefillLaunchC(c->page_slots, kv_page_bytes, kv_slot_bytes, c->latent, c->rope, LmKvShardGatherAllToAnyView(all_view), state->mla_query + (uint64_t)plan.row_begin[s] * mla_rh * slot, mla_rh, step->sequence_of_row + plan.row_begin[s], step->context_length, step->positions + plan.row_begin[s], scale, state->attn_send + (uint64_t)plan.row_begin[s] * mla_rh * rec, plan.row_len[s], stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LmLatentShardMergeLaunchC(c->latent, state->attn_send, (uint64_t)rows * mla_rh * rec, 1u, mla_rh, state->mla_latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuError prep_err = LingSkl2_ling_mla_prep_store_256(mla_rh + 1u, rows, 1u, 0u, 1u, stream, state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, view, state->mla_query, mla_rh, qk_dim, c->nope, round_f, c->norm_epsilon, log2_theta);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( prep_err != SPARK_GPU_SUCCESS || CudaStageLaunched() != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, mla_rh * slot, state->mla_query, state->mla_gathered)) != SPARK_STATUS_OK ) return status;
		const LmKvAnyView any_view = LmKvShardToAnyView(*view);
		const SparkGpuError attn_err = (rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS && step->commit != 0u && (mla_rh * degree) % LM_LATENT_SHARD_QUERIES == 0u)
			? LmLatentShardPrefillRowsLaunchC(c->page_slots, kv_page_bytes, kv_slot_bytes, c->latent, c->rope, 1u, any_view, state->mla_gathered, query_stride, mla_rh, mla_rh * view->shard.degree, step->sequence_of_row, step->context_length, step->positions, scale, state->attn_send, partial_stride, rows, 1u, 0u, stream, LmLatentShardDenseC(mla_rh, 0, 0))
			: LmLatentShardAttendHeadsLaunchC(c->page_slots, kv_page_bytes, kv_slot_bytes, c->latent, c->rope, any_view, state->mla_gathered, query_stride, mla_rh, mla_rh * view->shard.degree, step->sequence_of_row, step->context_length, step->positions, 0, 0u, 0u, scale, state->attn_send, partial_stride, mla_rh, 1u, rows, stream, 0, 0, 4u, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0);
		if ( attn_err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->attn_send, state->attn_received)) != SPARK_STATUS_OK ) return status;
		LmWeightPrefetchNote(stream, layer->mla_uv, (uint64_t)mla_rh * c->value_dim * c->latent * sizeof(uint16_t));
		if ( LmLatentShardMergeLaunchC(c->latent, state->attn_received, partial_stride, degree, mla_rh, state->mla_latent, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmPerHeadProjectChainLaunchC(c->latent, c->value_dim, c->latent, 0u, c->value_dim, state->mla_latent, layer->mla_uv, state->mla_value, mla_rh, rows, stream, exact, pw ? 1u : 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( mla_rh * c->value_dim <= 1024u && !pw && rows <= 8u && (!layer->mla_out.scale || ((mla_rh * c->value_dim) % LG_FP8_BLOCK) == 0u) )
		return LingLaunchStagedGateOut(state->mla_value, state->mla_gate, 0, layer->mla_out.weight, layer->mla_out.scale, state->partial, rows, mla_rh * c->value_dim, c->hidden, 2u, 0.0f, stream);
	const uint32_t th = rows * mla_rh;
	if ( LingSkl2_ling_mla_head_gate_128((th + 7u) / 8u, 1u, 1u, 0u, 1u, stream, state->mla_value, state->mla_gate, th, c->value_dim) != SPARK_GPU_SUCCESS ||
		LingLinearWeight(layer->mla_out, state->mla_value, state->partial, rows, mla_rh * c->value_dim, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingGqa(LingState *state, const LingLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, degree = base->tp_degree, gqa_rf = LingGqaRankFused(c), gqa_rw = LingGqaRankWidth(c), gqa_w = LingGqaWidth(c), slot = LingSlot(c);
	const bool pw = CudaStagePrefillWave(step);
	const uint64_t unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t), record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * LmGqaShardRecordFloats(c->gqa_heads, c->gqa_head_dim, degree) + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *view = &state->kv_views[layer->kv_index];
	const float scale = 1.0f / sqrtf((float)c->gqa_head_dim);
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > state->partial_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const LmSkinnyDenseTarget t[2] = { { layer->gqa_qkv, state->gqa_local, 0, gqa_rf, 0u, 0u, LmScaleTensorNone() }, { layer->gqa_gate, state->gqa_gate, 0, gqa_rw, 0u, 0u, LmScaleTensorNone() } };
	if ( LingLinearMulti(c, t, 2u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, gqa_rf, state->gqa_local, state->gqa_gathered)) != SPARK_STATUS_OK ) return status;
	const uint32_t rank_heads = c->gqa_heads / degree, group = c->gqa_heads / c->gqa_kv_heads, q_first = base->tp_rank * rank_heads, kv_first = q_first / group;
	const uint32_t local_kvh = ((q_first + rank_heads - 1u) / group) - kv_first + 1u;
	LingGqaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	LingScanCtx scan = { &plan, view->shard, degree, 0u, 1u };
	const bool plan_ok = pw && c->gqa_head_dim == 128u && (group % rank_heads == 0u || rank_heads % group == 0u) &&
		CudaStageScanPrefillRunsC(step, LG_PREFILL_MAX_SEQS, &plan.count, LingOnPrefillRun, &scan);
	const uint64_t kv_slot_bytes = (uint64_t)2u * c->gqa_head_dim * sizeof(uint16_t), send_cap_bytes = (uint64_t)degree * state->partial_stride * sizeof(float);
	const uint32_t a2a_units = (degree > 1u && plan.total_peer != 0u) ? (uint32_t)(((uint64_t)local_kvh * plan.total_peer * kv_slot_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
	if ( c->gqa_head_dim == 128u && plan_ok && (uint64_t)local_kvh * plan.total_prior * kv_slot_bytes <= send_cap_bytes && (uint64_t)degree * a2a_stride_bytes <= send_cap_bytes )
	{
		uint16_t *kv_prior = (uint16_t *)state->attn_send;
		const uint32_t local_total_v = rank_heads * (c->gqa_head_dim >> 3u) + (slot >> 3u), use_seq_row = plan.count == 1u ? 1u : 0u;
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( LingSkl2_ling_gqa_prep_store_local_256((local_total_v + LG_THREADS - 1u) / LG_THREADS, rows, 1u, 0u, 1u, stream, state->gqa_gathered, step->positions, step->sequence_of_row, view, state->gqa_query, state->gqa_slot, rows, gqa_rf >> 3u, gqa_w >> 3u, c->gqa_kv_heads, q_first, rank_heads, kv_first, local_kvh) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				for ( uint32_t s = 0u; s < plan.count; ++s )
					if ( plan.peer_keys[s] != 0u && LingSkl2_ling_gqa_pack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, degree, 1u, 0u, 1u, stream, view, step->sequence_of_row, state->attn_send, plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.prior_off[s], plan.peer_off[s], plan.peer_keys[s], c->gqa_kv_heads, rank_heads, local_kvh, plan.total_peer, group, a2a_stride_bytes) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->attn_send, state->attn_received)) != SPARK_STATUS_OK ) return status;
				for ( uint32_t s = 0u; s < plan.count; ++s )
					if ( plan.peer_keys[s] != 0u && LingSkl2_ling_gqa_unpack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, degree, 1u, 0u, 1u, stream, view->shard.degree, view->shard.grain, state->attn_received, a2a_stride_bytes, kv_prior, plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.prior_off[s], plan.peer_off[s], plan.peer_keys[s], c->gqa_kv_heads, kv_first, local_kvh, plan.total_prior, plan.total_peer) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
				for ( uint32_t s = 0u; s < plan.count; ++s )
					if ( plan.old_ctx[s] != 0u && LingSkl2_ling_gqa_direct_prior_kv_128((plan.old_ctx[s] + 3u) / 4u, local_kvh, 1u, 0u, 1u, stream, view, step->sequence_of_row, kv_prior, plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.prior_off[s], c->gqa_kv_heads, kv_first, local_kvh, plan.total_prior) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( scan.max_chunks > 1u && (uint64_t)scan.max_chunks * rows * rank_heads * (c->gqa_head_dim + 2u) * sizeof(float) <= send_cap_bytes )
		{
			for ( uint32_t s = 0u; s < plan.count; ++s )
				if ( LingSkl2_ling_gqa_local_prefill_attn_chunked_64(rank_heads, (plan.row_len[s] + 15u) / 16u, scan.max_chunks, 0u, 1u, stream, state->gqa_query, kv_prior, state->gqa_slot, step->positions, state->gqa_gate, plan.row_begin[s], plan.row_len[s], plan.old_ctx[s], plan.prior_off[s], plan.total_prior, rows, rank_heads, q_first, group, kv_first, scan.max_chunks, scale, state->gqa_merged, state->attn_received) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( LingSkl2_ling_gqa_local_prefill_merge_gate_128(rank_heads, rows, 1u, 0u, 1u, stream, state->attn_received, step->positions, state->gqa_gate, rows, rank_heads, scan.max_chunks, scale, state->gqa_merged) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
			for ( uint32_t s = 0u; s < plan.count; ++s )
				if ( LingSkl2_ling_gqa_local_prefill_attn_64(rank_heads, (plan.row_len[s] + 15u) / 16u, 1u, 0u, 1u, stream, state->gqa_query, kv_prior, state->gqa_slot, step->positions, state->gqa_gate, plan.row_begin[s], plan.row_len[s], plan.old_ctx[s], plan.prior_off[s], plan.total_prior, rows, rank_heads, q_first, group, kv_first, 1u, scale, state->gqa_merged, 0) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LingLinearBf16(c, layer->gqa_out, state->gqa_merged, state->partial, rows, gqa_rw, c->hidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( LingSkl2_ling_gqa_prep_store_256((((gqa_w + slot) >> 3u) + LG_THREADS - 1u) / LG_THREADS, rows, 1u, 0u, 1u, stream, state->gqa_gathered, step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, view, state->gqa_query, rows, gqa_rf >> 3u, gqa_w >> 3u, c->gqa_kv_heads) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	const uint32_t gqa_kv_sb = LingKvSlotBytes(c);
	if ( LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * gqa_kv_sb, gqa_kv_sb, c->gqa_kv_heads, c->gqa_head_dim, c->gqa_head_dim, LmKvShardToAnyView(*view), state->gqa_query, c->gqa_heads, step->sequence_of_row, step->context_length, step->positions, scale, state->attn_send, partial_stride, rows, stream, 0, 0u, 1u, 0u, step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->attn_send, state->attn_received)) != SPARK_STATUS_OK ) return status;
	if ( LmGqaShardMergeLaunchC(c->gqa_head_dim, state->attn_received, partial_stride, degree, c->gqa_heads, base->tp_rank, state->gqa_merged, rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( gqa_rw <= 1024u && !pw && rows <= 8u )
		return LingLaunchStagedGateOut(state->gqa_merged, state->gqa_gate, 0, layer->gqa_out, 0, state->partial, rows, gqa_rw, c->hidden, 3u, 0.0f, stream);
	if ( LingSkl2_ling_output_gate_256(rows, 1u, 1u, 0u, 1u, stream, state->gqa_merged, state->gqa_gate, gqa_rw) != SPARK_GPU_SUCCESS ||
		LingLinearBf16(c, layer->gqa_out, state->gqa_merged, state->partial, rows, gqa_rw, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingDense(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const LingLayer *layer)
{
	const LingConfig *c = LingCfg(state);
	if ( LingLinearWeight(layer->ffn_gate_up, state->normed, state->gate_up, step->rows, c->hidden, 2u * state->ffn_rows, step, stream) != LM_LAUNCH_OK ||
		LingSkl2_ling_silu_mul_limit_256(step->rows, 1u, 1u, 0u, 1u, stream, state->gate_up, state->intermediate, state->ffn_rows, c->ffn_silu_rounded != 0u ? 1u : 0u, (float)INFINITY) != SPARK_GPU_SUCCESS ||
		LingLinearWeight(layer->ffn_down, state->intermediate, state->partial, step->rows, state->ffn_rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline void LingLaunchExactW1W3(LingState *state, const LingLayer *layer, const uint16_t *normed, uint32_t routes, float rlim, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t max_active = routes < c->local_experts ? routes : c->local_experts, threads = c->moe_inter <= 128u ? 128u : LG_THREADS;
	const uint32_t flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u);
	const bool is_fp8 = layer->moe_w1.scale != 0;
	const uint32_t cpg = is_fp8 ? ((c->moe_inter > 128u && routes <= 256u) ? 2u : 1u) : (c->moe_inter <= 128u ? 1u : 2u), cols = (threads / 32u) * cpg;
	const uint32_t id = is_fp8
		? (threads == 128u ? (uint32_t)LINGSKL2_ling_moe_exact_w1w3_fp8_128_c1 : (cpg == 2u ? (uint32_t)LINGSKL2_ling_moe_exact_w1w3_fp8_256_c2 : (uint32_t)LINGSKL2_ling_moe_exact_w1w3_fp8_256_c1))
		: (threads == 256u ? (uint32_t)LINGSKL2_ling_moe_exact_w1w3_bf16_256_c2 : (uint32_t)LINGSKL2_ling_moe_exact_w1w3_bf16_128_c1);
	const SparkGpuArg a[14] = {
		SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w1.scale), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(layer->moe_w3.scale),
		SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->active_experts), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
	};
	(void)LingSkl2LaunchArgs(id, (c->moe_inter + cols - 1u) / cols, max_active, 1u, threads, 1u, 0u, stream, a, 14u);
}

static inline void LingLaunchExactW2(LingState *state, const LingLayer *layer, uint32_t routes, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t max_active = routes < c->local_experts ? routes : c->local_experts;
	const bool is_fp8 = layer->moe_w2.scale != 0;
	const uint32_t chunks = is_fp8 ? (c->moe_inter / 16u) : (c->moe_inter / 8u), lanes = chunks >= 32u ? 32u : (chunks >= 16u ? 16u : 8u);
	const uint32_t cpg = is_fp8 ? ((c->moe_inter > 128u && routes <= 256u) ? 2u : 1u) : (c->moe_inter <= 128u ? 1u : 2u), cols = (LG_THREADS / lanes) * cpg;
	const uint32_t id = is_fp8
		? (lanes == 8u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_fp8_l8_c1 : (cpg == 2u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_fp8_l32_c2 : (uint32_t)LINGSKL2_ling_moe_exact_w2_fp8_l32_c1))
		: (lanes == 32u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l32_c2 : (lanes == 16u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l16_c1 : (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l8_c1));
	const SparkGpuArg a[8] = {
		SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(layer->moe_w2.scale), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->active_experts),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden)
	};
	(void)LingSkl2LaunchArgs(id, (c->hidden + cols - 1u) / cols, max_active, 1u, LG_THREADS, 1u, 0u, stream, a, 8u);
}

static inline bool LingLaunchMmaW1W3(LingState *state, const LingLayer *layer, const uint16_t *normed, uint32_t expected_local, uint32_t sms, float rlim, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t mean = (expected_local + c->local_experts - 1u) / c->local_experts, tm = mean > 32u ? 64u : (mean > 16u ? 32u : 16u);
	const uint32_t flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u);
	if ( layer->moe_w1.scale != 0 )
	{
		if ( (c->hidden % 128u) != 0u || (c->moe_inter % 64u) != 0u || c->moe_inter > 768u ) return false;
		const uint32_t sh = 3u * (tm * 256u + 16384u);
		const uint32_t id = tm == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_fp8_m64 : (tm == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_fp8_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w1w3_fp8_m16);
		const SparkGpuArg a[15] = {
			SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w1.scale), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(layer->moe_w3.scale),
			SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up),
			SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden),
			SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
		};
		return LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, state->group_row_offset, state->tile_prefix_up, CudaStageTileShift(tm), c->moe_inter / 64u, c->local_experts) == SPARK_GPU_SUCCESS &&
			LingSkl2LaunchArgs(id, CudaStagePersistentBlocks(sms, sh), 1u, 1u, 256u, 1u, sh, stream, a, 15u) == SPARK_GPU_SUCCESS;
	}
	if ( (c->hidden % 64u) != 0u || (c->moe_inter != 80u && (c->moe_inter % 64u) != 0u) ) return false;
	const bool n80 = c->moe_inter == 80u;
	const uint32_t sh = n80 ? 2u * ((tm + 160u) * 128u + 16u) : 3u * (tm + 128u) * 128u;
	const uint32_t thr = n80 ? (tm == 64u ? 320u : 160u) : (tm == 16u ? 128u : 256u);
	const uint32_t id = n80
		? (tm == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_n80_m64 : (tm == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_n80_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w1w3_n80_m16))
		: (tm == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_bf16_m64 : (tm == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_bf16_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w1w3_bf16_m16));
	const SparkGpuArg a[13] = {
		SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
		SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
	};
	return LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, state->group_row_offset, state->tile_prefix_up, CudaStageTileShift(tm), n80 ? 1u : c->moe_inter / 64u, c->local_experts) == SPARK_GPU_SUCCESS &&
		LingSkl2LaunchArgs(id, CudaStagePersistentBlocks(sms, sh), 1u, 1u, thr, 1u, sh, stream, a, 13u) == SPARK_GPU_SUCCESS;
}

static inline bool LingLaunchSolarW2AndFinalize(LingState *state, const LingLayer *layer, uint32_t rows, uint32_t routes, uint32_t sms, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	if ( c->moe_inter != 80u || (c->hidden % 64u) != 0u ) return false;
	const uint32_t mean = (routes + c->local_experts - 1u) / c->local_experts, tm = mean > 32u ? 64u : (mean > 16u ? 32u : 16u);
	const uint32_t sh = (tm + 64u) * 160u, thr = tm == 16u ? 128u : 256u;
	const uint32_t id = tm == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w2_k80_m64 : (tm == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w2_k80_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w2_k80_m16);
	uint32_t slice_cols = c->hidden, prev = 0u;
	if ( (uint64_t)routes * c->hidden * sizeof(uint16_t) > 16u * 1024u * 1024u )
	{
		const uint32_t raw = ((uint32_t)((10u * 1024u * 1024u) / ((uint64_t)routes * sizeof(uint16_t))) / 256u) * 256u;
		slice_cols = raw < 256u ? 256u : (raw > c->hidden ? c->hidden : raw);
	}
	for ( uint32_t cb = 0u; cb < c->hidden; cb += slice_cols )
	{
		const uint32_t cur = c->hidden - cb < slice_cols ? c->hidden - cb : slice_cols;
		if ( cur != prev )
		{
			if ( LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, state->group_row_offset, state->tile_prefix_down, CudaStageTileShift(tm), cur / 64u, c->local_experts) != SPARK_GPU_SUCCESS ) return false;
			prev = cur;
		}
		const SparkGpuArg wa[9] = {
			SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
			SparkGpuArgP(state->tile_prefix_down), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(cb), SparkGpuArgU32(cur)
		};
		if ( LingSkl2LaunchArgs(id, CudaStagePersistentBlocks(sms, sh), 1u, 1u, thr, 1u, sh, stream, wa, 9u) != SPARK_GPU_SUCCESS ||
			LingSkl2_ling_moe_finalize_warp_slice_128((rows + 3u) / 4u, 1u, 1u, 0u, 1u, stream, state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, state->shared_out, state->partial, rows, c->local_experts, cb, cur, c->hidden, c->expert_weight_after_down != 0u ? 1u : 0u) != SPARK_GPU_SUCCESS )
			return false;
	}
	return true;
}

static inline SparkStatus LingExperts(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const LingLayer *layer, uint32_t index)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, routes = rows * c->top_k, exact = step->commit == 0u ? 1u : 0u;
	const uint16_t *normed = state->normed;
	const float rl = c->routed_limit != 0 ? c->routed_limit(index) : 0.0f, sl = c->shared_limit != 0 ? c->shared_limit(index) : 0.0f;
	const float rlim = rl > 0.0f ? rl : (float)INFINITY, slim = sl > 0.0f ? sl : (float)INFINITY;
	const LmSkinnyDenseTarget rt[2] = { { layer->router, 0, state->router_logits, c->experts, 0u, 0u, LmScaleTensorNone() }, { layer->shared_gate_up, state->shared_gate_up, 0, 2u * c->shared_rows, 0u, 0u, LmScaleTensorNone() } };
	if ( LingLinearMulti(c, rt, 2u, normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routes <= 32u )
	{
		if ( LingSkl2_ling_group_route_small_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->expert_bias, rows, c->experts, c->groups, c->topk_groups, state->expert_first, c->local_experts, c->route_scale, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_weight, state->active_experts) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LingSkl2_ling_group_topk_256((rows + (LG_THREADS / LM_WARP_LANES) - 1u) / (LG_THREADS / LM_WARP_LANES), 1u, 1u, 0u, 1u, stream, state->router_logits, layer->expert_bias, rows, c->experts, c->groups, c->topk_groups, state->expert_first, c->local_experts, c->route_scale, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
		LingSkl2_ling_route_build_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, c->local_experts, c->top_k, state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_weight, state->route_global, state->active_experts) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const bool pw = CudaStagePrefillWave(step);
	const bool is_mxfp4 = layer->moe_w1.codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 || layer->moe_w3.codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 || layer->moe_w2.codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	if ( !is_mxfp4 && !pw && rows <= (c->local_experts < c->experts ? 8u : 4u) && (layer->moe_w1.scale == 0) == (layer->moe_w3.scale == 0) && (layer->moe_w1.scale == 0) == (layer->moe_w2.scale == 0) )
	{
		const bool is_fp8 = layer->moe_w1.scale != 0;
		if ( !is_fp8 || ((c->hidden % LG_FP8_BLOCK) == 0u && (c->moe_inter % LG_FP8_BLOCK) == 0u) )
		{
			const uint32_t w2_flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down != 0u ? 4u : 0u);
			const uint32_t dn_chunks = is_fp8 ? (c->moe_inter / 16u) : (c->moe_inter / 8u), dn_lanes = dn_chunks >= 32u ? 32u : (dn_chunks >= 16u ? 16u : 8u), dn_groups = LG_THREADS / dn_lanes;
			const uint32_t dn_id = is_fp8
				? (dn_lanes == 32u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_fp8_l32 : (dn_lanes == 16u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_fp8_l16 : (uint32_t)LINGSKL2_ling_moe_small_w2_fin_fp8_l8))
				: (dn_lanes == 32u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_bf16_l32 : (dn_lanes == 16u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_bf16_l16 : (uint32_t)LINGSKL2_ling_moe_small_w2_fin_bf16_l8));
			if ( !is_fp8 && c->local_experts == c->experts )
			{
				if ( LingSkl2_ling_moe_packed_w1w3_bf16_256((c->moe_inter + 15u) / 16u, routes, 1u, 0u, 1u, stream, layer->moe_w1.weight, layer->moe_w3.weight, normed, state->packed_weight, state->route_global, state->route_source_token, state->group_row_offset, state->expert_act, c->hidden, c->moe_inter, c->local_experts, (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u), rlim) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else LingLaunchExactW1W3(state, layer, normed, routes, rlim, stream);
			const SparkGpuArg da[15] = {
				SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(is_fp8 ? layer->moe_w2.scale : 0), SparkGpuArgP(state->expert_act),
				SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight),
				SparkGpuArgP(state->shared_gate_up), SparkGpuArgP(layer->shared_down), SparkGpuArgP(state->partial),
				SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->shared_rows), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(w2_flags), SparkGpuArgF32(slim)
			};
			return LingSkl2LaunchArgs(dn_id, (c->hidden + 2u * dn_groups - 1u) / (2u * dn_groups), rows, 1u, LG_THREADS, 1u, 0u, stream, da, 15u) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
		}
	}
	if ( LingSkl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, state->shared_gate_up, state->shared_act, c->shared_rows, c->ffn_silu_rounded != 0u ? 1u : 0u, slim) != SPARK_GPU_SUCCESS ||
		LingLinearBf16(c, layer->shared_down, state->shared_act, state->shared_out, rows, c->shared_rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const LmLocalExpertRoutes er = { state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down, rows, routes, c->top_k, c->local_experts, step->multiprocessors };
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * c->local_experts + c->experts - 1u) / c->experts);
	const bool use_exact_moe = !pw && (exact != 0u || (c->local_experts == c->experts ? rows <= 64u : expected_local <= c->local_experts));
	const bool use_solar_mma = exact == 0u && c->moe_inter == 80u && (pw || rows >= 256u);
	bool fused_up_done = false;
	if ( !is_mxfp4 && (layer->moe_w1.scale == 0) == (layer->moe_w3.scale == 0) )
	{
		if ( !use_exact_moe && (c->moe_inter != 80u || use_solar_mma) )
			fused_up_done = LingLaunchMmaW1W3(state, layer, normed, expected_local, step->multiprocessors, rlim, stream);
		if ( !fused_up_done && use_exact_moe && (!layer->moe_w1.scale || (c->hidden % LG_FP8_BLOCK) == 0u) )
			{ LingLaunchExactW1W3(state, layer, normed, routes, rlim, stream); fused_up_done = true; }
	}
	if ( !fused_up_done && (LingExpertProjection(c, &er, layer->moe_w1, normed, state->expert_gate, 0u, c->hidden, c->moe_inter, exact, stream, pw) != LM_LAUNCH_OK ||
		LingExpertProjection(c, &er, layer->moe_w3, normed, state->expert_up, 0u, c->hidden, c->moe_inter, exact, stream, pw) != LM_LAUNCH_OK ||
		LingSkl2_ling_silu_clamp_packed_256(LmVecBlocksC(c->moe_inter, LG_THREADS), routes, 1u, 0u, 1u, stream, state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, c->local_experts, state->expert_act, c->moe_inter, (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u), rlim) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( !is_mxfp4 && use_solar_mma && !layer->moe_w2.scale && LingLaunchSolarW2AndFinalize(state, layer, rows, routes, step->multiprocessors, stream) ) return SPARK_STATUS_OK;
	if ( !is_mxfp4 && use_exact_moe && (!layer->moe_w2.scale || (c->moe_inter % LG_FP8_BLOCK) == 0u) ) LingLaunchExactW2(state, layer, routes, stream);
	else if ( LingExpertProjection(c, &er, layer->moe_w2, state->expert_act, state->expert_out, 1u, c->moe_inter, c->hidden, exact, stream, pw) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return LingSkl2_ling_moe_local_finalize_256(LmVecBlocksC(c->hidden, LG_THREADS), rows, 1u, 0u, 1u, stream, state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, state->shared_out, state->partial, c->top_k, c->local_experts, c->hidden, c->expert_weight_after_down != 0u ? 1u : 0u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus LingRmsNorm(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const float *weight, bool add_partial)
{
	const LingConfig *c = LingCfg(state);
	const uint16_t *res = add_partial ? state->partial : 0;
	uint16_t *res_out = add_partial ? step->hidden_bf16 : 0;
	const SparkGpuError err = c->norm_round_first != 0u
		? LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, res, weight, res_out, state->normed, c->hidden, c->hidden, c->norm_epsilon)
		: LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, res, weight, res_out, state->normed, c->hidden, c->hidden, c->norm_epsilon);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus LingStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	LingState *state = (LingState *)model;
	LingFrame *frame = (LingFrame *)frame_void;
	const CudaStageState *base = LingBaseC(state);
	if ( step->tree != 0u && LingCfg(state)->verify_rows == 0u ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	const SparkStatus status = CudaStageCheckTreeBeginC(step, true, state->kda_snapshots);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( !step || step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	frame->step = step; frame->stream = (SparkGpuStream)queue;
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	LingState *state = (LingState *)model;
	const LingFrame *frame = (const LingFrame *)frame_void;
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const LingLayer *layer = &state->layers[index];
	(void)queue;
	SparkStatus status = LingRmsNorm(state, step, stream, layer->input_norm, index != 0u);
	if ( status == SPARK_STATUS_OK ) status = LingIsAttnLayer(c, index) ? (LingIsGqa(c) ? LingGqa(state, layer, step, stream) : LingMla(state, layer, step, stream)) : LingKda(state, step, stream, layer);
	if ( status == SPARK_STATUS_OK ) status = CudaStageAllReduceSum(base, stream, state->partial, step->rows);
	if ( status == SPARK_STATUS_OK ) status = LingRmsNorm(state, step, stream, layer->post_norm, true);
	if ( status == SPARK_STATUS_OK ) status = index < c->dense_layers ? LingDense(state, step, stream, layer) : LingExperts(state, step, stream, layer, index);
	if ( status == SPARK_STATUS_OK ) status = CudaStageAllReduceSum(base, stream, state->partial, step->rows);
	if ( status == SPARK_STATUS_OK ) CudaStageLayerDone(base, index);
	return status;
}

static inline SparkStatus LingStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	LingState *state = (LingState *)model;
	const LingFrame *frame = (const LingFrame *)frame_void;
	const LingConfig *c = LingCfg(state);
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( LingSkl2_ling_add_rows_256(LmVecBlocksC(c->hidden, LG_THREADS), frame->step->rows, 1u, 0u, 1u, frame->stream, frame->step->hidden_bf16, state->partial, c->hidden >> 3u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(LingStep, LingStepBegin, LingStepLayer, LingStepEnd, LingFrame, LingCfg((const LingState *)model)->layers)

static inline SparkStatus LingKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	LingState *state = (LingState *)model;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const uint32_t rows = step->rows, sequences = step->sequences, kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	if ( c->verify_rows == 0u || !kept || rows == 0u || rows > c->verify_rows || sequences == 0u || sequences > base->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < c->layers; ++i )
	{
		const LingLayer *layer = &state->layers[i];
		if ( LingIsAttnLayer(c, i) ) continue;
		uint8_t *state_pool = state->kda_state + (uint64_t)layer->recurrent_index * base->slots * state->kda_state_bytes;
		uint16_t *window = state->kda_window + (uint64_t)layer->recurrent_index * base->slots * (state->kda_window_bytes / sizeof(uint16_t));
		const SparkGpuError conv_err = rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences
			? LingSkl2_ling_kda_conv_split_serial_256(sequences, (kda_ch + LG_THREADS - 1u) / LG_THREADS, 1u, 0u, 1u, stream, window, step->recurrent_index, step->sequence_row_begin, kept, LingReplayQkv(state, layer), layer->kda_conv, state->query, state->key, state->value, kda_ch, kda_w, sequences, 1u, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices, 0)
			: LingSkl2_ling_kda_conv_split_tiled_256(sequences, (kda_ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream, window, step->recurrent_index, step->sequence_row_begin, kept, LingReplayQkv(state, layer), layer->kda_conv, state->query, state->key, state->value, 0, kda_ch, kda_w, sequences, 1u, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices);
		if ( conv_err != SPARK_GPU_SUCCESS || LmDeltaRuleColumnLaunchC(c->kda_dim, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, state->query, state->key, state->value, LingReplayRetention(state, layer), LingReplayWriteGate(state, layer), state->kda_mixed, kda_rh, 1u, sequences, 1u, step->sequence_row_indices, stream, 0, 0, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->tree != 0u )
	{
		if ( sequences != 1u || !step->slots || !step->sequence_of_row || !step->sequence_row_indices ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint32_t sb = LingKvSlotBytes(c);
		if ( CudaStageKeepMoveViewsC(c->page_slots, c->page_slots * sb, sb, base, state->kv_views, LingAttnLayers(c), LingSlot(c), c->verify_rows, step, kept, stream, false) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return CudaStageLaunched();
}

static inline uint64_t LingPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	LingState *state = (LingState *)model;
	CudaStageState *base = LingBase(state);
	const LingConfig *c = LingCfg(state);
	const uint64_t rows = base->max_rows, slots = lane == 0u ? base->slots : 0u, routes = rows * c->top_k, groups = c->local_experts + 2u, b2 = sizeof(uint16_t);
	const uint64_t degree = base->tp_degree, verify_rows = lane == 0u ? c->verify_rows : 0u, width = rows * c->hidden * b2;
	const uint64_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c), kda_layers = LingKdaLayers(c);
	const uint64_t mla_rh = LingMlaRankHeads(c), qk_dim = LingQkDim(c), slot = LingSlot(c);
	const uint64_t gqa_rf = LingGqaRankFused(c), gqa_f = LingGqaFused(c), gqa_w = LingGqaWidth(c), gqa_rw = LingGqaRankWidth(c);
	const CudaStageSlice plan[] = {
		{ (void **)&state->normed, width }, { (void **)&state->partial, width }, { (void **)&state->qkv, rows * kda_ch * b2 },
		{ (void **)&state->kda_low_f, rows * c->kda_rank * b2 }, { (void **)&state->kda_low_g, rows * c->kda_rank * b2 },
		{ (void **)&state->decay_logit, rows * kda_w * b2 }, { (void **)&state->kda_gate, rows * kda_w * b2 }, { (void **)&state->beta, rows * kda_rh * b2 },
		{ (void **)&state->query, rows * kda_w * b2 }, { (void **)&state->key, rows * kda_w * b2 }, { (void **)&state->value, rows * kda_w * b2 },
		{ (void **)&state->retention, rows * kda_w * sizeof(float) }, { (void **)&state->write_gate, rows * kda_rh * sizeof(float) },
		{ (void **)&state->kda_mixed, rows * kda_w * b2 }, { (void **)&state->replay_qkv, kda_layers * verify_rows * kda_ch * b2 },
		{ (void **)&state->replay_retention, kda_layers * verify_rows * kda_w * sizeof(float) }, { (void **)&state->replay_write_gate, kda_layers * verify_rows * kda_rh * sizeof(float) },
		{ (void **)&state->kda_snapshots, verify_rows != 0u ? LmDeltaRuleSnapshotBytes(LingKdaRankHeads(c), c->kda_dim, c->kda_dim) : 0u },
		{ (void **)&state->mla_q_resid, rows * c->q_lora * b2 }, { (void **)&state->mla_q, rows * mla_rh * qk_dim * b2 },
		{ (void **)&state->mla_latent_query, rows * mla_rh * c->latent * b2 }, { (void **)&state->mla_query, rows * mla_rh * slot * b2 },
		{ (void **)&state->mla_kv, rows * slot * b2 }, { (void **)&state->mla_gathered, degree * rows * mla_rh * slot * b2 },
		{ (void **)&state->attn_send, degree * state->partial_stride * sizeof(float) }, { (void **)&state->attn_received, degree * state->partial_stride * sizeof(float) },
		{ (void **)&state->gqa_local, rows * gqa_rf * b2 }, { (void **)&state->gqa_gathered, degree * rows * gqa_rf * b2 },
		{ (void **)&state->gqa_full, rows * gqa_f * b2 }, { (void **)&state->gqa_query, rows * gqa_w * b2 },
		{ (void **)&state->gqa_slot, LingIsGqa(c) ? rows * slot * b2 : 0u }, { (void **)&state->gqa_gate, rows * gqa_rw * b2 },
		{ (void **)&state->gqa_merged, rows * gqa_rw * b2 }, { (void **)&state->mla_latent, rows * mla_rh * c->latent * b2 },
		{ (void **)&state->mla_value, rows * mla_rh * c->value_dim * b2 }, { (void **)&state->mla_gate, rows * mla_rh * b2 },
		{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * b2 }, { (void **)&state->intermediate, rows * state->ffn_rows * b2 },
		{ (void **)&state->router_logits, rows * c->experts * sizeof(float) }, { (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) }, { (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) }, { (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) }, { (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) }, { (void **)&state->active_experts, (c->local_experts + 1u) * sizeof(uint32_t) },
		{ (void **)&state->packed_weight, routes * sizeof(float) }, { (void **)&state->expert_gate, routes * c->moe_inter * b2 },
		{ (void **)&state->expert_up, routes * c->moe_inter * b2 }, { (void **)&state->expert_act, routes * c->moe_inter * b2 },
		{ (void **)&state->expert_out, routes * c->hidden * b2 }, { (void **)&state->shared_gate_up, rows * 2u * c->shared_rows * b2 },
		{ (void **)&state->shared_act, rows * c->shared_rows * b2 }, { (void **)&state->shared_out, width },
		{ (void **)&state->kda_state, kda_layers * slots * state->kda_state_bytes }, { (void **)&state->kda_window, kda_layers * slots * state->kda_window_bytes },
		{ (void **)&state->gather_seq, sizeof(uint32_t) }, { (void **)&state->gather_offset, (uint64_t)base->slots * sizeof(uint32_t) },
		{ (void **)&state->gather_prior_ctx, (uint64_t)base->slots * sizeof(uint32_t) }, { (void **)&state->gather_total_ctx, (uint64_t)base->slots * sizeof(uint32_t) },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus LingShapeFn(void *model)
{
	LingState *state = (LingState *)model;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	state->kda_state_bytes = (uint64_t)LingKdaRankHeads(c) * c->kda_dim * c->kda_dim * sizeof(float);
	state->kda_window_bytes = (uint64_t)LingKdaChannels(c) * c->conv * sizeof(uint16_t);
	state->partial_stride = CudaStageRecordStride(base->max_rows, LingIsGqa(c) ? LmGqaShardRecordFloats(c->gqa_heads, c->gqa_head_dim, base->tp_degree) : (uint64_t)LingMlaRankHeads(c) * LingRecord(c), c->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t LingAccepts(const SparkStageRunnerConfiguration *conf)
{ return conf->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 || conf->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u; }

static inline SparkStatus LingConfigFn(void *model, const SparkStageRunnerConfiguration *conf)
{
	LingState *state = (LingState *)model;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	if ( !state || !conf || conf->tp_degree == 0u || conf->tp_rank >= conf->tp_degree || (c->vocab % conf->tp_degree) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t expected_first = c->local_experts == c->experts ? 0u : conf->tp_rank * c->local_experts;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", conf->tp_degree }, { "tp_rank", conf->tp_rank }, { "hidden", c->hidden }, { "layers", c->layers },
		{ "vocab_rows", c->vocab / conf->tp_degree }, { "experts", c->experts }, { "local_experts", c->local_experts },
		{ "expert_first", expected_first }, { "top_k", c->top_k }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, checks);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( SparkNamedPackConfigU32(&state->pack.pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( c->dense_layers != 0u && (state->ffn_rows == 0u || state->ffn_rows % 64u != 0u) ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	state->expert_first = expected_first;
	if ( LingIsGqa(c) && LmGqaShardGeometryValid(c->gqa_heads, c->gqa_kv_heads, c->gqa_head_dim, base->tp_degree) == 0u )
	{
		fprintf(stderr, "%s: %u query heads over %u KV heads do not shard over %u ranks\n", c->tag, c->gqa_heads, c->gqa_kv_heads, base->tp_degree);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingHeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	LingState *state = (LingState *)model;
	const LingConfig *c = LingCfg(state);
	g->tree_verify = c->verify_rows != 0u ? 1u : 0u; g->head_norm_round_first = c->norm_round_first != 0u ? 1u : 0u;
	return CudaStageHeadCheckC(c->tag, &state->pack.pack, LingBaseC(state)->tp_degree, c->vocab, c->hidden, g, false, false, true);
}

static inline SparkStatus LingAddWeight(LingState *state, CudaStageTensors *t, uint32_t index, const char *name, LingWeight *field, uint64_t rows, uint32_t cols)
{
	const LingConfig *c = LingCfg(state);
	char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(full_name, sizeof(full_name), "layers.%u.%s", index, name);
	if ( SparkNamedPackEntryLoad(&state->pack.pack, full_name, &entry) == SPARK_STATUS_OK )
	{
		if ( strcmp(entry.kind, "mxfp4_e2m1") == 0 )
		{
			field->codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
			CudaStageTensorsAdd(t, name, "mxfp4_e2m1", SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, rows, cols), &field->weight, 0u);
			CudaStageTensorsAddScaled(t, name, ".scale", "e8m0", SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_MXFP4_E2M1, 1u, rows, cols), &field->scale, 0u);
			return SPARK_STATUS_OK;
		}
		if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
		{
			field->codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
			return CudaStageTensorsAddFp8BlockChecked(t, c->tag, index, name, rows, cols, LG_FP8_BLOCK, &field->weight, &field->scale);
		}
	}
	field->codec = SPARK_WEIGHT_CODEC_BF16;
	field->scale = 0;
	CudaStageTensorsAdd(t, name, "bf16", rows * cols * sizeof(uint16_t), &field->weight, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	LingState *state = (LingState *)model;
	const LingConfig *c = LingCfg(state);
	LingLayer *layer = &state->layers[index];
	SparkStatus status = SPARK_STATUS_OK;
	const uint32_t mla_rh = LingMlaRankHeads(c), qk_dim = LingQkDim(c), slot = LingSlot(c), kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	CudaStageTensorsAdd(t, "input_norm", "f32", (uint64_t)c->hidden * sizeof(float), (const void **)&layer->input_norm, 0u);
	CudaStageTensorsAdd(t, "post_norm", "f32", (uint64_t)c->hidden * sizeof(float), (const void **)&layer->post_norm, 0u);
	if ( LingIsAttnLayer(c, index) )
	{
		if ( LingIsGqa(c) )
		{
			CudaStageTensorsAdd(t, "gqa_qkv", "bf16", (uint64_t)LingGqaRankFused(c) * c->hidden * sizeof(uint16_t), (const void **)&layer->gqa_qkv, 0u);
			CudaStageTensorsAdd(t, "gqa_gate", "bf16", (uint64_t)LingGqaRankWidth(c) * c->hidden * sizeof(uint16_t), (const void **)&layer->gqa_gate, 0u);
			CudaStageTensorsAdd(t, "gqa_out", "bf16", (uint64_t)c->hidden * LingGqaRankWidth(c) * sizeof(uint16_t), (const void **)&layer->gqa_out, 0u);
		}
		else
		{
			if ( c->q_lora != 0u )
			{
				if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "mla_q_a", &layer->mla_q_a, c->q_lora, c->hidden);
				CudaStageTensorsAdd(t, "mla_q_norm", "f32", (uint64_t)c->q_lora * sizeof(float), (const void **)&layer->mla_q_norm, 0u);
				if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "mla_q_b", &layer->mla_q_b, (uint64_t)mla_rh * qk_dim, c->q_lora);
			}
			else if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "mla_q", &layer->mla_q, (uint64_t)mla_rh * qk_dim, c->hidden);
			if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "mla_kv_a", &layer->mla_kv_a, slot, c->hidden);
			CudaStageTensorsAdd(t, "mla_kv_norm", "f32", (uint64_t)c->latent * sizeof(float), (const void **)&layer->mla_kv_norm, 0u);
			CudaStageTensorsAdd(t, "mla_uk", "bf16", (uint64_t)mla_rh * c->latent * c->nope * sizeof(uint16_t), (const void **)&layer->mla_uk, 0u);
			CudaStageTensorsAdd(t, "mla_uv", "bf16", (uint64_t)mla_rh * c->value_dim * c->latent * sizeof(uint16_t), (const void **)&layer->mla_uv, 0u);
			CudaStageTensorsAdd(t, "mla_gate", "bf16", (uint64_t)mla_rh * c->hidden * sizeof(uint16_t), (const void **)&layer->mla_gate, 0u);
			if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "mla_out", &layer->mla_out, c->hidden, mla_rh * c->value_dim);
		}
	}
	else
	{
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "kda_qkv", &layer->kda_qkv, kda_ch, c->hidden);
		if ( c->kda_rank != 0u && status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "kda_f_a", &layer->kda_f_a, c->kda_rank, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "kda_f", &layer->kda_f, kda_w, c->kda_rank != 0u ? c->kda_rank : c->hidden);
		if ( c->kda_rank != 0u && status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "kda_g_a", &layer->kda_g_a, c->kda_rank, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "kda_g", &layer->kda_g, kda_w, c->kda_rank != 0u ? c->kda_rank : c->hidden);
		CudaStageTensorsAdd(t, "kda_beta", "bf16", (uint64_t)kda_rh * c->hidden * sizeof(uint16_t), (const void **)&layer->kda_beta, 0u);
		CudaStageTensorsAdd(t, "kda_conv", "bf16", (uint64_t)kda_ch * c->conv * sizeof(uint16_t), (const void **)&layer->kda_conv, 0u);
		CudaStageTensorsAdd(t, "kda_a_log", "f32", (uint64_t)kda_rh * sizeof(float), (const void **)&layer->kda_a_log, 0u);
		CudaStageTensorsAdd(t, "kda_dt_bias", "f32", (uint64_t)kda_w * sizeof(float), (const void **)&layer->kda_dt_bias, 0u);
		CudaStageTensorsAdd(t, "kda_norm", "bf16", (uint64_t)c->kda_dim * sizeof(uint16_t), (const void **)&layer->kda_norm, 0u);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "kda_out", &layer->kda_out, c->hidden, kda_w);
	}
	if ( index < c->dense_layers )
	{
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "ffn_gate_up", &layer->ffn_gate_up, (uint64_t)2u * state->ffn_rows, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "ffn_down", &layer->ffn_down, c->hidden, state->ffn_rows);
	}
	else
	{
		CudaStageTensorsAdd(t, "router", "bf16", (uint64_t)c->experts * c->hidden * sizeof(uint16_t), (const void **)&layer->router, 0u);
		CudaStageTensorsAdd(t, "expert_bias", "f32", (uint64_t)c->experts * sizeof(float), (const void **)&layer->expert_bias, 0u);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "moe_w1", &layer->moe_w1, (uint64_t)c->local_experts * c->moe_inter, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "moe_w3", &layer->moe_w3, (uint64_t)c->local_experts * c->moe_inter, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, t, index, "moe_w2", &layer->moe_w2, (uint64_t)c->local_experts * c->hidden, c->moe_inter);
		CudaStageTensorsAdd(t, "shared_gate_up", "bf16", (uint64_t)2u * c->shared_rows * c->hidden * sizeof(uint16_t), (const void **)&layer->shared_gate_up, 0u);
		CudaStageTensorsAdd(t, "shared_down", "bf16", (uint64_t)c->shared_rows * c->hidden * sizeof(uint16_t), (const void **)&layer->shared_down, 0u);
	}
	return status;
}

static inline SparkStatus LingArrangeFn(void *model)
{
	LingState *state = (LingState *)model;
	const LingConfig *c = LingCfg(state);
	uint32_t attention = 0u, kda = 0u;
	for ( uint32_t i = 0u; i < c->layers; ++i )
		if ( LingIsAttnLayer(c, i) ) state->layers[i].kv_index = attention++;
		else state->layers[i].recurrent_index = kda++;
	return SPARK_STATUS_OK;
}

static inline uint32_t LingRecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const LingState *s = (const LingState *)model;
	const uint32_t kl = LingKdaLayers(LingCfg(s));
	parts[0] = (CudaStageRecurrent){ s->kda_state, s->kda_state_bytes, kl };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->kda_window, s->kda_window_bytes, kl };
	return 2u;
}

static inline uint32_t LingReportFieldsFn(const void *model, CudaStageReportField *fields)
{ const LingState *s = (const LingState *)model; return CudaStageStandardReport(LingBaseC(s), fields, s->ffn_rows, s->expert_first); }

static inline void LingLaneSharedCopy(void *to, const void *from)
{
	LingState *d = (LingState *)to; const LingState *s = (const LingState *)from;
	d->kda_state = s->kda_state; d->kda_window = s->kda_window; d->pack.base.kv_error = s->pack.base.kv_error;
}

static inline void LingInitSpec(CudaStageKvViewDesc kv[1], SparkGpuStageSpec *spec, const LingConfig *c)
{
	const uint32_t sb = LingKvSlotBytes(c);
	kv[0] = (CudaStageKvViewDesc){ 0u, LingAttnLayers(c), 0u, c->page_slots, c->page_slots * sb, sb, 0u, offsetof(LingState, kv_views), 0 };
	*spec = (SparkGpuStageSpec){
		c->tag, c->report_tag, c, c->tp_degree, c->hidden, c->vocab, c->layers, c->norm_epsilon,
		LG_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(LingState), SPARK_STATUS_OK, kv, 1u,
		LingAccepts, 0, LingConfigFn, LingShapeFn, LingPlan, LingHeadFn, 0, LingLayerTensorsFn, 0, 0,
		LingArrangeFn, 0, 0, LingRecurrentPartsFn, LingReportFieldsFn, 0, 0, LingLaneSharedCopy, 0, 0
	};
}

#define LING_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, PREFIX##Open, 1u, LingInitSpec, CFG) \
	SPARK_GPU_STAGE_DEFINE_INTERFACE(INTERFACE_FN, TAG_STR, NAME_STR, "official", PREFIX##Open, LingStep, LingStepBegin, \
		LingStepLayer, LingStepEnd, LingFrame, .lane = SparkGpuStageLane, .keep_rows = LingKeepRows)
