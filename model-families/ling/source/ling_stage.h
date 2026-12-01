#pragma once

#include <math.h>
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
#include "inference/kernels/attn.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/formats/fp8.h"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/linear_attn.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/project_chain.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/gemm.cuh"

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
	uint32_t kda_heads, kda_dim, kda_rank, conv;
	uint32_t mla_heads, nope, rope, value_dim, latent, q_lora;
	uint32_t gqa_heads, gqa_kv_heads, gqa_head_dim;
	uint32_t experts, local_experts, top_k, groups, topk_groups;
	uint32_t moe_inter, shared_rows, verify_rows, page_slots, attention;
	uint32_t norm_round_first, kda_doubled_beta, kda_conv_rounded_sum;
	uint32_t kda_norm_round_once, ffn_silu_rounded, expert_weight_after_down;
	float kda_lower_bound, rope_theta, route_scale, norm_epsilon;
	LingLayerLimitFn routed_limit;
	LingLayerLimitFn shared_limit;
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
static inline uint32_t LingTileShift(uint32_t tile_m) { return tile_m == 64u ? 6u : (tile_m == 32u ? 5u : 4u); }
static inline uint32_t LingPersistentBlocks(uint32_t sms, uint32_t sh) { return sh <= 49152u ? sms * 2u : sms; }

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

#ifdef __cplusplus
#define LG_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define LG_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
LG_STATIC_ASSERT(sizeof(LingMultiDensePlan) == 112u && alignof(LingMultiDensePlan) == 8u &&
	offsetof(LingMultiDensePlan, weight) == 24u && offsetof(LingMultiDensePlan, out_bf16) == 48u &&
	offsetof(LingMultiDensePlan, out_f32) == 72u && offsetof(LingMultiDensePlan, out_dim) == 96u,
	"LingMultiDensePlan matches skl2 blob[112, 8] ABI");

typedef struct LingWeight { const void *weight; const float *scale; } LingWeight;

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
	const void *out_w, const float *out_s, uint16_t *output, uint32_t rows, uint32_t k_dim, uint32_t n_dim, uint32_t mode, float eps, SparkGpuStream stream)
{
	const bool is_fp8 = out_s != 0;
	const uint32_t chunks = is_fp8 ? (k_dim >> 4u) : (k_dim >> 3u);
	const uint32_t lanes = is_fp8 ? (chunks >= 32u ? 32u : 16u) : 32u;
	uint32_t id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r1;
	uint32_t rg = 1u, cpg = 2u;
	if ( is_fp8 )
	{
		rg = rows == 1u ? 1u : 4u;
		id = lanes == 16u ? (rg == 1u ? (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l16_r1 : (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l16_r4) :
			(rg == 1u ? (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l32_r1 : (uint32_t)LINGSKL2_ling_staged_gate_out_fp8_l32_r4);
	}
	else if ( rows == 1u )
		id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r1;
	else if ( rows <= 4u )
	{
		rg = 4u;
		id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r4;
	}
	else
	{
		rg = 8u;
		cpg = 1u;
		id = (uint32_t)LINGSKL2_ling_staged_gate_out_bf16_l32_r8;
	}
	const uint32_t cols = (LG_THREADS / lanes) * cpg;
	const SparkGpuArg a[11] =
	{
		SparkGpuArgP(primary), SparkGpuArgP(gate), SparkGpuArgP(norm_w), SparkGpuArgP(out_w), SparkGpuArgP(out_s), SparkGpuArgP(output),
		SparkGpuArgU32(rows), SparkGpuArgU32(k_dim), SparkGpuArgU32(n_dim), SparkGpuArgU32(mode), SparkGpuArgF32(eps)
	};
	return LingSkl2LaunchArgs(id, (n_dim + cols - 1u) / cols, (rows + rg - 1u) / rg, 1u, LG_THREADS, 1u, 0u, stream, a, 11u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline LmScaleTensor LingScaleOf(LingWeight weight, uint32_t groups, uint32_t rows, uint32_t input_dimension)
{
	return weight.scale != 0 ? LmScaleTensorBuild(weight.scale, LM_SCALE_ENCODING_F32, groups, rows, input_dimension, 1u, LG_FP8_BLOCK) : LmScaleTensorNone();
}

static inline int32_t LingLinearBf16Ex(const LingConfig *c, const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
		LmWeightPrefetchNote(stream, weight, (uint64_t)output_dimension * input_dimension * sizeof(uint16_t));
	if ( exact == 0u && (prefill_wave || rows > LM_SKINNY_ROWS_WIDE) && output_dimension <= 8u && destination_f32 == 0 && input_dimension == c->hidden )
	{
		return LingSkl2_ling_small_n_proj_128(rows, 1u, 1u, 0u, 1u, stream,
			weight, source, destination, rows, input_dimension, output_dimension) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( prefill_wave )
		return LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension,
			output_dimension, 0u, 0u, step->multiprocessors, stream);
	return LmDenseRowsC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
		exact, step->multiprocessors, stream);
}

static inline int32_t LingLinearBf16(const LingConfig *c, const uint16_t *weight, const uint16_t *source, uint16_t *destination,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	return LingLinearBf16Ex(c, weight, source, destination, (float *)0, rows, input_dimension, output_dimension, step, stream);
}

static inline int32_t LingLinearWeight(LingWeight weight, const uint16_t *source, uint16_t *destination, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	if ( weight.scale != 0 )
	{
		if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
			LmWeightPrefetchNote(stream, weight.weight, (uint64_t)output_dimension * input_dimension);
		if ( prefill_wave )
			return LmStreamGemmDenseC(LM_FMT_FP8, weight.weight, LingScaleOf(weight, 1u, output_dimension, input_dimension), source, destination, (float *)0,
				rows, input_dimension, output_dimension, 0u, 0u, step->multiprocessors, stream);
		return LmDenseRowsC(LM_FMT_FP8, weight.weight, LingScaleOf(weight, 1u, output_dimension, input_dimension), source, destination, (float *)0, rows,
			input_dimension, output_dimension, exact, step->multiprocessors, stream);
	}
	if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
		LmWeightPrefetchNote(stream, weight.weight, (uint64_t)output_dimension * input_dimension * sizeof(uint16_t));
	if ( prefill_wave )
		return LmStreamGemmDenseC(LM_FMT_BF16, weight.weight, LmScaleTensorNone(), source, destination, (float *)0, rows, input_dimension,
			output_dimension, 0u, 0u, step->multiprocessors, stream);
	return LmDenseRowsC(LM_FMT_BF16, weight.weight, LmScaleTensorNone(), source, destination, (float *)0, rows, input_dimension,
		output_dimension, exact, step->multiprocessors, stream);
}

static inline int32_t LingLaunchMultiDenseTile(uint32_t tm, uint32_t tn, const LingMultiDensePlan *plan, const uint16_t *source,
	uint32_t rows, uint32_t K, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t sh = 3u * (tm + tn) * 128u;
	const uint32_t id = (tm == 64u && tn == 128u) ? (uint32_t)LINGSKL2_ling_multi_dense_mma_64x128 :
		(tm == 64u ? (uint32_t)LINGSKL2_ling_multi_dense_mma_64x64 : (uint32_t)LINGSKL2_ling_multi_dense_mma_32x64);
	const SparkGpuArg a[4] =
	{
		SparkGpuArgBuf(plan, 112u, 8u), SparkGpuArgP(source), SparkGpuArgU32(rows), SparkGpuArgU32(K)
	};
	return LingSkl2LaunchArgs(id, LingPersistentBlocks(sms, sh), 1u, 1u, 256u, 1u, sh, stream, a, 4u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t LingLaunchMultiDenseBf16(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows,
	uint32_t K, uint32_t sms, SparkGpuStream stream)
{
	if ( count < 2u || count > 3u || (K & 63u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	uint32_t n128 = 0u;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( targets[i].output_dimension <= 8u || (targets[i].output_dimension & 1u) != 0u )
			return LM_LAUNCH_ERR_SHAPE;
		n128 += (targets[i].output_dimension + 127u) / 128u;
	}
	const bool use_128 = rows >= 256u && ((rows + 63u) / 64u) * n128 >= sms;
	const uint32_t tile_n = use_128 ? 128u : 64u;
	LingMultiDensePlan plan;
	memset(&plan, 0, sizeof(plan));
	plan.count = count;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		plan.weight[i] = (const uint16_t *)targets[i].weight;
		plan.out_bf16[i] = targets[i].output_bf16;
		plan.out_f32[i] = targets[i].output_f32;
		plan.out_dim[i] = targets[i].output_dimension;
		plan.tile_prefix[i + 1u] = plan.tile_prefix[i] + (targets[i].output_dimension + tile_n - 1u) / tile_n;
	}
	if ( use_128 ) return LingLaunchMultiDenseTile(64u, 128u, &plan, source, rows, K, sms, stream);
	return rows <= 32u ? LingLaunchMultiDenseTile(32u, 64u, &plan, source, rows, K, sms, stream) : LingLaunchMultiDenseTile(64u, 64u, &plan, source, rows, K, sms, stream);
}

static inline int32_t LingLinearMulti(const LingConfig *c, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source,
	uint32_t rows, uint32_t input_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	if ( !prefill_wave && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
		return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, source, rows, input_dimension, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
	if ( (prefill_wave || exact == 0u) && rows >= 32u && (input_dimension & 63u) == 0u )
	{
		LmSkinnyDenseTarget big[3];
		uint32_t small_idx[4];
		uint32_t big_count = 0u, small_count = 0u;
		bool can_fuse = true;
		for ( uint32_t i = 0u; i < count; ++i )
		{
			if ( targets[i].output_dimension <= 8u && targets[i].output_f32 == 0 && input_dimension == c->hidden && small_count < 4u )
				small_idx[small_count++] = i;
			else if ( big_count < 3u )
				big[big_count++] = targets[i];
			else
				can_fuse = false;
		}
		if ( can_fuse && big_count >= 2u )
		{
			const int32_t st = LingLaunchMultiDenseBf16(big, big_count, source, rows, input_dimension, step->multiprocessors, stream);
			if ( st == LM_LAUNCH_OK )
			{
				for ( uint32_t s = 0u; s < small_count; ++s )
				{
					const LmSkinnyDenseTarget *t = &targets[small_idx[s]];
					if ( LingLinearBf16Ex(c, (const uint16_t *)t->weight, source, t->output_bf16, t->output_f32, rows, input_dimension,
							t->output_dimension, step, stream) != LM_LAUNCH_OK )
						SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				}
				return LM_LAUNCH_OK;
			}
			if ( st != LM_LAUNCH_ERR_SHAPE )
				return st;
		}
	}
	for ( uint32_t index = 0u; index < count; ++index )
		if ( LingLinearBf16Ex(c, (const uint16_t *)targets[index].weight, source, targets[index].output_bf16, targets[index].output_f32, rows, input_dimension,
				targets[index].output_dimension, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t LingLinearMultiFp8(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *source, uint32_t rows, uint32_t input_dimension,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	if ( !prefill_wave && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		const int32_t status = LmSkinnyDenseMultiC(LM_FMT_FP8, targets, count, source, rows, input_dimension, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
	}
	for ( uint32_t index = 0u; index < count; ++index )
	{
		if ( exact == 0u && rows > LM_SKINNY_ROWS_WIDE )
			LmWeightPrefetchNote(stream, targets[index].weight, (uint64_t)targets[index].output_dimension * input_dimension);
		const int32_t st = prefill_wave ?
			LmStreamGemmDenseC(LM_FMT_FP8, targets[index].weight, targets[index].scale, source, targets[index].output_bf16, targets[index].output_f32, rows,
				input_dimension, targets[index].output_dimension, 0u, 0u, step->multiprocessors, stream) :
			LmDenseRowsC(LM_FMT_FP8, targets[index].weight, targets[index].scale, source, targets[index].output_bf16, targets[index].output_f32, rows,
				input_dimension, targets[index].output_dimension, exact, step->multiprocessors, stream);
		if ( st != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t LingExpertProjection(const LingConfig *c, const LmLocalExpertRoutes *routes, LingWeight weight, const uint16_t *source, uint16_t *destination,
	uint32_t down, uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, SparkGpuStream stream, bool force_stream)
{
	const LmWeightFormat fmt = weight.scale != 0 ? LM_FMT_FP8 : LM_FMT_BF16;
	const LmScaleTensor scale = LingScaleOf(weight, c->local_experts, output_dimension, input_dimension);
	if ( exact == 0u )
	{
		const uint32_t expected_local = (uint32_t)(((uint64_t)routes->routes * c->local_experts + c->experts - 1u) / c->experts);
		const bool use_stream = force_stream || ((c->local_experts == c->experts) ? (routes->rows >= 64u) : (routes->rows >= 32u));
		if ( use_stream )
		{
			const uint32_t stream_rows = expected_local > 0u ? expected_local : 1u;
			const int32_t launch = LmStreamGemmGroupedC(fmt, weight.weight, scale, source, destination, routes->group_row_offset,
				down != 0u ? (const uint32_t *)0 : routes->route_source_token, routes->local_experts, stream_rows, input_dimension,
				output_dimension, routes->multiprocessors, stream);
			if ( launch != LM_LAUNCH_ERR_SHAPE )
				return launch;
		}
	}
	return down != 0u ? LmLocalExpertsDownC(fmt, routes, weight.weight, scale, source, destination, input_dimension, output_dimension, stream, exact) :
		LmLocalExpertsUpC(fmt, routes, weight.weight, scale, source, destination, input_dimension, output_dimension, stream, exact);
}

static inline uint16_t *LingReplayQkv(LingState *state, const LingLayer *layer)
{
	const LingConfig *c = LingCfg(state);
	return state->replay_qkv + (uint64_t)layer->recurrent_index * c->verify_rows * LingKdaChannels(c);
}

static inline float *LingReplayRetention(LingState *state, const LingLayer *layer)
{
	const LingConfig *c = LingCfg(state);
	return state->replay_retention + (uint64_t)layer->recurrent_index * c->verify_rows * LingKdaWidth(c);
}

static inline float *LingReplayWriteGate(LingState *state, const LingLayer *layer)
{
	const LingConfig *c = LingCfg(state);
	return state->replay_write_gate + (uint64_t)layer->recurrent_index * c->verify_rows * LingKdaRankHeads(c);
}

static inline void LingLaunchKdaGates(LingState *state, const LingLayer *layer, uint32_t rows, bool replay, bool beta_fused, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t id = beta_fused ? (uint32_t)LINGSKL2_ling_kda_gates_beta_256 : (uint32_t)LINGSKL2_ling_kda_gates_64;
	const SparkGpuArg a[16] =
	{
		SparkGpuArgP(state->decay_logit), SparkGpuArgP(layer->kda_dt_bias), SparkGpuArgP(layer->kda_a_log),
		SparkGpuArgP(state->beta), SparkGpuArgP(layer->kda_beta), SparkGpuArgP(state->normed),
		SparkGpuArgP(state->retention), SparkGpuArgP(state->write_gate),
		SparkGpuArgP(replay ? LingReplayRetention(state, layer) : (float *)0),
		SparkGpuArgP(replay ? LingReplayWriteGate(state, layer) : (float *)0),
		SparkGpuArgU32(LingKdaWidth(c)), SparkGpuArgU32(LingKdaRankHeads(c)), SparkGpuArgU32(c->hidden), SparkGpuArgU32(rows),
		SparkGpuArgU32(c->kda_doubled_beta != 0u ? 1u : 0u), SparkGpuArgF32(c->kda_lower_bound)
	};
	(void)LingSkl2LaunchArgs(id, rows, 1u, 1u, beta_fused ? LG_THREADS : 64u, 1u, 0u, stream, a, 16u);
}

static inline SparkStatus LingKda(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const LingLayer *layer)
{
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, sequences = step->sequences;
	const uint32_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	const bool prefill_wave = CudaStagePrefillWave(step);
	const bool prefill_unified = CudaStagePrefillUnified(step);
	bool beta_fused = false;
	uint8_t *state_pool = state->kda_state + (uint64_t)layer->recurrent_index * base->slots * state->kda_state_bytes;
	uint16_t *window = state->kda_window + (uint64_t)layer->recurrent_index * base->slots * (state->kda_window_bytes / sizeof(uint16_t));
	if ( c->kda_rank != 0u )
	{
		const LmSkinnyDenseTarget targets[4] =
		{
			{ layer->kda_qkv.weight, state->qkv, (float *)0, kda_ch, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_beta, state->beta, (float *)0, kda_rh, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_f_a.weight, state->kda_low_f, (float *)0, c->kda_rank, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_g_a.weight, state->kda_low_g, (float *)0, c->kda_rank, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LingLinearMulti(c, targets, 4u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( !prefill_wave && rows <= 8u && c->kda_rank == 128u && layer->kda_f.scale == 0 && layer->kda_g.scale == 0 )
		{
			const uint32_t bx = (kda_w + 7u) / 8u;
			const SparkGpuError lr_err = rows == 1u ?
				LingSkl2_ling_kda_low_rank_pair_r1(bx, 2u, 1u, 0u, 1u, stream,
					layer->kda_f.weight, state->kda_low_f, state->decay_logit,
					layer->kda_g.weight, state->kda_low_g, state->kda_gate, rows, kda_w) :
				LingSkl2_ling_kda_low_rank_pair_r4(bx, (rows + 3u) / 4u, 2u, 0u, 1u, stream,
					layer->kda_f.weight, state->kda_low_f, state->decay_logit,
					layer->kda_g.weight, state->kda_low_g, state->kda_gate, rows, kda_w);
			if ( lr_err != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LingLinearWeight(layer->kda_f, state->kda_low_f, state->decay_logit, rows, c->kda_rank, kda_w, step, stream) != LM_LAUNCH_OK ||
			LingLinearWeight(layer->kda_g, state->kda_low_g, state->kda_gate, rows, c->kda_rank, kda_w, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( layer->kda_qkv.scale != 0 )
	{
		const LmSkinnyDenseTarget targets[3] =
		{
			{ layer->kda_qkv.weight, state->qkv, (float *)0, kda_ch, kda_ch, 0u, LingScaleOf(layer->kda_qkv, 1u, kda_ch, c->hidden) },
			{ layer->kda_f.weight, state->decay_logit, (float *)0, kda_w, kda_w, 0u, LingScaleOf(layer->kda_f, 1u, kda_w, c->hidden) },
			{ layer->kda_g.weight, state->kda_gate, (float *)0, kda_w, kda_w, 0u, LingScaleOf(layer->kda_g, 1u, kda_w, c->hidden) }
		};
		if ( LingLinearMultiFp8(targets, 3u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( kda_rh <= 8u )
			beta_fused = true;
		else if ( LingLinearBf16(c, layer->kda_beta, state->normed, state->beta, rows, c->hidden, kda_rh, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const LmSkinnyDenseTarget targets[4] =
		{
			{ layer->kda_qkv.weight, state->qkv, (float *)0, kda_ch, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_beta, state->beta, (float *)0, kda_rh, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_f.weight, state->decay_logit, (float *)0, kda_w, 0u, 0u, LmScaleTensorNone() },
			{ layer->kda_g.weight, state->kda_gate, (float *)0, kda_w, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LingLinearMulti(c, targets, 4u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const bool replay = c->verify_rows != 0u && step->commit == 0u;
	if ( step->commit == 0u && (c->verify_rows == 0u || rows > c->verify_rows) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( step->tree != 0u )
	{
		if ( replay && SparkGpuMemcpyAsync(LingReplayQkv(state, layer), state->qkv, (uint64_t)rows * kda_ch * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)LingSkl2_ling_kda_conv_split_serial_256(sequences, (kda_ch + LG_THREADS - 1u) / LG_THREADS, 1u, 0u, 1u, stream,
			window, step->recurrent_index, step->sequence_row_begin, 0,
			LingReplayQkv(state, layer), layer->kda_conv, state->query, state->key, state->value,
			kda_ch, kda_w, sequences, step->commit, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices, step->parent_rows);
		LingLaunchKdaGates(state, layer, rows, replay, beta_fused, stream);
	}
	else if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
	{
		const uint32_t conv_blocks = (kda_ch + LG_THREADS - 1u) / LG_THREADS;
		const uint32_t decay_blocks = (kda_w + LG_THREADS - 1u) / LG_THREADS;
		const uint32_t pflags = (beta_fused ? 2u : 0u) | (c->kda_conv_rounded_sum != 0u ? 4u : 0u) | (c->kda_doubled_beta != 0u ? 8u : 0u);
		(void)LingSkl2_ling_kda_prep_serial_256(sequences, conv_blocks + decay_blocks, 1u, 0u, 1u, stream,
			window, step->recurrent_index, step->sequence_row_begin, step->sequence_row_indices, state->qkv, layer->kda_conv,
			state->decay_logit, layer->kda_dt_bias, layer->kda_a_log, state->beta, layer->kda_beta, state->normed,
			state->query, state->key, state->value, state->retention, state->write_gate,
			replay ? LingReplayQkv(state, layer) : (uint16_t *)0, replay ? LingReplayRetention(state, layer) : (float *)0,
			replay ? LingReplayWriteGate(state, layer) : (float *)0, kda_ch, kda_w, kda_rh, c->hidden, sequences, rows, step->commit, pflags, c->kda_lower_bound);
	}
	else if ( prefill_unified && !replay && !beta_fused && step->sequence_row_indices == 0 && rows >= 32u )
	{
		const uint32_t conv_blks = (kda_ch + LG_THREADS - 1u) / LG_THREADS;
		const uint32_t gflags = (c->kda_conv_rounded_sum != 0u ? 1u : 0u) | (c->kda_doubled_beta != 0u ? 2u : 0u);
		(void)LingSkl2_ling_kda_conv_gates_prefill_256((rows + 31u) / 32u, conv_blks + 1u, 1u, 0u, 1u, stream,
			window, step->recurrent_index, state->qkv, layer->kda_conv, state->decay_logit, layer->kda_dt_bias, layer->kda_a_log,
			state->beta, state->query, state->key, state->value, state->retention, state->write_gate,
			kda_ch, kda_w, kda_rh, rows, gflags, c->kda_lower_bound);
		(void)LingSkl2_ling_kda_window_commit_256(conv_blks, 1u, 1u, 0u, 1u, stream,
			window, step->recurrent_index, state->qkv, kda_ch, rows);
	}
	else
	{
		(void)LingSkl2_ling_kda_conv_split_tiled_256(sequences, (kda_ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream,
			window, step->recurrent_index, step->sequence_row_begin, 0,
			state->qkv, layer->kda_conv, state->query, state->key, state->value, replay ? LingReplayQkv(state, layer) : (uint16_t *)0,
			kda_ch, kda_w, sequences, step->commit, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices);
		LingLaunchKdaGates(state, layer, rows, replay, beta_fused, stream);
	}
	const SparkGpuError delta_err = prefill_wave ?
		LmDeltaRuleChunkLaunchC(c->kda_dim, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index,
			step->sequence_row_begin, (const uint32_t *)0, state->query, state->key, state->value, state->retention, state->write_gate, state->kda_mixed,
			kda_rh, 1u, sequences, step->commit, step->sequence_row_indices, stream) :
		LmDeltaRuleLaunchC(c->kda_dim, step->rows, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index,
			step->sequence_row_begin, (const uint32_t *)0, state->query, state->key, state->value, state->retention, state->write_gate, state->kda_mixed,
			kda_rh, 1u, sequences, step->commit, step->sequence_row_indices, stream, step->tree != 0u ? step->state_loads : (const uint32_t *)0,
			step->tree != 0u ? step->state_saves : (const uint32_t *)0, step->tree != 0u ? state->kda_snapshots : (float *)0);
	if ( delta_err != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( kda_w <= 1024u && !prefill_wave && rows <= 8u && (layer->kda_out.scale == 0 || (kda_w % LG_FP8_BLOCK) == 0u) )
	{
		return LingLaunchStagedGateOut(state->kda_mixed, state->kda_gate, layer->kda_norm, layer->kda_out.weight, layer->kda_out.scale,
			state->partial, rows, kda_w, c->hidden, c->kda_norm_round_once != 0u ? 1u : 0u, c->norm_epsilon, stream);
	}
	const uint32_t total_heads = rows * kda_rh;
	const SparkGpuError ng_err = c->kda_norm_round_once != 0u ?
		LingSkl2_ling_kda_norm_gate_once_128((total_heads + 3u) / 4u, 1u, 1u, 0u, 1u, stream, state->kda_mixed, state->kda_gate, layer->kda_norm, kda_rh, c->norm_epsilon, rows) :
		LingSkl2_ling_kda_norm_gate_128((total_heads + 3u) / 4u, 1u, 1u, 0u, 1u, stream, state->kda_mixed, state->kda_gate, layer->kda_norm, kda_rh, c->norm_epsilon, rows);
	if ( ng_err != SPARK_GPU_SUCCESS ||
		LingLinearWeight(layer->kda_out, state->kda_mixed, state->partial, rows, kda_w, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct LingMlaScanCtx
{
	LingGqaPrefillSeqPlan *plan;
	SparkKvShard shard;
	uint32_t degree;
	uint32_t total_ctx_sum;
} LingMlaScanCtx;

static inline void LingOnMlaPrefillRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	LingMlaScanCtx *x = (LingMlaScanCtx *)vctx;
	LingGqaPrefillSeqPlan *p = x->plan;
	const uint32_t peer_keys = (x->degree > 1u && old_ctx != 0u) ? SparkKvShardGatherKeys(x->shard, old_ctx) : 0u;
	p->seq_id[s] = seq_id;
	p->row_begin[s] = r0;
	p->row_len[s] = len;
	p->old_ctx[s] = old_ctx;
	p->prior_off[s] = p->total_prior;
	p->peer_off[s] = p->total_peer;
	p->peer_keys[s] = peer_keys;
	p->ctx_off[s] = x->total_ctx_sum;
	p->total_prior += old_ctx;
	p->total_peer += peer_keys;
	x->total_ctx_sum += old_ctx + len;
}

static inline SparkStatus LingMla(LingState *state, const LingLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, degree = base->tp_degree, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t mla_rh = LingMlaRankHeads(c), qk_dim = LingQkDim(c), slot = LingSlot(c), rec = LingRecord(c);
	const uint32_t kv_slot_bytes = LingKvSlotBytes(c), kv_page_bytes = c->page_slots * kv_slot_bytes;
	const bool prefill_wave = CudaStagePrefillWave(step);
	const uint32_t force_mma = prefill_wave ? 1u : 0u;
	const uint64_t query_stride = (uint64_t)rows * mla_rh * slot;
	const uint64_t unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t);
	const uint64_t record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * mla_rh * rec + record_unit - 1u) / record_unit * record_unit;
	const LmKvShardView *view = &state->kv_views[layer->kv_index];
	const float scale = 1.0f / sqrtf((float)qk_dim);
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > state->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( c->q_lora != 0u )
	{
		if ( layer->mla_q_a.scale != 0 && layer->mla_kv_a.scale != 0 )
		{
			const LmSkinnyDenseTarget targets[2] =
			{
				{ layer->mla_q_a.weight, state->mla_q_resid, (float *)0, c->q_lora, c->q_lora, 0u, LingScaleOf(layer->mla_q_a, 1u, c->q_lora, c->hidden) },
				{ layer->mla_kv_a.weight, state->mla_kv, (float *)0, slot, slot, 0u, LingScaleOf(layer->mla_kv_a, 1u, slot, c->hidden) }
			};
			if ( LingLinearMultiFp8(targets, 2u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ||
				LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LingLinearWeight(layer->mla_q_a, state->normed, state->mla_q_resid, rows, c->hidden, c->q_lora, step, stream) != LM_LAUNCH_OK ||
			LingLinearWeight(layer->mla_kv_a, state->normed, state->mla_kv, rows, c->hidden, slot, step, stream) != LM_LAUNCH_OK ||
			LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const SparkGpuError qn_err = c->norm_round_first != 0u ?
			LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->mla_q_resid, 0, layer->mla_q_norm, 0, state->mla_q_resid, c->q_lora, c->q_lora, c->norm_epsilon) :
			LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->mla_q_resid, 0, layer->mla_q_norm, 0, state->mla_q_resid, c->q_lora, c->q_lora, c->norm_epsilon);
		if ( qn_err != SPARK_GPU_SUCCESS ||
			LingLinearWeight(layer->mla_q_b, state->mla_q_resid, state->mla_q, rows, c->q_lora, mla_rh * qk_dim, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( layer->mla_q.scale != 0 && layer->mla_kv_a.scale != 0 )
	{
		const LmSkinnyDenseTarget targets[2] =
		{
			{ layer->mla_q.weight, state->mla_q, (float *)0, mla_rh * qk_dim, mla_rh * qk_dim, 0u, LingScaleOf(layer->mla_q, 1u, mla_rh * qk_dim, c->hidden) },
			{ layer->mla_kv_a.weight, state->mla_kv, (float *)0, slot, slot, 0u, LingScaleOf(layer->mla_kv_a, 1u, slot, c->hidden) }
		};
		if ( LingLinearMultiFp8(targets, 2u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK ||
			LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( layer->mla_q.scale == 0 && layer->mla_kv_a.scale == 0 )
	{
		const LmSkinnyDenseTarget targets[3] =
		{
			{ layer->mla_q.weight, state->mla_q, (float *)0, mla_rh * qk_dim, 0u, 0u, LmScaleTensorNone() },
			{ layer->mla_kv_a.weight, state->mla_kv, (float *)0, slot, 0u, 0u, LmScaleTensorNone() },
			{ layer->mla_gate, state->mla_gate, (float *)0, mla_rh, 0u, 0u, LmScaleTensorNone() }
		};
		if ( LingLinearMulti(c, targets, 3u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LingLinearWeight(layer->mla_q, state->normed, state->mla_q, rows, c->hidden, mla_rh * qk_dim, step, stream) != LM_LAUNCH_OK ||
		LingLinearWeight(layer->mla_kv_a, state->normed, state->mla_kv, rows, c->hidden, slot, step, stream) != LM_LAUNCH_OK ||
		LingLinearBf16(c, layer->mla_gate, state->normed, state->mla_gate, rows, c->hidden, mla_rh, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmPerHeadProjectChainLaunchC(c->nope, c->latent, qk_dim, 0u, slot, state->mla_q, layer->mla_uk, state->mla_query, mla_rh, rows, stream, exact, force_mma) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	LingGqaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	LingMlaScanCtx scan = { &plan, view->shard, degree, 0u };
	bool plan_ok = false;
	if ( prefill_wave )
		plan_ok = CudaStageScanPrefillRunsC(step, LG_PREFILL_MAX_SEQS, &plan.count, LingOnMlaPrefillRun, &scan);
	const uint32_t kv_pack_units = (degree > 1u && plan.total_peer != 0u) ?
		(uint32_t)(((uint64_t)plan.total_peer * kv_slot_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes;
	const uint64_t kv_all_bytes = (uint64_t)scan.total_ctx_sum * kv_slot_bytes;
	const uint64_t recv_cap_bytes = (uint64_t)degree * state->partial_stride * sizeof(float);
	const uint64_t gathered_cap_bytes = (uint64_t)degree * base->max_rows * mla_rh * slot * sizeof(uint16_t);
	const bool use_kv_gather = plan_ok && kv_all_bytes <= recv_cap_bytes && kv_rank_stride <= recv_cap_bytes &&
		(uint64_t)degree * kv_rank_stride <= gathered_cap_bytes;
	const float log2_theta = log2f(c->rope_theta);
	const uint32_t round_f = c->norm_round_first != 0u ? 1u : 0u;
	if ( use_kv_gather )
	{
		uint16_t *kv_all = (uint16_t *)state->attn_received;
		const uint32_t use_seq_row = plan.count == 1u ? 1u : 0u;
		for ( uint32_t s = 0u; s < plan.count; ++s )
		{
			if ( LingSkl2_ling_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, step->sequence_of_row,
					plan.seq_id[s], use_seq_row, plan.ctx_off[s], plan.old_ctx[s] + plan.row_len[s],
					state->gather_offset, state->gather_total_ctx) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( mla_rh <= 7u && (c->rope / 2u) <= 32u )
			(void)LingSkl2_ling_mla_prep_store_local_fast_256(rows, 1u, 1u, 0u, 1u, stream,
				state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->sequence_of_row, view, state->mla_query, kv_all,
				state->gather_offset, state->gather_total_ctx, mla_rh, qk_dim, c->nope, round_f, c->norm_epsilon, log2_theta);
		else
			(void)LingSkl2_ling_mla_prep_store_local_256(mla_rh + 1u, rows, 1u, 0u, 1u, stream,
				state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->sequence_of_row, view, state->mla_query, kv_all,
				state->gather_offset, state->gather_total_ctx, mla_rh, qk_dim, c->nope, round_f, c->norm_epsilon, log2_theta);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( CudaStageLaunched() != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				for ( uint32_t s = 0u; s < plan.count; ++s )
				{
					if ( plan.peer_keys[s] == 0u ) continue;
					if ( LingSkl2_ling_mla_pack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
							view, step->sequence_of_row, state->attn_send, plan.seq_id[s], use_seq_row,
							plan.old_ctx[s], plan.ctx_off[s], plan.peer_off[s], plan.peer_keys[s]) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, state->attn_send, state->mla_gathered);
				if ( status != SPARK_STATUS_OK )
					return status;
				for ( uint32_t s = 0u; s < plan.count; ++s )
				{
					if ( plan.peer_keys[s] == 0u ) continue;
					if ( LingSkl2_ling_mla_unpack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, degree, 1u, 0u, 1u, stream,
							view->shard.degree, view->shard.grain, state->mla_gathered, kv_rank_stride, kv_all,
							plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.ctx_off[s], plan.peer_off[s], plan.peer_keys[s]) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			else
			{
				for ( uint32_t s = 0u; s < plan.count; ++s )
				{
					if ( plan.old_ctx[s] == 0u ) continue;
					if ( LingSkl2_ling_mla_direct_prior_kv_128((plan.old_ctx[s] + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
							view, step->sequence_of_row, kv_all, plan.seq_id[s], use_seq_row,
							plan.old_ctx[s], plan.ctx_off[s]) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
		}
		const SparkKvShard flat_shard = { 1u, 0u, 1u };
		LmKvShardGatherAllView all_view;
		if ( LmKvShardGatherAllViewInitC(&all_view, c->page_slots, 1u, view->pages, flat_shard, (const uint8_t *)kv_all, kv_all_bytes,
				state->gather_offset, state->gather_total_ctx) != 0 )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint64_t local_partial_stride = (uint64_t)rows * mla_rh * rec;
		LmWeightPrefetchNote(stream, layer->mla_uv, (uint64_t)mla_rh * c->value_dim * c->latent * sizeof(uint16_t));
		for ( uint32_t s = 0u; s < plan.count; ++s )
		{
			const uint32_t r0 = plan.row_begin[s], rlen = plan.row_len[s];
			if ( LmLatentGatherPrefillLaunchC(c->page_slots, kv_page_bytes, kv_slot_bytes, c->latent, c->rope, LmKvShardGatherAllToAnyView(all_view),
					state->mla_query + (uint64_t)r0 * mla_rh * slot, mla_rh,
					step->sequence_of_row + r0, step->context_length, step->positions + r0, scale,
					state->attn_send + (uint64_t)r0 * mla_rh * rec, rlen, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( LmLatentShardMergeLaunchC(c->latent, state->attn_send, local_partial_stride, 1u, mla_rh, state->mla_latent, rows, stream, (const float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		(void)LingSkl2_ling_mla_prep_store_256(mla_rh + 1u, rows, 1u, 0u, 1u, stream,
			state->mla_q, state->mla_kv, layer->mla_kv_norm, step->positions, step->tree != 0u ? step->slots : step->positions,
			step->sequence_of_row, view, state->mla_query, mla_rh, qk_dim, c->nope, round_f, c->norm_epsilon, log2_theta);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( CudaStageLaunched() != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, mla_rh * slot, state->mla_query, state->mla_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		const LmKvAnyView any_view = LmKvShardToAnyView(*view);
		const SparkGpuError attn_err = (rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS && step->commit != 0u &&
			(mla_rh * degree) % LM_LATENT_SHARD_QUERIES == 0u) ?
			LmLatentShardPrefillRowsLaunchC(c->page_slots, kv_page_bytes, kv_slot_bytes, c->latent, c->rope, 1u, any_view,
				state->mla_gathered, query_stride, mla_rh, mla_rh * view->shard.degree, step->sequence_of_row, step->context_length,
				step->positions, scale, state->attn_send, partial_stride, rows, 1u, 0u, stream, LmLatentShardDenseC(mla_rh, 0, 0)) :
			LmLatentShardAttendHeadsLaunchC(c->page_slots, kv_page_bytes, kv_slot_bytes, c->latent, c->rope, any_view,
				state->mla_gathered, query_stride, mla_rh, mla_rh * view->shard.degree, step->sequence_of_row, step->context_length,
				step->positions, (const uint32_t *)0, 0u, 0u, scale, state->attn_send, partial_stride, mla_rh, 1u, rows, stream,
				(const uint32_t *)0, (const uint32_t *)0, 4u,
				step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
				step->tree != 0u ? step->slot_offsets : (const uint32_t *)0);
		if ( attn_err != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->attn_send, state->attn_received);
		if ( status != SPARK_STATUS_OK )
			return status;
		LmWeightPrefetchNote(stream, layer->mla_uv, (uint64_t)mla_rh * c->value_dim * c->latent * sizeof(uint16_t));
		if ( LmLatentShardMergeLaunchC(c->latent, state->attn_received, partial_stride, degree, mla_rh, state->mla_latent, rows, stream, (const float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( LmPerHeadProjectChainLaunchC(c->latent, c->value_dim, c->latent, 0u, c->value_dim, state->mla_latent, layer->mla_uv, state->mla_value, mla_rh, rows, stream, exact, force_mma) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( mla_rh * c->value_dim <= 1024u && !prefill_wave && rows <= 8u && (layer->mla_out.scale == 0 || ((mla_rh * c->value_dim) % LG_FP8_BLOCK) == 0u) )
	{
		return LingLaunchStagedGateOut(state->mla_value, state->mla_gate, (const uint16_t *)0, layer->mla_out.weight, layer->mla_out.scale,
			state->partial, rows, mla_rh * c->value_dim, c->hidden, 2u, 0.0f, stream);
	}
	const uint32_t mla_total_heads = rows * mla_rh;
	if ( LingSkl2_ling_mla_head_gate_128((mla_total_heads + 7u) / 8u, 1u, 1u, 0u, 1u, stream, state->mla_value, state->mla_gate, mla_total_heads, c->value_dim) != SPARK_GPU_SUCCESS ||
		LingLinearWeight(layer->mla_out, state->mla_value, state->partial, rows, mla_rh * c->value_dim, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct LingGqaScanCtx
{
	LingGqaPrefillSeqPlan *plan;
	SparkKvShard shard;
	uint32_t degree;
	uint32_t max_chunks;
} LingGqaScanCtx;

static inline void LingOnGqaPrefillRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	LingGqaScanCtx *x = (LingGqaScanCtx *)vctx;
	LingGqaPrefillSeqPlan *p = x->plan;
	const uint32_t peer_keys = (x->degree > 1u && old_ctx != 0u) ? SparkKvShardGatherKeys(x->shard, old_ctx) : 0u;
	const uint32_t nc = (old_ctx + len + 511u) / 512u;
	p->seq_id[s] = seq_id;
	p->row_begin[s] = r0;
	p->row_len[s] = len;
	p->old_ctx[s] = old_ctx;
	p->prior_off[s] = p->total_prior;
	p->peer_off[s] = p->total_peer;
	p->peer_keys[s] = peer_keys;
	p->total_prior += old_ctx;
	p->total_peer += peer_keys;
	if ( nc > x->max_chunks ) x->max_chunks = nc;
}

static inline SparkStatus LingGqa(LingState *state, const LingLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, degree = base->tp_degree;
	const uint32_t gqa_rf = LingGqaRankFused(c), gqa_rw = LingGqaRankWidth(c), gqa_w = LingGqaWidth(c), slot = LingSlot(c);
	const bool prefill_wave = CudaStagePrefillWave(step);
	const uint64_t unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t);
	const uint64_t record_unit = unit_bytes / sizeof(float);
	const uint64_t partial_stride = ((uint64_t)rows * LmGqaShardRecordFloats(c->gqa_heads, c->gqa_head_dim, degree) + record_unit - 1u) /
		record_unit * record_unit;
	const LmKvShardView *view = &state->kv_views[layer->kv_index];
	const float scale = 1.0f / sqrtf((float)c->gqa_head_dim);
	SparkStatus status;
	if ( base->kv_attached == 0u || partial_stride > state->partial_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const LmSkinnyDenseTarget targets[2] =
	{
		{ layer->gqa_qkv, state->gqa_local, (float *)0, gqa_rf, 0u, 0u, LmScaleTensorNone() },
		{ layer->gqa_gate, state->gqa_gate, (float *)0, gqa_rw, 0u, 0u, LmScaleTensorNone() }
	};
	if ( LingLinearMulti(c, targets, 2u, state->normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, gqa_rf, state->gqa_local, state->gqa_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t rank_heads = c->gqa_heads / degree;
	const uint32_t group = c->gqa_heads / c->gqa_kv_heads;
	const uint32_t q_first = base->tp_rank * rank_heads;
	const uint32_t kv_first = q_first / group;
	const uint32_t local_kvh = ((q_first + rank_heads - 1u) / group) - kv_first + 1u;
	LingGqaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	LingGqaScanCtx scan = { &plan, view->shard, degree, 1u };
	bool plan_ok = false;
	if ( prefill_wave && c->gqa_head_dim == 128u && (group % rank_heads == 0u || rank_heads % group == 0u) )
		plan_ok = CudaStageScanPrefillRunsC(step, LG_PREFILL_MAX_SEQS, &plan.count, LingOnGqaPrefillRun, &scan);
	const uint64_t kv_slot_bytes = (uint64_t)2u * c->gqa_head_dim * sizeof(uint16_t);
	const uint32_t a2a_units = (degree > 1u && plan.total_peer != 0u) ?
		(uint32_t)(((uint64_t)local_kvh * plan.total_peer * kv_slot_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
	const uint64_t prior_bytes = (uint64_t)local_kvh * plan.total_prior * kv_slot_bytes;
	const uint64_t send_cap_bytes = (uint64_t)degree * state->partial_stride * sizeof(float);
	const bool use_local_gqa = plan_ok && prior_bytes <= send_cap_bytes && (uint64_t)degree * a2a_stride_bytes <= send_cap_bytes;
	if ( c->gqa_head_dim == 128u && use_local_gqa )
	{
		uint16_t *kv_prior = (uint16_t *)state->attn_send;
		const uint32_t local_total_v = rank_heads * (c->gqa_head_dim >> 3u) + (slot >> 3u);
		const uint32_t use_seq_row = plan.count == 1u ? 1u : 0u;
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( LingSkl2_ling_gqa_prep_store_local_256((local_total_v + LG_THREADS - 1u) / LG_THREADS, rows, 1u, 0u, 1u, stream,
				state->gqa_gathered, step->positions, step->sequence_of_row, view, state->gqa_query, state->gqa_slot,
				rows, gqa_rf >> 3u, gqa_w >> 3u, c->gqa_kv_heads, q_first, rank_heads, kv_first, local_kvh) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				for ( uint32_t s = 0u; s < plan.count; ++s )
				{
					if ( plan.peer_keys[s] == 0u ) continue;
					if ( LingSkl2_ling_gqa_pack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, degree, 1u, 0u, 1u, stream,
							view, step->sequence_of_row, state->attn_send, plan.seq_id[s], use_seq_row,
							plan.old_ctx[s], plan.prior_off[s], plan.peer_off[s], plan.peer_keys[s],
							c->gqa_kv_heads, rank_heads, local_kvh, plan.total_peer, group, a2a_stride_bytes) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->attn_send, state->attn_received);
				if ( status != SPARK_STATUS_OK )
					return status;
				for ( uint32_t s = 0u; s < plan.count; ++s )
				{
					if ( plan.peer_keys[s] == 0u ) continue;
					if ( LingSkl2_ling_gqa_unpack_prior_kv_128((plan.peer_keys[s] + 3u) / 4u, degree, 1u, 0u, 1u, stream,
							view->shard.degree, view->shard.grain, state->attn_received, a2a_stride_bytes, kv_prior,
							plan.seq_id[s], use_seq_row, plan.old_ctx[s], plan.prior_off[s], plan.peer_off[s], plan.peer_keys[s],
							c->gqa_kv_heads, kv_first, local_kvh, plan.total_prior, plan.total_peer) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			else
			{
				for ( uint32_t s = 0u; s < plan.count; ++s )
				{
					if ( plan.old_ctx[s] == 0u ) continue;
					if ( LingSkl2_ling_gqa_direct_prior_kv_128((plan.old_ctx[s] + 3u) / 4u, local_kvh, 1u, 0u, 1u, stream,
							view, step->sequence_of_row, kv_prior, plan.seq_id[s], use_seq_row,
							plan.old_ctx[s], plan.prior_off[s], c->gqa_kv_heads, kv_first, local_kvh, plan.total_prior) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
		}
		const uint64_t chunk_bytes = (uint64_t)scan.max_chunks * rows * rank_heads * (c->gqa_head_dim + 2u) * sizeof(float);
		if ( scan.max_chunks > 1u && chunk_bytes <= send_cap_bytes )
		{
			for ( uint32_t s = 0u; s < plan.count; ++s )
			{
				if ( LingSkl2_ling_gqa_local_prefill_attn_chunked_64(rank_heads, (plan.row_len[s] + 15u) / 16u, scan.max_chunks, 0u, 1u, stream,
						state->gqa_query, kv_prior, state->gqa_slot, step->positions, state->gqa_gate,
						plan.row_begin[s], plan.row_len[s], plan.old_ctx[s], plan.prior_off[s], plan.total_prior,
						rows, rank_heads, q_first, group, kv_first, scan.max_chunks, scale, state->gqa_merged, state->attn_received) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			if ( LingSkl2_ling_gqa_local_prefill_merge_gate_128(rank_heads, rows, 1u, 0u, 1u, stream,
					state->attn_received, step->positions, state->gqa_gate, rows, rank_heads, scan.max_chunks, scale, state->gqa_merged) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			for ( uint32_t s = 0u; s < plan.count; ++s )
			{
				if ( LingSkl2_ling_gqa_local_prefill_attn_64(rank_heads, (plan.row_len[s] + 15u) / 16u, 1u, 0u, 1u, stream,
						state->gqa_query, kv_prior, state->gqa_slot, step->positions, state->gqa_gate,
						plan.row_begin[s], plan.row_len[s], plan.old_ctx[s], plan.prior_off[s], plan.total_prior,
						rows, rank_heads, q_first, group, kv_first, 1u, scale, state->gqa_merged, 0) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		if ( LingLinearBf16(c, layer->gqa_out, state->gqa_merged, state->partial, rows, gqa_rw, c->hidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	{
		const uint32_t total_v = (gqa_w + slot) >> 3u;
		if ( LingSkl2_ling_gqa_prep_store_256((total_v + LG_THREADS - 1u) / LG_THREADS, rows, 1u, 0u, 1u, stream,
				state->gqa_gathered, step->tree != 0u ? step->slots : step->positions, step->sequence_of_row, view, state->gqa_query,
				rows, gqa_rf >> 3u, gqa_w >> 3u, c->gqa_kv_heads) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	const uint32_t gqa_kv_slot_bytes = LingKvSlotBytes(c);
	if ( LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * gqa_kv_slot_bytes, gqa_kv_slot_bytes, c->gqa_kv_heads, c->gqa_head_dim, c->gqa_head_dim,
			LmKvShardToAnyView(*view), state->gqa_query, c->gqa_heads, step->sequence_of_row, step->context_length, step->positions, scale,
			state->attn_send, partial_stride, rows, stream, (const uint32_t *)0, 0u, 1u, 0u,
			step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
			step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)(partial_stride / record_unit), 0u, state->attn_send, state->attn_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( LmGqaShardMergeLaunchC(c->gqa_head_dim, state->attn_received, partial_stride, degree, c->gqa_heads, base->tp_rank, state->gqa_merged, rows, stream, (const float *)0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( gqa_rw <= 1024u && !prefill_wave && rows <= 8u )
		return LingLaunchStagedGateOut(state->gqa_merged, state->gqa_gate, (const uint16_t *)0, layer->gqa_out, (const float *)0,
			state->partial, rows, gqa_rw, c->hidden, 3u, 0.0f, stream);
	if ( LingSkl2_ling_output_gate_256(rows, 1u, 1u, 0u, 1u, stream, state->gqa_merged, state->gqa_gate, gqa_rw) != SPARK_GPU_SUCCESS ||
		LingLinearBf16(c, layer->gqa_out, state->gqa_merged, state->partial, rows, gqa_rw, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingDense(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const LingLayer *layer)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows;
	if ( LingLinearWeight(layer->ffn_gate_up, state->normed, state->gate_up, rows, c->hidden, 2u * state->ffn_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LingSkl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, state->gate_up, state->intermediate,
			state->ffn_rows, c->ffn_silu_rounded != 0u ? 1u : 0u, (float)INFINITY) != SPARK_GPU_SUCCESS ||
		LingLinearWeight(layer->ffn_down, state->intermediate, state->partial, rows, state->ffn_rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline void LingLaunchExactW1W3(LingState *state, const LingLayer *layer, const uint16_t *normed, uint32_t routes, float rlim, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t max_active = routes < c->local_experts ? routes : c->local_experts;
	const uint32_t threads = c->moe_inter <= 128u ? 128u : LG_THREADS;
	const uint32_t flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u);
	const bool is_fp8 = layer->moe_w1.scale != 0;
	const uint32_t cpg = is_fp8 ? ((c->moe_inter > 128u && routes <= 256u) ? 2u : 1u) : (c->moe_inter <= 128u ? 1u : 2u);
	const uint32_t cols = (threads / 32u) * cpg;
	uint32_t id = (uint32_t)LINGSKL2_ling_moe_exact_w1w3_bf16_128_c1;
	if ( is_fp8 )
		id = threads == 128u ? (uint32_t)LINGSKL2_ling_moe_exact_w1w3_fp8_128_c1 : (cpg == 2u ? (uint32_t)LINGSKL2_ling_moe_exact_w1w3_fp8_256_c2 : (uint32_t)LINGSKL2_ling_moe_exact_w1w3_fp8_256_c1);
	else if ( threads == 256u )
		id = (uint32_t)LINGSKL2_ling_moe_exact_w1w3_bf16_256_c2;
	const SparkGpuArg a[14] =
	{
		SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w1.scale), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(layer->moe_w3.scale),
		SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->active_experts), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
		SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
	};
	(void)LingSkl2LaunchArgs(id, (c->moe_inter + cols - 1u) / cols, max_active, 1u, threads, 1u, 0u, stream, a, 14u);
}

static inline void LingLaunchExactW2(LingState *state, const LingLayer *layer, uint32_t routes, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t max_active = routes < c->local_experts ? routes : c->local_experts;
	const bool is_fp8 = layer->moe_w2.scale != 0;
	const uint32_t chunks = is_fp8 ? (c->moe_inter / 16u) : (c->moe_inter / 8u);
	const uint32_t lanes = chunks >= 32u ? 32u : (chunks >= 16u ? 16u : 8u);
	const uint32_t cpg = is_fp8 ? ((c->moe_inter > 128u && routes <= 256u) ? 2u : 1u) : (c->moe_inter <= 128u ? 1u : 2u);
	const uint32_t cols = (LG_THREADS / lanes) * cpg;
	uint32_t id = (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l8_c1;
	if ( is_fp8 )
		id = lanes == 8u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_fp8_l8_c1 : (cpg == 2u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_fp8_l32_c2 : (uint32_t)LINGSKL2_ling_moe_exact_w2_fp8_l32_c1);
	else
		id = lanes == 32u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l32_c2 : (lanes == 16u ? (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l16_c1 : (uint32_t)LINGSKL2_ling_moe_exact_w2_bf16_l8_c1);
	const SparkGpuArg a[8] =
	{
		SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(layer->moe_w2.scale), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->active_experts),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden)
	};
	(void)LingSkl2LaunchArgs(id, (c->hidden + cols - 1u) / cols, max_active, 1u, LG_THREADS, 1u, 0u, stream, a, 8u);
}

static inline bool LingLaunchMmaW1W3(LingState *state, const LingLayer *layer, const uint16_t *normed, uint32_t expected_local, uint32_t sms, float rlim, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t mean = (expected_local + c->local_experts - 1u) / c->local_experts;
	const uint32_t tile_m = mean > 32u ? 64u : (mean > 16u ? 32u : 16u);
	const uint32_t flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u);
	if ( layer->moe_w1.scale != 0 )
	{
		if ( (c->hidden % 128u) == 0u && (c->moe_inter % 64u) == 0u && c->moe_inter <= 768u )
		{
			const uint32_t sh = 3u * (tile_m * 256u + 16384u);
			const uint32_t id = tile_m == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_fp8_m64 :
				(tile_m == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_fp8_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w1w3_fp8_m16);
			const SparkGpuArg a[15] =
			{
				SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w1.scale), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(layer->moe_w3.scale),
				SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up),
				SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
				SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
			};
			return LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
					state->group_row_offset, state->tile_prefix_up, LingTileShift(tile_m), c->moe_inter / 64u, c->local_experts) == SPARK_GPU_SUCCESS &&
				LingSkl2LaunchArgs(id, LingPersistentBlocks(sms, sh), 1u, 1u, 256u, 1u, sh, stream, a, 15u) == SPARK_GPU_SUCCESS;
		}
		return false;
	}
	if ( c->moe_inter == 80u && (c->hidden % 64u) == 0u )
	{
		const uint32_t sh = 2u * ((tile_m + 160u) * 128u + 16u);
		const uint32_t threads = tile_m == 64u ? 320u : 160u;
		const uint32_t id = tile_m == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_n80_m64 :
			(tile_m == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_n80_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w1w3_n80_m16);
		const SparkGpuArg a[13] =
		{
			SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight),
			SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
			SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
		};
		return LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
				state->group_row_offset, state->tile_prefix_up, LingTileShift(tile_m), 1u, c->local_experts) == SPARK_GPU_SUCCESS &&
			LingSkl2LaunchArgs(id, LingPersistentBlocks(sms, sh), 1u, 1u, threads, 1u, sh, stream, a, 13u) == SPARK_GPU_SUCCESS;
	}
	if ( (c->hidden % 64u) == 0u && (c->moe_inter % 64u) == 0u )
	{
		const uint32_t sh = 3u * (tile_m + 128u) * 128u;
		const uint32_t threads = tile_m == 16u ? 128u : 256u;
		const uint32_t id = tile_m == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_bf16_m64 :
			(tile_m == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w1w3_bf16_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w1w3_bf16_m16);
		const SparkGpuArg a[13] =
		{
			SparkGpuArgP(layer->moe_w1.weight), SparkGpuArgP(layer->moe_w3.weight), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight),
			SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
			SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(flags), SparkGpuArgF32(rlim)
		};
		return LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
				state->group_row_offset, state->tile_prefix_up, LingTileShift(tile_m), c->moe_inter / 64u, c->local_experts) == SPARK_GPU_SUCCESS &&
			LingSkl2LaunchArgs(id, LingPersistentBlocks(sms, sh), 1u, 1u, threads, 1u, sh, stream, a, 13u) == SPARK_GPU_SUCCESS;
	}
	return false;
}

static inline bool LingLaunchSolarW2AndFinalize(LingState *state, const LingLayer *layer, uint32_t rows, uint32_t routes, uint32_t sms, SparkGpuStream stream)
{
	const LingConfig *c = LingCfg(state);
	if ( c->moe_inter != 80u || (c->hidden % 64u) != 0u )
		return false;
	const uint32_t mean = (routes + c->local_experts - 1u) / c->local_experts;
	const uint32_t tile_m = mean > 32u ? 64u : (mean > 16u ? 32u : 16u);
	const uint32_t sh = (tile_m + 64u) * 160u;
	const uint32_t threads = tile_m == 16u ? 128u : 256u;
	const uint32_t id = tile_m == 64u ? (uint32_t)LINGSKL2_ling_moe_mma_w2_k80_m64 :
		(tile_m == 32u ? (uint32_t)LINGSKL2_ling_moe_mma_w2_k80_m32 : (uint32_t)LINGSKL2_ling_moe_mma_w2_k80_m16);
	const uint64_t full_bytes = (uint64_t)routes * c->hidden * sizeof(uint16_t);
	uint32_t slice_cols = c->hidden;
	if ( full_bytes > 16u * 1024u * 1024u )
	{
		const uint32_t raw_cols = ((uint32_t)((10u * 1024u * 1024u) / ((uint64_t)routes * sizeof(uint16_t))) / 256u) * 256u;
		slice_cols = raw_cols < 256u ? 256u : (raw_cols > c->hidden ? c->hidden : raw_cols);
	}
	uint32_t prev_cur_cols = 0u;
	for ( uint32_t col_begin = 0u; col_begin < c->hidden; col_begin += slice_cols )
	{
		const uint32_t cur_cols = c->hidden - col_begin < slice_cols ? c->hidden - col_begin : slice_cols;
		if ( cur_cols != prev_cur_cols )
		{
			if ( LingSkl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
					state->group_row_offset, state->tile_prefix_down, LingTileShift(tile_m), cur_cols / 64u, c->local_experts) != SPARK_GPU_SUCCESS )
				return false;
			prev_cur_cols = cur_cols;
		}
		const SparkGpuArg wa[9] =
		{
			SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
			SparkGpuArgP(state->tile_prefix_down), SparkGpuArgP(state->expert_out),
			SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(col_begin), SparkGpuArgU32(cur_cols)
		};
		if ( LingSkl2LaunchArgs(id, LingPersistentBlocks(sms, sh), 1u, 1u, threads, 1u, sh, stream, wa, 9u) != SPARK_GPU_SUCCESS ||
			LingSkl2_ling_moe_finalize_warp_slice_128((rows + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
				state->expert_out, state->route_packed_row, state->route_expert, state->route_weight,
				state->shared_out, state->partial, rows, c->local_experts, col_begin, cur_cols,
				c->hidden, c->expert_weight_after_down != 0u ? 1u : 0u) != SPARK_GPU_SUCCESS )
			return false;
	}
	return true;
}

static inline SparkStatus LingExperts(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const LingLayer *layer, uint32_t index)
{
	const LingConfig *c = LingCfg(state);
	const uint32_t rows = step->rows, routes = rows * c->top_k, exact = step->commit == 0u ? 1u : 0u;
	const uint16_t *normed = state->normed;
	const float routed_limit = c->routed_limit != 0 ? c->routed_limit(index) : 0.0f;
	const float shared_limit = c->shared_limit != 0 ? c->shared_limit(index) : 0.0f;
	const float rlim = routed_limit > 0.0f ? routed_limit : (float)INFINITY;
	const float slim = shared_limit > 0.0f ? shared_limit : (float)INFINITY;
	const LmSkinnyDenseTarget targets[2] =
	{
		{ layer->router, (uint16_t *)0, state->router_logits, c->experts, 0u, 0u, LmScaleTensorNone() },
		{ layer->shared_gate_up, state->shared_gate_up, (float *)0, 2u * c->shared_rows, 0u, 0u, LmScaleTensorNone() }
	};
	if ( LingLinearMulti(c, targets, 2u, normed, rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routes <= 32u )
	{
		if ( LingSkl2_ling_group_route_small_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, layer->expert_bias, rows,
				c->experts, c->groups, c->topk_groups, state->expert_first, c->local_experts,
				c->route_scale, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset,
				state->route_packed_row, state->route_source_token, state->packed_weight, state->active_experts) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t warps = LG_THREADS / LM_WARP_LANES;
		if ( LingSkl2_ling_group_topk_256((rows + warps - 1u) / warps, 1u, 1u, 0u, 1u, stream, state->router_logits,
				layer->expert_bias, rows, c->experts, c->groups, c->topk_groups, state->expert_first,
				c->local_experts, c->route_scale, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS ||
			LingSkl2_ling_route_build_256(1u, 1u, 1u, 0u, 1u, stream,
				state->route_expert, state->route_weight, routes, c->local_experts, c->top_k,
				state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_weight,
				state->route_global, state->active_experts) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const bool prefill_wave = CudaStagePrefillWave(step);
	const uint32_t fuse_shared_rows = c->local_experts < c->experts ? 8u : 4u;
	if ( !prefill_wave && rows <= fuse_shared_rows && (layer->moe_w1.scale == 0) == (layer->moe_w3.scale == 0) &&
		(layer->moe_w1.scale == 0) == (layer->moe_w2.scale == 0) )
	{
		const uint32_t w2_flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down != 0u ? 4u : 0u);
		if ( layer->moe_w1.scale != 0 )
		{
			if ( (c->hidden % LG_FP8_BLOCK) == 0u && (c->moe_inter % LG_FP8_BLOCK) == 0u )
			{
				const uint32_t dn_chunks = c->moe_inter / 16u;
				const uint32_t dn_lanes = dn_chunks >= 32u ? 32u : (dn_chunks >= 16u ? 16u : 8u);
				const uint32_t dn_groups = LG_THREADS / dn_lanes;
				const uint32_t dn_id = dn_lanes == 32u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_fp8_l32 :
					(dn_lanes == 16u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_fp8_l16 : (uint32_t)LINGSKL2_ling_moe_small_w2_fin_fp8_l8);
				LingLaunchExactW1W3(state, layer, normed, routes, rlim, stream);
				const SparkGpuArg da[15] =
				{
					SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(layer->moe_w2.scale), SparkGpuArgP(state->expert_act),
					SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight),
					SparkGpuArgP(state->shared_gate_up), SparkGpuArgP(layer->shared_down), SparkGpuArgP(state->partial),
					SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->shared_rows),
					SparkGpuArgU32(c->local_experts), SparkGpuArgU32(w2_flags), SparkGpuArgF32(slim)
				};
				return LingSkl2LaunchArgs(dn_id, (c->hidden + 2u * dn_groups - 1u) / (2u * dn_groups), rows, 1u, LG_THREADS, 1u, 0u, stream, da, 15u) == SPARK_GPU_SUCCESS
					? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
			}
		}
		else
		{
			const uint32_t dn_chunks = c->moe_inter / 8u;
			const uint32_t dn_lanes = dn_chunks >= 32u ? 32u : (dn_chunks >= 16u ? 16u : 8u);
			const uint32_t dn_groups = LG_THREADS / dn_lanes;
			const uint32_t dn_id = dn_lanes == 32u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_bf16_l32 :
				(dn_lanes == 16u ? (uint32_t)LINGSKL2_ling_moe_small_w2_fin_bf16_l16 : (uint32_t)LINGSKL2_ling_moe_small_w2_fin_bf16_l8);
			if ( c->local_experts == c->experts )
			{
				const uint32_t up_flags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u);
				(void)LingSkl2_ling_moe_packed_w1w3_bf16_256((c->moe_inter + 15u) / 16u, routes, 1u, 0u, 1u, stream,
					layer->moe_w1.weight, layer->moe_w3.weight, normed, state->packed_weight,
					state->route_global, state->route_source_token, state->group_row_offset, state->expert_act,
					c->hidden, c->moe_inter, c->local_experts, up_flags, rlim);
			}
			else
				LingLaunchExactW1W3(state, layer, normed, routes, rlim, stream);
			const SparkGpuArg da[15] =
			{
				SparkGpuArgP(layer->moe_w2.weight), SparkGpuArgP(0), SparkGpuArgP(state->expert_act),
				SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight),
				SparkGpuArgP(state->shared_gate_up), SparkGpuArgP(layer->shared_down), SparkGpuArgP(state->partial),
				SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->shared_rows),
				SparkGpuArgU32(c->local_experts), SparkGpuArgU32(w2_flags), SparkGpuArgF32(slim)
			};
			return LingSkl2LaunchArgs(dn_id, (c->hidden + 2u * dn_groups - 1u) / (2u * dn_groups), rows, 1u, LG_THREADS, 1u, 0u, stream, da, 15u) == SPARK_GPU_SUCCESS
				? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
		}
	}
	if ( LingSkl2_ling_silu_mul_limit_256(rows, 1u, 1u, 0u, 1u, stream, state->shared_gate_up, state->shared_act,
			c->shared_rows, c->ffn_silu_rounded != 0u ? 1u : 0u, slim) != SPARK_GPU_SUCCESS ||
		LingLinearBf16(c, layer->shared_down, state->shared_act, state->shared_out, rows, c->shared_rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const LmLocalExpertRoutes expert_routes = { state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down, rows, routes, c->top_k, c->local_experts, step->multiprocessors };
	const uint32_t expected_local = (uint32_t)(((uint64_t)routes * c->local_experts + c->experts - 1u) / c->experts);
	const bool use_exact_moe = !prefill_wave && (exact != 0u || (c->local_experts == c->experts ? (rows <= 64u) : (expected_local <= c->local_experts)));
	const bool use_solar_mma = exact == 0u && c->moe_inter == 80u && (prefill_wave || rows >= 256u);
	bool fused_up_done = false;
	if ( (layer->moe_w1.scale == 0) == (layer->moe_w3.scale == 0) )
	{
		if ( !use_exact_moe && (c->moe_inter != 80u || use_solar_mma) )
			fused_up_done = LingLaunchMmaW1W3(state, layer, normed, expected_local, step->multiprocessors, rlim, stream);
		if ( !fused_up_done && use_exact_moe && (layer->moe_w1.scale == 0 || (c->hidden % LG_FP8_BLOCK) == 0u) )
		{
			LingLaunchExactW1W3(state, layer, normed, routes, rlim, stream);
			fused_up_done = true;
		}
	}
	if ( !fused_up_done )
	{
		const uint32_t sflags = (c->ffn_silu_rounded != 0u ? 1u : 0u) | (c->expert_weight_after_down == 0u ? 2u : 0u);
		if ( LingExpertProjection(c, &expert_routes, layer->moe_w1, normed, state->expert_gate, 0u, c->hidden, c->moe_inter, exact, stream, prefill_wave) != LM_LAUNCH_OK ||
			LingExpertProjection(c, &expert_routes, layer->moe_w3, normed, state->expert_up, 0u, c->hidden, c->moe_inter, exact, stream, prefill_wave) != LM_LAUNCH_OK ||
			LingSkl2_ling_silu_clamp_packed_256(LmVecBlocksC(c->moe_inter, LG_THREADS), routes, 1u, 0u, 1u, stream,
				state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, c->local_experts,
				state->expert_act, c->moe_inter, sflags, rlim) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( use_solar_mma && layer->moe_w2.scale == 0 && LingLaunchSolarW2AndFinalize(state, layer, rows, routes, step->multiprocessors, stream) )
		return SPARK_STATUS_OK;
	if ( use_exact_moe && (layer->moe_w2.scale == 0 || (c->moe_inter % LG_FP8_BLOCK) == 0u) )
		LingLaunchExactW2(state, layer, routes, stream);
	else if ( LingExpertProjection(c, &expert_routes, layer->moe_w2, state->expert_act, state->expert_out, 1u, c->moe_inter, c->hidden, exact, stream, prefill_wave) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return LingSkl2_ling_moe_local_finalize_256(LmVecBlocksC(c->hidden, LG_THREADS), rows, 1u, 0u, 1u, stream,
		state->expert_out, state->route_packed_row, state->route_expert, state->route_weight, state->shared_out,
		state->partial, c->top_k, c->local_experts, c->hidden, c->expert_weight_after_down != 0u ? 1u : 0u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus LingRmsNorm(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const float *weight)
{
	const LingConfig *c = LingCfg(state);
	const SparkGpuError err = c->norm_round_first != 0u ?
		LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, 0, weight, 0, state->normed, c->hidden, c->hidden, c->norm_epsilon) :
		LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, 0, weight, 0, state->normed, c->hidden, c->hidden, c->norm_epsilon);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus LingAddRmsNorm(LingState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const float *weight)
{
	const LingConfig *c = LingCfg(state);
	const SparkGpuError err = c->norm_round_first != 0u ?
		LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, state->partial, weight, step->hidden_bf16, state->normed, c->hidden, c->hidden, c->norm_epsilon) :
		LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, state->partial, weight, step->hidden_bf16, state->normed, c->hidden, c->hidden, c->norm_epsilon);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus LingStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	LingState *state = (LingState *)model;
	LingFrame *frame = (LingFrame *)frame_void;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	if ( step->tree != 0u && c->verify_rows == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	const SparkStatus status = CudaStageCheckTreeBeginC(step, true, state->kda_snapshots);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( step == 0 || step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	frame->step = step;
	frame->stream = (SparkGpuStream)queue;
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
	SparkStatus status = index == 0u ? LingRmsNorm(state, step, stream, layer->input_norm) : LingAddRmsNorm(state, step, stream, layer->input_norm);
	if ( status == SPARK_STATUS_OK )
		status = LingIsAttnLayer(c, index) ? (LingIsGqa(c) ? LingGqa(state, layer, step, stream) : LingMla(state, layer, step, stream)) : LingKda(state, step, stream, layer);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(base, stream, state->partial, step->rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = LingAddRmsNorm(state, step, stream, layer->post_norm);
	if ( status == SPARK_STATUS_OK )
		status = index < c->dense_layers ? LingDense(state, step, stream, layer) : LingExperts(state, step, stream, layer, index);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageAllReduceSum(base, stream, state->partial, step->rows);
	if ( status == SPARK_STATUS_OK )
		CudaStageLayerDone(base, index);
	return status;
}

static inline SparkStatus LingStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	LingState *state = (LingState *)model;
	const LingFrame *frame = (const LingFrame *)frame_void;
	const LingConfig *c = LingCfg(state);
	(void)queue;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( LingSkl2_ling_add_rows_256(LmVecBlocksC(c->hidden, LG_THREADS), frame->step->rows, 1u, 0u, 1u, frame->stream,
			frame->step->hidden_bf16, state->partial, c->hidden >> 3u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus LingStep(void *model, const SparkStageRunnerStep *step, void *stream_void)
{
	const LingConfig *c = LingCfg((const LingState *)model);
	LingFrame frame;
	SparkStatus status = LingStepBegin(model, step, &frame, stream_void);
	for ( uint32_t index = 0u; index < c->layers && status == SPARK_STATUS_OK; ++index )
		status = LingStepLayer(model, &frame, index, stream_void);
	return LingStepEnd(model, &frame, status, stream_void);
}

static inline SparkStatus LingKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	LingState *state = (LingState *)model;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const uint32_t rows = step->rows, sequences = step->sequences;
	const uint32_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	if ( c->verify_rows == 0u || kept == 0 || rows == 0u || rows > c->verify_rows || sequences == 0u || sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t index = 0u; index < c->layers; ++index )
	{
		const LingLayer *layer = &state->layers[index];
		if ( LingIsAttnLayer(c, index) )
			continue;
		uint8_t *state_pool = state->kda_state + (uint64_t)layer->recurrent_index * base->slots * state->kda_state_bytes;
		uint16_t *window = state->kda_window + (uint64_t)layer->recurrent_index * base->slots * (state->kda_window_bytes / sizeof(uint16_t));
		if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
			(void)LingSkl2_ling_kda_conv_split_serial_256(sequences, (kda_ch + LG_THREADS - 1u) / LG_THREADS, 1u, 0u, 1u, stream,
				window, step->recurrent_index, step->sequence_row_begin, kept, LingReplayQkv(state, layer), layer->kda_conv,
				state->query, state->key, state->value, kda_ch, kda_w, sequences, 1u,
				c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices, 0);
		else
			(void)LingSkl2_ling_kda_conv_split_tiled_256(sequences, (kda_ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream,
				window, step->recurrent_index, step->sequence_row_begin, kept, LingReplayQkv(state, layer),
				layer->kda_conv, state->query, state->key, state->value, 0, kda_ch, kda_w,
				sequences, 1u, c->kda_conv_rounded_sum != 0u ? 1u : 0u, step->sequence_row_indices);
		if ( LmDeltaRuleColumnLaunchC(c->kda_dim, state_pool, (uint32_t)state->kda_state_bytes, step->recurrent_index, step->sequence_row_begin,
			kept, state->query, state->key, state->value, LingReplayRetention(state, layer), LingReplayWriteGate(state, layer), state->kda_mixed,
			kda_rh, 1u, sequences, 1u, step->sequence_row_indices, stream, 0, 0, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->tree != 0u )
	{
		if ( sequences != 1u || step->slots == 0 || step->sequence_of_row == 0 || step->sequence_row_indices == 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint32_t kv_slot_bytes = LingKvSlotBytes(c);
		CudaStageKeepMoveViewsC(c->page_slots, c->page_slots * kv_slot_bytes, kv_slot_bytes, base, state->kv_views, LingAttnLayers(c),
			LingSlot(c), c->verify_rows, step, kept, stream, false);
	}
	return CudaStageLaunched();
}

static inline uint64_t LingPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	LingState *state = (LingState *)model;
	CudaStageState *base = LingBase(state);
	const LingConfig *c = LingCfg(state);
	const uint64_t rows = base->max_rows, slots = lane == 0u ? base->slots : 0u, routes = rows * c->top_k, groups = c->local_experts + 2u;
	const uint64_t degree = base->tp_degree, verify_rows = lane == 0u ? c->verify_rows : 0u, width = rows * c->hidden * sizeof(uint16_t);
	const uint64_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c), kda_layers = LingKdaLayers(c);
	const uint64_t mla_rh = LingMlaRankHeads(c), qk_dim = LingQkDim(c), slot = LingSlot(c);
	const uint64_t gqa_rf = LingGqaRankFused(c), gqa_f = LingGqaFused(c), gqa_w = LingGqaWidth(c), gqa_rw = LingGqaRankWidth(c);
	const CudaStageSlice plan[] =
	{
		{ (void **)&state->normed, width }, { (void **)&state->partial, width },
		{ (void **)&state->qkv, rows * kda_ch * sizeof(uint16_t) }, { (void **)&state->kda_low_f, rows * c->kda_rank * sizeof(uint16_t) },
		{ (void **)&state->kda_low_g, rows * c->kda_rank * sizeof(uint16_t) }, { (void **)&state->decay_logit, rows * kda_w * sizeof(uint16_t) },
		{ (void **)&state->kda_gate, rows * kda_w * sizeof(uint16_t) }, { (void **)&state->beta, rows * kda_rh * sizeof(uint16_t) },
		{ (void **)&state->query, rows * kda_w * sizeof(uint16_t) }, { (void **)&state->key, rows * kda_w * sizeof(uint16_t) },
		{ (void **)&state->value, rows * kda_w * sizeof(uint16_t) }, { (void **)&state->retention, rows * kda_w * sizeof(float) },
		{ (void **)&state->write_gate, rows * kda_rh * sizeof(float) }, { (void **)&state->kda_mixed, rows * kda_w * sizeof(uint16_t) },
		{ (void **)&state->replay_qkv, kda_layers * verify_rows * kda_ch * sizeof(uint16_t) },
		{ (void **)&state->replay_retention, kda_layers * verify_rows * kda_w * sizeof(float) },
		{ (void **)&state->replay_write_gate, kda_layers * verify_rows * kda_rh * sizeof(float) },
		{ (void **)&state->kda_snapshots, verify_rows != 0u ? LmDeltaRuleSnapshotBytes(LingKdaRankHeads(c), c->kda_dim, c->kda_dim) : 0u },
		{ (void **)&state->mla_q_resid, rows * c->q_lora * sizeof(uint16_t) }, { (void **)&state->mla_q, rows * mla_rh * qk_dim * sizeof(uint16_t) },
		{ (void **)&state->mla_latent_query, rows * mla_rh * c->latent * sizeof(uint16_t) }, { (void **)&state->mla_query, rows * mla_rh * slot * sizeof(uint16_t) },
		{ (void **)&state->mla_kv, rows * slot * sizeof(uint16_t) }, { (void **)&state->mla_gathered, degree * rows * mla_rh * slot * sizeof(uint16_t) },
		{ (void **)&state->attn_send, degree * state->partial_stride * sizeof(float) }, { (void **)&state->attn_received, degree * state->partial_stride * sizeof(float) },
		{ (void **)&state->gqa_local, rows * gqa_rf * sizeof(uint16_t) }, { (void **)&state->gqa_gathered, degree * rows * gqa_rf * sizeof(uint16_t) },
		{ (void **)&state->gqa_full, rows * gqa_f * sizeof(uint16_t) }, { (void **)&state->gqa_query, rows * gqa_w * sizeof(uint16_t) },
		{ (void **)&state->gqa_slot, LingIsGqa(c) ? rows * slot * sizeof(uint16_t) : 0u }, { (void **)&state->gqa_gate, rows * gqa_rw * sizeof(uint16_t) },
		{ (void **)&state->gqa_merged, rows * gqa_rw * sizeof(uint16_t) }, { (void **)&state->mla_latent, rows * mla_rh * c->latent * sizeof(uint16_t) },
		{ (void **)&state->mla_value, rows * mla_rh * c->value_dim * sizeof(uint16_t) }, { (void **)&state->mla_gate, rows * mla_rh * sizeof(uint16_t) },
		{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * sizeof(uint16_t) }, { (void **)&state->intermediate, rows * state->ffn_rows * sizeof(uint16_t) },
		{ (void **)&state->router_logits, rows * c->experts * sizeof(float) }, { (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) }, { (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) }, { (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) }, { (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) }, { (void **)&state->active_experts, (c->local_experts + 1u) * sizeof(uint32_t) },
		{ (void **)&state->packed_weight, routes * sizeof(float) }, { (void **)&state->expert_gate, routes * c->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_up, routes * c->moe_inter * sizeof(uint16_t) }, { (void **)&state->expert_act, routes * c->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_out, routes * c->hidden * sizeof(uint16_t) }, { (void **)&state->shared_gate_up, rows * 2u * c->shared_rows * sizeof(uint16_t) },
		{ (void **)&state->shared_act, rows * c->shared_rows * sizeof(uint16_t) }, { (void **)&state->shared_out, width },
		{ (void **)&state->kda_state, kda_layers * slots * state->kda_state_bytes }, { (void **)&state->kda_window, kda_layers * slots * state->kda_window_bytes },
		{ (void **)&state->gather_seq, sizeof(uint32_t) }, { (void **)&state->gather_offset, (uint64_t)base->slots * sizeof(uint32_t) },
		{ (void **)&state->gather_prior_ctx, (uint64_t)base->slots * sizeof(uint32_t) }, { (void **)&state->gather_total_ctx, (uint64_t)base->slots * sizeof(uint32_t) },
		{ (void **)&base->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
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
	state->partial_stride = CudaStageRecordStride(base->max_rows, LingIsGqa(c) ?
		LmGqaShardRecordFloats(c->gqa_heads, c->gqa_head_dim, base->tp_degree) : (uint64_t)LingMlaRankHeads(c) * LingRecord(c), c->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t LingAccepts(const SparkStageRunnerConfiguration *configuration)
{
	return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ||
		configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static inline SparkStatus LingConfigFn(void *model, const SparkStageRunnerConfiguration *configuration)
{
	LingState *state = (LingState *)model;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	const uint32_t expected_first = c->local_experts == c->experts ? 0u : configuration->tp_rank * c->local_experts;
	const CudaStagePackCheck checks[] =
	{
		{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", c->hidden }, { "layers", c->layers },
		{ "vocab_rows", c->vocab / configuration->tp_degree }, { "experts", c->experts }, { "local_experts", c->local_experts },
		{ "expert_first", expected_first }, { "top_k", c->top_k }
	};
	const SparkStatus status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, checks);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkNamedPackConfigU32(&state->pack.pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( c->dense_layers != 0u && (state->ffn_rows == 0u || state->ffn_rows % 64u != 0u) )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	state->expert_first = expected_first;
	if ( LingIsGqa(c) && LmGqaShardGeometryValid(c->gqa_heads, c->gqa_kv_heads, c->gqa_head_dim, base->tp_degree) == 0u )
	{
		fprintf(stderr, "%s: %u query heads over %u KV heads do not shard over %u ranks\n", c->tag, c->gqa_heads, c->gqa_kv_heads, base->tp_degree);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingHeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	LingState *state = (LingState *)model;
	const CudaStageState *base = LingBaseC(state);
	const LingConfig *c = LingCfg(state);
	geometry->tree_verify = c->verify_rows != 0u ? 1u : 0u;
	geometry->head_norm_round_first = c->norm_round_first != 0u ? 1u : 0u;
	return CudaStageHeadCheckC(c->tag, &state->pack.pack, base->tp_degree, c->vocab, c->hidden, geometry, false, false, true);
}

static inline SparkStatus LingAddWeight(LingState *state, CudaStageTensors *tensors, uint32_t index, const char *name, LingWeight *field, uint64_t rows, uint32_t columns)
{
	const LingConfig *c = LingCfg(state);
	char full_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(full_name, sizeof(full_name), "layers.%u.%s", index, name);
	if ( SparkNamedPackEntryLoad(&state->pack.pack, full_name, &entry) == SPARK_STATUS_OK && strcmp(entry.kind, "fp8_e4m3") == 0 )
		return CudaStageTensorsAddFp8BlockChecked(tensors, c->tag, index, name, rows, columns, LG_FP8_BLOCK, &field->weight, (const void **)&field->scale);
	field->scale = 0;
	CudaStageTensorsAdd(tensors, name, "bf16", rows * columns * sizeof(uint16_t), &field->weight, 0u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *tensors)
{
	LingState *state = (LingState *)model;
	const LingConfig *c = LingCfg(state);
	LingLayer *layer = &state->layers[index];
	SparkStatus status = SPARK_STATUS_OK;
	const uint32_t mla_rh = LingMlaRankHeads(c), qk_dim = LingQkDim(c), slot = LingSlot(c);
	const uint32_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	CudaStageTensorsAdd(tensors, "input_norm", "f32", (uint64_t)c->hidden * sizeof(float), (const void **)&layer->input_norm, 0u);
	CudaStageTensorsAdd(tensors, "post_norm", "f32", (uint64_t)c->hidden * sizeof(float), (const void **)&layer->post_norm, 0u);
	if ( LingIsAttnLayer(c, index) )
	{
		if ( LingIsGqa(c) )
		{
			CudaStageTensorsAdd(tensors, "gqa_qkv", "bf16", (uint64_t)LingGqaRankFused(c) * c->hidden * sizeof(uint16_t), (const void **)&layer->gqa_qkv, 0u);
			CudaStageTensorsAdd(tensors, "gqa_gate", "bf16", (uint64_t)LingGqaRankWidth(c) * c->hidden * sizeof(uint16_t), (const void **)&layer->gqa_gate, 0u);
			CudaStageTensorsAdd(tensors, "gqa_out", "bf16", (uint64_t)c->hidden * LingGqaRankWidth(c) * sizeof(uint16_t), (const void **)&layer->gqa_out, 0u);
		}
		else
		{
			if ( c->q_lora != 0u )
			{
				if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "mla_q_a", &layer->mla_q_a, c->q_lora, c->hidden);
				CudaStageTensorsAdd(tensors, "mla_q_norm", "f32", (uint64_t)c->q_lora * sizeof(float), (const void **)&layer->mla_q_norm, 0u);
				if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "mla_q_b", &layer->mla_q_b, (uint64_t)mla_rh * qk_dim, c->q_lora);
			}
			else if ( status == SPARK_STATUS_OK )
				status = LingAddWeight(state, tensors, index, "mla_q", &layer->mla_q, (uint64_t)mla_rh * qk_dim, c->hidden);
			if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "mla_kv_a", &layer->mla_kv_a, slot, c->hidden);
			CudaStageTensorsAdd(tensors, "mla_kv_norm", "f32", (uint64_t)c->latent * sizeof(float), (const void **)&layer->mla_kv_norm, 0u);
			CudaStageTensorsAdd(tensors, "mla_uk", "bf16", (uint64_t)mla_rh * c->latent * c->nope * sizeof(uint16_t), (const void **)&layer->mla_uk, 0u);
			CudaStageTensorsAdd(tensors, "mla_uv", "bf16", (uint64_t)mla_rh * c->value_dim * c->latent * sizeof(uint16_t), (const void **)&layer->mla_uv, 0u);
			CudaStageTensorsAdd(tensors, "mla_gate", "bf16", (uint64_t)mla_rh * c->hidden * sizeof(uint16_t), (const void **)&layer->mla_gate, 0u);
			if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "mla_out", &layer->mla_out, c->hidden, mla_rh * c->value_dim);
		}
	}
	else
	{
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "kda_qkv", &layer->kda_qkv, kda_ch, c->hidden);
		if ( c->kda_rank != 0u && status == SPARK_STATUS_OK )
			status = LingAddWeight(state, tensors, index, "kda_f_a", &layer->kda_f_a, c->kda_rank, c->hidden);
		if ( status == SPARK_STATUS_OK )
			status = LingAddWeight(state, tensors, index, "kda_f", &layer->kda_f, kda_w, c->kda_rank != 0u ? c->kda_rank : c->hidden);
		if ( c->kda_rank != 0u && status == SPARK_STATUS_OK )
			status = LingAddWeight(state, tensors, index, "kda_g_a", &layer->kda_g_a, c->kda_rank, c->hidden);
		if ( status == SPARK_STATUS_OK )
			status = LingAddWeight(state, tensors, index, "kda_g", &layer->kda_g, kda_w, c->kda_rank != 0u ? c->kda_rank : c->hidden);
		CudaStageTensorsAdd(tensors, "kda_beta", "bf16", (uint64_t)kda_rh * c->hidden * sizeof(uint16_t), (const void **)&layer->kda_beta, 0u);
		CudaStageTensorsAdd(tensors, "kda_conv", "bf16", (uint64_t)kda_ch * c->conv * sizeof(uint16_t), (const void **)&layer->kda_conv, 0u);
		CudaStageTensorsAdd(tensors, "kda_a_log", "f32", (uint64_t)kda_rh * sizeof(float), (const void **)&layer->kda_a_log, 0u);
		CudaStageTensorsAdd(tensors, "kda_dt_bias", "f32", (uint64_t)kda_w * sizeof(float), (const void **)&layer->kda_dt_bias, 0u);
		CudaStageTensorsAdd(tensors, "kda_norm", "bf16", (uint64_t)c->kda_dim * sizeof(uint16_t), (const void **)&layer->kda_norm, 0u);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "kda_out", &layer->kda_out, c->hidden, kda_w);
	}
	if ( index < c->dense_layers )
	{
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "ffn_gate_up", &layer->ffn_gate_up, (uint64_t)2u * state->ffn_rows, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "ffn_down", &layer->ffn_down, c->hidden, state->ffn_rows);
	}
	else
	{
		CudaStageTensorsAdd(tensors, "router", "bf16", (uint64_t)c->experts * c->hidden * sizeof(uint16_t), (const void **)&layer->router, 0u);
		CudaStageTensorsAdd(tensors, "expert_bias", "f32", (uint64_t)c->experts * sizeof(float), (const void **)&layer->expert_bias, 0u);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "moe_w1", &layer->moe_w1, (uint64_t)c->local_experts * c->moe_inter, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "moe_w3", &layer->moe_w3, (uint64_t)c->local_experts * c->moe_inter, c->hidden);
		if ( status == SPARK_STATUS_OK ) status = LingAddWeight(state, tensors, index, "moe_w2", &layer->moe_w2, (uint64_t)c->local_experts * c->hidden, c->moe_inter);
		CudaStageTensorsAdd(tensors, "shared_gate_up", "bf16", (uint64_t)2u * c->shared_rows * c->hidden * sizeof(uint16_t), (const void **)&layer->shared_gate_up, 0u);
		CudaStageTensorsAdd(tensors, "shared_down", "bf16", (uint64_t)c->shared_rows * c->hidden * sizeof(uint16_t), (const void **)&layer->shared_down, 0u);
	}
	return status;
}

static inline SparkStatus LingArrangeFn(void *model)
{
	LingState *state = (LingState *)model;
	const LingConfig *c = LingCfg(state);
	uint32_t attention = 0u, kda = 0u;
	for ( uint32_t index = 0u; index < c->layers; ++index )
	{
		if ( LingIsAttnLayer(c, index) )
			state->layers[index].kv_index = attention++;
		else
			state->layers[index].recurrent_index = kda++;
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t LingRecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const LingState *state = (const LingState *)model;
	const uint32_t kda_layers = LingKdaLayers(LingCfg(state));
	parts[0] = (CudaStageRecurrent){ state->kda_state, state->kda_state_bytes, kda_layers };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)state->kda_window, state->kda_window_bytes, kda_layers };
	return 2u;
}

static inline uint32_t LingReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const LingState *state = (const LingState *)model;
	return CudaStageStandardReport(LingBaseC(state), fields, state->ffn_rows, state->expert_first);
}

static inline void LingLaneSharedCopy(void *to, const void *from)
{
	LingState *dst = (LingState *)to;
	const LingState *src = (const LingState *)from;
	dst->kda_state = src->kda_state;
	dst->kda_window = src->kda_window;
	dst->pack.base.kv_error = src->pack.base.kv_error;
}

static inline void LingInitSpec(CudaStageKvViewDesc kv[1], SparkGpuStageSpec *spec, const LingConfig *c)
{
	const uint32_t slot_bytes = LingKvSlotBytes(c);
	memset(kv, 0, sizeof(kv[0]));
	kv[0].pool = 0u; kv[0].layers = LingAttnLayers(c); kv[0].page_slots = c->page_slots; kv[0].page_bytes = c->page_slots * slot_bytes; kv[0].slot_bytes = slot_bytes; kv[0].views_offset = offsetof(LingState, kv_views);
	memset(spec, 0, sizeof(*spec));
	spec->tag = c->tag; spec->report_tag = c->report_tag; spec->cfg = c; spec->tp_degree = c->tp_degree; spec->hidden = c->hidden; spec->vocab = c->vocab;
	spec->layers = c->layers; spec->epsilon = c->norm_epsilon; spec->pack_alignment = LG_PACK_ALIGNMENT; spec->has_lanes = 1u; spec->has_pack = 1u;
	spec->state_bytes = (uint32_t)sizeof(LingState); spec->kv = kv; spec->kv_count = 1u; spec->accepts = LingAccepts; spec->config = LingConfigFn;
	spec->shape = LingShapeFn; spec->plan = LingPlan; spec->head = LingHeadFn; spec->layer_tensors = LingLayerTensorsFn; spec->arrange = LingArrangeFn;
	spec->recurrent_parts = LingRecurrentPartsFn; spec->report_fields = LingReportFieldsFn; spec->lane_shared_copy = LingLaneSharedCopy;
}

#define LING_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN) \
	static SparkStatus PREFIX##Open(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom) \
	{ \
		static CudaStageKvViewDesc kv[1]; \
		static SparkGpuStageSpec spec; \
		LingInitSpec(kv, &spec, &(CFG)); \
		return SparkGpuStageOpen(&spec, req, model, geom); \
	} \
	const SparkStageRunnerModelInterface *INTERFACE_FN(void) \
	{ \
		static const SparkStageRunnerModelInterface kInterface = \
		{ \
			SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, TAG_STR, NAME_STR, "official", PREFIX##Open, SparkGpuStageDenseManifest, \
			SparkGpuStageBind, SparkGpuStageClose, LingStep, SparkGpuStageUnsupportedSideband, SparkGpuStageAttachKv, \
			SparkGpuStageRecurrentCopy, SparkGpuStageResetSlot, SparkGpuStageProbeBuffers, SparkGpuStageReport, \
			0, SparkGpuStageLane, LingKeepRows, 0, 0, 0, 0, LingStepBegin, 0, LingStepLayer, 0, LingStepEnd, \
			(uint32_t)sizeof(LingFrame), 0u, 0 \
		}; \
		return &kInterface; \
	}
