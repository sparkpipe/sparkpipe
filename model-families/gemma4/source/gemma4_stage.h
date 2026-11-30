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
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "runtime/gemm.cuh"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_gemma4_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_gemma4_embedded.h"

#define GM_THREADS 256u
#define GM_PREFILL_MAX_SEQS 64u
#define GM_MAX_LAYERS 96u

typedef uint32_t (*GemmaLayerWindowFn)(uint32_t index);
typedef float (*GemmaLayerLimitFn)(uint32_t index);

typedef struct GemmaConfig
{
	uint32_t tp_degree, hidden, layers, vocab, period, phase;
	uint32_t sliding_heads, full_heads, sliding_kv_heads, sliding_dim;
	uint32_t full_kv_heads, full_dim, window, full_rope_pairs, page_slots;
	uint32_t experts, local_experts, top_k, moe_inter;
	uint32_t full_rope_dim, first_moe_layer;
	uint32_t embed_alias_first, embed_alias_count, embed_alias_row;
	uint32_t key_is_value, embed_norm, output_gate, untied_head, moe;
	uint32_t head_gate, norm_round_first, qk_norm_weighted, value_norm;
	uint32_t full_rope, gelu_mlp, layer_scalar, pre_norm, sigmoid_router;
	uint32_t router_float, layer_table;
	float sliding_theta, full_theta, embed_scale, logit_softcap, logit_scale;
	float norm_epsilon, post_epsilon, query_multiply, attention_scale;
	float routed_scale, full_rope_scale, yarn_factor, yarn_original;
	float yarn_beta_fast, yarn_beta_slow;
	GemmaLayerWindowFn layer_window;
	GemmaLayerLimitFn layer_swiglu_limit;
	const char *tag, *name, *report_tag;
} GemmaConfig;

static inline bool GemmaIsFull(const GemmaConfig *c, uint32_t index)
{
	return c->layer_table != 0u ? (c->layer_window(index) == 0u) : ((index % c->period) == c->phase);
}

static inline uint32_t GemmaLayerWindow(const GemmaConfig *c, uint32_t index)
{
	return c->layer_table != 0u ? c->layer_window(index) : (GemmaIsFull(c, index) ? 0u : c->window);
}

static inline float GemmaLayerSwigluLimit(const GemmaConfig *c, uint32_t index)
{
	return c->layer_table != 0u ? c->layer_swiglu_limit(index) : (float)INFINITY;
}

static inline uint32_t GemmaCountFull(const GemmaConfig *c)
{
	uint32_t count = 0u;
	for ( uint32_t i = 0u; i < c->layers; ++i )
		count += GemmaIsFull(c, i) ? 1u : 0u;
	return count;
}

static inline uint32_t GemmaSlidingQ(const GemmaConfig *c) { return c->sliding_heads * c->sliding_dim; }
static inline uint32_t GemmaSlidingKv(const GemmaConfig *c) { return c->sliding_kv_heads * c->sliding_dim; }
static inline uint32_t GemmaSlidingFused(const GemmaConfig *c) { return GemmaSlidingQ(c) + 2u * GemmaSlidingKv(c); }
static inline uint32_t GemmaFullQ(const GemmaConfig *c) { return c->full_heads * c->full_dim; }
static inline uint32_t GemmaFullKv(const GemmaConfig *c) { return c->full_kv_heads * c->full_dim; }
static inline uint32_t GemmaFullFused(const GemmaConfig *c) { return GemmaFullQ(c) + (c->key_is_value != 0u ? 1u : 2u) * GemmaFullKv(c); }
static inline uint32_t GemmaMaxFused(const GemmaConfig *c) { const uint32_t s = GemmaSlidingFused(c), f = GemmaFullFused(c); return s > f ? s : f; }
static inline uint32_t GemmaMaxQ(const GemmaConfig *c) { const uint32_t s = GemmaSlidingQ(c), f = GemmaFullQ(c); return s > f ? s : f; }
static inline uint32_t GemmaMaxKv(const GemmaConfig *c) { const uint32_t s = GemmaSlidingKv(c), f = GemmaFullKv(c); return s > f ? s : f; }
static inline uint32_t GemmaFullRopeWidth(const GemmaConfig *c) { return c->full_rope_dim != 0u ? c->full_rope_dim : c->full_dim; }
static inline uint32_t GemmaSlidingGateRows(const GemmaConfig *c) { return (c->sliding_heads / c->tp_degree + 1u) & ~1u; }
static inline uint32_t GemmaFullGateRows(const GemmaConfig *c) { return (c->full_heads / c->tp_degree + 1u) & ~1u; }
static inline uint32_t GemmaMaxGateRows(const GemmaConfig *c) { const uint32_t s = GemmaSlidingGateRows(c), f = GemmaFullGateRows(c); return s > f ? s : f; }
static inline uint32_t GemmaTileShift(uint32_t tile_m) { return tile_m == 128u ? 7u : (tile_m == 64u ? 6u : (tile_m == 32u ? 5u : 4u)); }
static inline uint32_t GemmaMoePersistentBlocks(uint32_t sms, uint32_t sh) { return sh <= 49152u ? sms * 2u : sms; }
static inline uint32_t GemmaLocalPrefillKvTile(uint32_t hd) { return hd <= 128u ? 64u : 32u; }
static inline uint32_t GemmaLocalPrefillQWarps(uint32_t hd, uint32_t ovr) { return ovr != 0u ? ovr : (hd <= 128u ? 4u : 2u); }

static inline uint32_t GemmaLocalPrefillSharedBytes(uint32_t hd, uint32_t ovr)
{
	const uint32_t v_warps = hd <= 128u ? 1u : (hd / 128u);
	const uint32_t q_warps = GemmaLocalPrefillQWarps(hd, ovr);
	const uint32_t kv_tile = GemmaLocalPrefillKvTile(hd);
	const uint32_t kv_bytes = 2u * kv_tile * hd * 2u;
	const uint32_t score_bytes = v_warps > 1u ? q_warps * v_warps * (kv_tile / 2u) * 32u * 4u : 0u;
	return kv_bytes + score_bytes;
}

static inline uint32_t GemmaLocalPrefillAttnId(uint32_t hd, uint32_t qw, bool chunked)
{
	if ( hd == 128u )
		return qw == 2u ? (chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_128_q2_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_128_q2) :
			(chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_128_q4_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_128_q4);
	if ( hd == 256u )
		return qw == 1u ? (chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_256_q1_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_256_q1) :
			qw == 4u ? (chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_256_q4_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_256_q4) :
			(chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_256_q2_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_256_q2);
	return qw == 1u ? (chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_512_q1_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_512_q1) :
		(chunked ? (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_512_q2_c : (uint32_t)GEMMA4SKL2_g4_local_prefill_attn_512_q2);
}

static inline uint32_t GemmaLocalPrefillMergeId(uint32_t hd)
{
	return hd == 128u ? (uint32_t)GEMMA4SKL2_g4_local_prefill_merge_128 :
		(hd == 256u ? (uint32_t)GEMMA4SKL2_g4_local_prefill_merge_256 : (uint32_t)GEMMA4SKL2_g4_local_prefill_merge_512);
}

static inline uint32_t GemmaAttnPrepId(uint32_t hd, bool local)
{
	if ( local )
		return hd == 128u ? (uint32_t)GEMMA4SKL2_g4_attn_prep_store_local_128 :
			(hd == 256u ? (uint32_t)GEMMA4SKL2_g4_attn_prep_store_local_256 : (uint32_t)GEMMA4SKL2_g4_attn_prep_store_local_512);
	return hd == 128u ? (uint32_t)GEMMA4SKL2_g4_attn_prep_store_128 :
		(hd == 256u ? (uint32_t)GEMMA4SKL2_g4_attn_prep_store_256 : (uint32_t)GEMMA4SKL2_g4_attn_prep_store_512);
}

static inline uint32_t GemmaGqaDecodeId(uint32_t hd, uint32_t grp)
{
	if ( hd == 128u && grp == 6u ) return (uint32_t)GEMMA4SKL2_g4_gqa_decode_128_g6;
	if ( hd == 128u && grp == 8u ) return (uint32_t)GEMMA4SKL2_g4_gqa_decode_128_g8;
	if ( hd == 256u && grp == 2u ) return (uint32_t)GEMMA4SKL2_g4_gqa_decode_256_g2;
	if ( hd == 512u && grp == 4u ) return (uint32_t)GEMMA4SKL2_g4_gqa_decode_512_g4;
	if ( hd == 512u && grp == 8u ) return (uint32_t)GEMMA4SKL2_g4_gqa_decode_512_g8;
	return (uint32_t)GEMMA4SKL2_COUNT;
}

typedef struct GemmaLayer
{
	const uint16_t *qkv, *out, *gate_up, *down, *gate, *router_proj, *moe_w1, *moe_w3, *moe_w2;
	const float *input_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm, *layer_scalar, *q_norm, *k_norm;
	const float *router_scale, *expert_scale, *post_ff_norm_1, *pre_ff_norm_2, *post_ff_norm_2, *expert_bias;
	uint32_t kv_index, ffn_rows, gate_up_rows, window;
	float swiglu_limit;
} GemmaLayer;

typedef struct GemmaState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, expert_first, router_fused_done;
	uint64_t record_stride, tap_stride;
	GemmaLayer layers[GM_MAX_LAYERS];
	uint16_t *normed, *partial, *attn_local, *attn_gathered, *attn_full, *query, *key, *value, *slot;
	uint16_t *merged, *gate_logits, *gate_up, *intermediate, *moe_normed, *router_logits;
	uint16_t *expert_gate, *expert_up, *expert_act, *expert_out, *tap_slab;
	float *send, *received, *full_inv_freq, *router_probs, *route_weight, *packed_weight;
	uint32_t *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	LmKvShardView sliding_views[GM_MAX_LAYERS], full_views[GM_MAX_LAYERS];
	int16_t tap_output[GM_MAX_LAYERS];
} GemmaState;

typedef struct GemmaPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[GM_PREFILL_MAX_SEQS], row_begin[GM_PREFILL_MAX_SEQS], row_len[GM_PREFILL_MAX_SEQS], old_ctx[GM_PREFILL_MAX_SEQS];
	uint32_t win_begin[GM_PREFILL_MAX_SEQS], b0[GM_PREFILL_MAX_SEQS], prior_off[GM_PREFILL_MAX_SEQS], prior_keys[GM_PREFILL_MAX_SEQS];
	uint32_t peer_off[GM_PREFILL_MAX_SEQS], peer_keys[GM_PREFILL_MAX_SEQS];
} GemmaPrefillSeqPlan;

#ifdef __cplusplus
#define GM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define GM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
GM_STATIC_ASSERT(sizeof(GemmaPrefillSeqPlan) == 2572u, "GemmaPrefillSeqPlan matches skl2 blob[2572, 4]");
GM_STATIC_ASSERT(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");

typedef struct GemmaFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } GemmaFrame;

static inline CudaStageState *GemmaBase(GemmaState *s) { return &s->pack.base; }
static inline const CudaStageState *GemmaBaseC(const GemmaState *s) { return &s->pack.base; }
static inline const GemmaConfig *GemmaCfg(const GemmaState *s) { return (const GemmaConfig *)s->pack.base.spec->cfg; }

static inline int32_t GemmaLaunchMma(uint32_t tm, uint32_t tn, uint32_t threads, uint32_t id,
	const uint16_t *w0, const uint16_t *w1, const uint16_t *source, uint16_t *out0, uint16_t *out1,
	uint32_t rows, uint32_t K, uint32_t n0, uint32_t n1, SparkGpuStream stream)
{
	const uint32_t nt = (n0 + tn - 1u) / tn + (n1 != 0u ? (n1 + tn - 1u) / tn : 0u);
	const SparkGpuArg a[9] =
	{
		SparkGpuArgP(w0), SparkGpuArgP(w1), SparkGpuArgP(source), SparkGpuArgP(out0), SparkGpuArgP(out1),
		SparkGpuArgU32(rows), SparkGpuArgU32(K), SparkGpuArgU32(n0), SparkGpuArgU32(n1)
	};
	return Gemma4Skl2LaunchArgs(id, ((rows + tm - 1u) / tm) * nt, 1u, 1u, threads, 1u, 0u, stream, a, 9u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaDenseMma(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N, uint32_t sms, SparkGpuStream s)
{
	if ( rows > 128u && (N > 3072u || (N >= 640u && K > 512u)) )
		return LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, 0u, 0u, sms, s);
	if ( rows <= 16u )
		return N <= 1024u ? GemmaLaunchMma(16u, 16u, 32u, (uint32_t)GEMMA4SKL2_g4_dense_mma_16x16, w, 0, src, dst, 0, rows, K, N, 0u, s) :
			(N >= 4096u && (N & 63u) == 0u) ? GemmaLaunchMma(16u, 64u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_16x64, w, 0, src, dst, 0, rows, K, N, 0u, s) :
			GemmaLaunchMma(16u, 32u, 64u, (uint32_t)GEMMA4SKL2_g4_dense_mma_16x32, w, 0, src, dst, 0, rows, K, N, 0u, s);
	if ( rows <= 32u )
		return N <= 1024u ? GemmaLaunchMma(32u, 16u, 64u, (uint32_t)GEMMA4SKL2_g4_dense_mma_32x16, w, 0, src, dst, 0, rows, K, N, 0u, s) :
			GemmaLaunchMma(32u, 32u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_32x32, w, 0, src, dst, 0, rows, K, N, 0u, s);
	if ( rows <= 64u )
		return N <= 1024u ? GemmaLaunchMma(64u, 16u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x16, w, 0, src, dst, 0, rows, K, N, 0u, s) :
			GemmaLaunchMma(64u, 32u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32, w, 0, src, dst, 0, rows, K, N, 0u, s);
	if ( rows <= 128u )
		return (N >= 2048u && (N & 63u) == 0u) ? GemmaLaunchMma(64u, 64u, 256u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x64, w, 0, src, dst, 0, rows, K, N, 0u, s) :
			GemmaLaunchMma(64u, 32u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32, w, 0, src, dst, 0, rows, K, N, 0u, s);
	if ( N <= 256u )
		return GemmaLaunchMma(64u, 32u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32, w, 0, src, dst, 0, rows, K, N, 0u, s);
	return GemmaLaunchMma(64u, 64u, 256u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x64, w, 0, src, dst, 0, rows, K, N, 0u, s);
}

static inline int32_t GemmaDualDenseMma(const uint16_t *w0, const uint16_t *w1, const uint16_t *src, uint16_t *out0, uint16_t *out1,
	uint32_t rows, uint32_t K, uint32_t n0, uint32_t n1, SparkGpuStream s)
{
	const bool small_n = (n0 + n1) <= 1024u;
	if ( rows <= 16u )
		return small_n ? GemmaLaunchMma(16u, 16u, 32u, (uint32_t)GEMMA4SKL2_g4_dense_mma_16x16, w0, w1, src, out0, out1, rows, K, n0, n1, s) :
			GemmaLaunchMma(16u, 32u, 64u, (uint32_t)GEMMA4SKL2_g4_dense_mma_16x32, w0, w1, src, out0, out1, rows, K, n0, n1, s);
	if ( rows <= 32u )
		return small_n ? GemmaLaunchMma(32u, 16u, 64u, (uint32_t)GEMMA4SKL2_g4_dense_mma_32x16, w0, w1, src, out0, out1, rows, K, n0, n1, s) :
			GemmaLaunchMma(32u, 32u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_32x32, w0, w1, src, out0, out1, rows, K, n0, n1, s);
	if ( rows <= 64u && small_n )
		return GemmaLaunchMma(64u, 16u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x16, w0, w1, src, out0, out1, rows, K, n0, n1, s);
	if ( rows <= 128u )
		return GemmaLaunchMma(64u, 32u, 128u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32, w0, w1, src, out0, out1, rows, K, n0, n1, s);
	return rows <= 1024u ? GemmaLaunchMma(64u, 64u, 256u, (uint32_t)GEMMA4SKL2_g4_dense_mma_64x64, w0, w1, src, out0, out1, rows, K, n0, n1, s) :
		GemmaLaunchMma(128u, 64u, 256u, (uint32_t)GEMMA4SKL2_g4_dense_mma_128x64, w0, w1, src, out0, out1, rows, K, n0, n1, s);
}

static inline int32_t GemmaLaunchGateUpActMma(uint32_t tm, uint32_t tn, uint32_t threads, uint32_t smem, bool router, uint32_t id,
	const uint16_t *gu_w, const uint16_t *rt_w, const uint16_t *act, uint16_t *out_inter, float *rt_f32,
	uint32_t rows, uint32_t K, uint32_t ffn_rows, uint32_t experts, uint32_t act_mode, float limit, SparkGpuStream stream)
{
	const uint32_t nt = (ffn_rows + tn - 1u) / tn + (router ? (experts + tn - 1u) / tn : 0u);
	const SparkGpuArg a[11] =
	{
		SparkGpuArgP(gu_w), SparkGpuArgP(rt_w), SparkGpuArgP(act), SparkGpuArgP(out_inter), SparkGpuArgP(rt_f32),
		SparkGpuArgU32(rows), SparkGpuArgU32(K), SparkGpuArgU32(ffn_rows), SparkGpuArgU32(experts), SparkGpuArgU32(act_mode), SparkGpuArgF32(limit)
	};
	return Gemma4Skl2LaunchArgs(id, (rows + tm - 1u) / tm, nt, 1u, threads, 1u, smem, stream, a, 11u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaDenseGateUpRouterF32Mma(uint32_t act_mode, const uint16_t *gu_w, const uint16_t *rt_w, const uint16_t *act,
	uint16_t *out_inter, float *rt_f32, uint32_t rows, uint32_t K, uint32_t ffn_rows, uint32_t experts, float limit, SparkGpuStream s)
{
	if ( rows <= 16u )
		return GemmaLaunchGateUpActMma(16u, 32u, 64u, 0u, true, (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_16x32, gu_w, rt_w, act, out_inter, rt_f32, rows, K, ffn_rows, experts, act_mode, limit, s);
	if ( rows <= 32u )
		return GemmaLaunchGateUpActMma(32u, 32u, 128u, 0u, true, (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_32x32, gu_w, rt_w, act, out_inter, rt_f32, rows, K, ffn_rows, experts, act_mode, limit, s);
	return GemmaLaunchGateUpActMma(64u, 32u, 256u, 0u, true, (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_64x32, gu_w, rt_w, act, out_inter, rt_f32, rows, K, ffn_rows, experts, act_mode, limit, s);
}

static inline int32_t GemmaDenseGateUpActMma(uint32_t act_mode, const uint16_t *gu_w, const uint16_t *act, uint16_t *out_inter,
	uint32_t rows, uint32_t K, uint32_t ffn_rows, float limit, uint32_t sms, SparkGpuStream s)
{
	(void)sms;
	if ( rows <= 16u )
		return GemmaLaunchGateUpActMma(16u, 16u, 32u, 0u, false, (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_16x16, gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, act_mode, limit, s);
	if ( rows <= 64u )
		return GemmaLaunchGateUpActMma(32u, 16u, 64u, 0u, false, (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_32x16, gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, act_mode, limit, s);
	if ( rows <= 128u )
		return (ffn_rows >= 512u && (ffn_rows & 31u) == 0u) ?
			GemmaLaunchGateUpActMma(64u, 32u, 128u, 3u * (64u + 64u) * 128u, false, (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_64x32, gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, act_mode, limit, s) :
			GemmaLaunchGateUpActMma(32u, 16u, 64u, 0u, false, (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_32x16, gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, act_mode, limit, s);
	return (ffn_rows >= 512u && (ffn_rows & 63u) == 0u) ?
		GemmaLaunchGateUpActMma(128u, 64u, 256u, 3u * (128u + 128u) * 128u, false, (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_128x64, gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, act_mode, limit, s) :
		GemmaLaunchGateUpActMma(64u, 16u, 128u, 0u, false, (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_64x16, gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, act_mode, limit, s);
}

static inline int32_t GemmaMoeW1W3ActMma(const GemmaState *state, const GemmaLayer *layer, const uint16_t *act, uint32_t rows, uint32_t sms, bool gelu, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const bool many_experts = c->local_experts >= 64u;
	const uint32_t local_mean = (rows * c->top_k + c->experts - 1u) / c->experts;
	const uint32_t tile_m = (!many_experts && local_mean >= 50u) ? 128u : local_mean >= 22u ? 64u : local_mean >= 10u ? 32u : 16u;
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
			state->group_row_offset, state->tile_prefix_up, GemmaTileShift(tile_m), c->moe_inter / 64u, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	const uint32_t id = tile_m == 16u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w1_act_m16 :
		tile_m == 32u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w1_act_m32 :
		tile_m == 64u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w1_act_m64 : (uint32_t)GEMMA4SKL2_g4_moe_mma_w1_act_m128;
	const uint32_t threads = tile_m == 16u ? 128u : 256u;
	const uint32_t stages = tile_m == 64u ? 2u : 3u;
	const uint32_t smem = stages * (tile_m + 128u) * 128u;
	const uint32_t blocks = GemmaMoePersistentBlocks(sms, smem);
	const SparkGpuArg a[13] =
	{
		SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(act),
		SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgP(state->route_source_token),
		SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter),
		SparkGpuArgU32(gelu ? 1u : 0u), SparkGpuArgF32(layer->swiglu_limit)
	};
	return Gemma4Skl2LaunchArgs(id, blocks, 1u, 1u, threads, 1u, smem, stream, a, 13u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaMoeDownMma(const GemmaState *state, const GemmaLayer *layer, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t stream_out = c->local_experts == c->experts ? 1u : 0u;
	const uint32_t local_mean = (rows * c->top_k + c->experts - 1u) / c->experts;
	const uint32_t tile_m = (c->moe_inter != 128u && (c->hidden & 127u) == 0u && local_mean >= 96u) ? 128u :
		local_mean >= 22u ? 64u : local_mean >= 10u ? 32u : 16u;
	if ( c->moe_inter == 128u && (c->hidden & 127u) == 0u )
	{
		if ( Gemma4Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
				state->group_row_offset, state->tile_prefix_down, GemmaTileShift(tile_m), c->hidden / 128u, c->local_experts) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		const uint32_t id = tile_m == 16u ? (uint32_t)GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m16 :
			tile_m == 32u ? (uint32_t)GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m32 : (uint32_t)GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m64;
		const uint32_t smem = 2u * (tile_m + 128u) * 128u;
		const SparkGpuArg a[10] =
		{
			SparkGpuArgP(layer->moe_w2), SparkGpuArgP(state->expert_act),
			SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_down), SparkGpuArgP(state->expert_out),
			SparkGpuArgU32(0u), SparkGpuArgU32(c->hidden / 128u), SparkGpuArgU32(stream_out), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts)
		};
		return Gemma4Skl2LaunchArgs(id, GemmaMoePersistentBlocks(sms, smem), 1u, 1u, 256u, 1u, smem, stream, a, 10u) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	const uint32_t tile_n = (tile_m >= 64u && (c->hidden & 127u) == 0u) ? 128u : 64u;
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream,
			state->group_row_offset, state->tile_prefix_down, GemmaTileShift(tile_m), c->hidden / tile_n, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	const uint32_t id = tile_m == 16u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_16x64 :
		tile_m == 32u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_32x64 :
		tile_m == 128u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_128x128 :
		tile_n == 128u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_64x128 : (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_64x64;
	const uint32_t threads = tile_m == 16u ? 128u : 256u;
	const uint32_t stages = tile_m == 64u ? 2u : 3u;
	const uint32_t smem = stages * (tile_m + tile_n) * 128u;
	const SparkGpuArg a[9] =
	{
		SparkGpuArgP(layer->moe_w2), SparkGpuArgP(state->expert_act),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_down), SparkGpuArgP(state->expert_out),
		SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(stream_out)
	};
	return Gemma4Skl2LaunchArgs(id, GemmaMoePersistentBlocks(sms, smem), 1u, 1u, threads, 1u, smem, stream, a, 9u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaLaunchExactSmallK(uint32_t k8, uint32_t rm, uint32_t id,
	const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t N, SparkGpuStream s)
{
	const uint32_t col_tile = k8 == 16u ? 16u : 32u;
	const SparkGpuArg a[6] =
	{
		SparkGpuArgP(w), SparkGpuArgP(src), SparkGpuArgP(dst), SparkGpuArgP(dst_f32), SparkGpuArgU32(rows), SparkGpuArgU32(N)
	};
	return Gemma4Skl2LaunchArgs(id, (N + col_tile - 1u) / col_tile, (rows + rm - 1u) / rm, 1u, 128u, 1u, 0u, s, a, 6u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaExactDenseLaunch(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32,
	uint32_t rows, uint32_t K, uint32_t N, SparkGpuStream stream)
{
	if ( N <= LM_SKINNY_SPLIT_MAX_OUTPUTS && K >= 2048u )
	{
		if ( rows <= 8u )
			return Gemma4Skl2_g4_exact_split_dense_r8_b4((N + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
				weight, 0, source, destination, destination_f32, 0, 0, rows, K, N, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		return Gemma4Skl2_g4_exact_split_dense_r16_b2((N + 1u) / 2u, (rows + 15u) / 16u, 1u, 0u, 1u, stream,
			weight, 0, source, destination, destination_f32, 0, 0, rows, K, N, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( K >= 256u )
	{
		if ( rows <= 4u )
			return Gemma4Skl2_g4_exact_dense_w1x4_r4_n4((N + 15u) / 16u, 1u, 1u, 0u, 1u, stream,
				weight, source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( rows <= 8u )
			return Gemma4Skl2_g4_exact_dense_w1x4_r8_n2((N + 7u) / 8u, 1u, 1u, 0u, 1u, stream,
				weight, source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( rows <= 16u )
			return Gemma4Skl2_g4_exact_dense_w1x4_r16_n2((N + 7u) / 8u, 1u, 1u, 0u, 1u, stream,
				weight, source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		return Gemma4Skl2_g4_exact_dense_w2x4_r16_n2_sw((N + 7u) / 8u, (rows + 31u) / 32u, 1u, 0u, 1u, stream,
			weight, source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( K == 128u )
	{
		if ( rows <= 4u ) return GemmaLaunchExactSmallK(16u, 4u, (uint32_t)GEMMA4SKL2_g4_exact_smallk_l16_r4, weight, source, destination, destination_f32, rows, N, stream);
		if ( rows <= 8u ) return GemmaLaunchExactSmallK(16u, 8u, (uint32_t)GEMMA4SKL2_g4_exact_smallk_l16_r8, weight, source, destination, destination_f32, rows, N, stream);
		return GemmaLaunchExactSmallK(16u, 16u, (uint32_t)GEMMA4SKL2_g4_exact_smallk_l16_r16, weight, source, destination, destination_f32, rows, N, stream);
	}
	if ( K == 64u )
	{
		if ( rows <= 4u ) return GemmaLaunchExactSmallK(8u, 4u, (uint32_t)GEMMA4SKL2_g4_exact_smallk_l8_r4, weight, source, destination, destination_f32, rows, N, stream);
		if ( rows <= 8u ) return GemmaLaunchExactSmallK(8u, 8u, (uint32_t)GEMMA4SKL2_g4_exact_smallk_l8_r8, weight, source, destination, destination_f32, rows, N, stream);
		return GemmaLaunchExactSmallK(8u, 16u, (uint32_t)GEMMA4SKL2_g4_exact_smallk_l8_r16, weight, source, destination, destination_f32, rows, N, stream);
	}
	return LM_LAUNCH_ERR_SHAPE;
}

static inline int32_t GemmaProject(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	const bool mma_n_ok = (output_dimension & 31u) == 0u || (output_dimension <= 1024u && (output_dimension & 15u) == 0u);
	if ( prefill_wave )
	{
		if ( destination_f32 == 0 && (input_dimension & 63u) == 0u && mma_n_ok )
			return GemmaDenseMma(weight, source, destination, rows, input_dimension, output_dimension, step->multiprocessors, stream);
		return LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension,
			output_dimension, 0u, 0u, step->multiprocessors, stream);
	}
	if ( exact == 0u && destination_f32 == 0 && rows > 8u && (input_dimension & 63u) == 0u && mma_n_ok )
		return GemmaDenseMma(weight, source, destination, rows, input_dimension, output_dimension, step->multiprocessors, stream);
	if ( rows >= 2u && (input_dimension & 7u) == 0u )
	{
		const int32_t fast = GemmaExactDenseLaunch(weight, source, destination, destination_f32, rows, input_dimension, output_dimension, stream);
		if ( fast != LM_LAUNCH_ERR_SHAPE )
			return fast;
	}
	return LmDenseRowsC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
		exact, step->multiprocessors, stream);
}

static inline int32_t GemmaLinearBf16(const uint16_t *weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	return GemmaProject(weight, source, destination, (float *)0, rows, input_dimension, output_dimension, step, stream);
}

static inline int32_t GemmaLinearF32(const uint16_t *weight, const uint16_t *source, float *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	return GemmaProject(weight, source, (uint16_t *)0, destination, rows, input_dimension, output_dimension, step, stream);
}

static inline int32_t GemmaExpertProjection(const LmLocalExpertRoutes *routes, const uint16_t *weight, const uint16_t *activation, uint16_t *output, uint32_t down,
	uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	if ( exact == 0u && (routes->rows > 1u || prefill_wave) )
	{
		const bool use_stream = prefill_wave || (down != 0u ? (routes->routes >= 8u) : (routes->rows >= 16u || routes->routes >= 128u));
		if ( use_stream )
		{
			const int32_t launch = LmStreamGemmGroupedC(LM_FMT_BF16, weight, LmScaleTensorNone(), activation, output, routes->group_row_offset,
				down != 0u ? (const uint32_t *)0 : routes->route_source_token, routes->local_experts, routes->routes, input_dimension, output_dimension,
				routes->multiprocessors, stream);
			if ( launch != LM_LAUNCH_ERR_SHAPE )
				return launch;
		}
	}
	return down != 0u ? LmLocalExpertsDownC(LM_FMT_BF16, routes, weight, LmScaleTensorNone(), activation, output, input_dimension, output_dimension, stream, exact) :
		LmLocalExpertsUpC(LM_FMT_BF16, routes, weight, LmScaleTensorNone(), activation, output, input_dimension, output_dimension, stream, exact);
}

static inline void GemmaExpertRoutes(const GemmaState *state, const SparkStageRunnerStep *step, uint32_t rows, LmLocalExpertRoutes *routes)
{
	const GemmaConfig *c = GemmaCfg(state);
	routes->group_row_offset = state->group_row_offset;
	routes->route_source_token = state->route_source_token;
	routes->tile_prefix_up = state->tile_prefix_up;
	routes->tile_prefix_down = state->tile_prefix_down;
	routes->rows = rows;
	routes->routes = rows * c->top_k;
	routes->top_k = c->top_k;
	routes->local_experts = c->local_experts;
	routes->multiprocessors = step->multiprocessors;
}

static inline SparkStatus GemmaBuildRoutesPacked(GemmaState *state, uint32_t rows, uint32_t routes, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, c->top_k, c->local_experts + 1u);
	const uint32_t n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_down = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( Gemma4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream,
			state->route_expert, state->route_weight, routes, c->top_k, c->local_experts + 1u,
			state->group_row_offset, state->route_packed_row, state->route_source_token,
			state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLaunchLocalPrefillAttn(const GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
	uint32_t hd, uint32_t q_warps_ovr, uint32_t gate_mode,
	const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan *plan, uint32_t max_seq_rows, uint32_t rank_heads,
	uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, uint32_t gate_stride, bool use_split_k,
	uint32_t kv_chunk, uint32_t max_chunks)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t v_warps = hd <= 128u ? 1u : (hd / 128u);
	const uint32_t q_warps = GemmaLocalPrefillQWarps(hd, q_warps_ovr);
	const uint32_t attn_threads = q_warps * v_warps * 32u;
	const uint32_t q_tile = q_warps * 16u;
	const uint32_t kv_tile = GemmaLocalPrefillKvTile(hd);
	const uint32_t shared_bytes = GemmaLocalPrefillSharedBytes(hd, q_warps_ovr);
	const uint32_t q_blocks = (max_seq_rows + q_tile - 1u) / q_tile;
	if ( use_split_k )
	{
		const SparkGpuArg a[19] =
		{
			SparkGpuArgP(state->query), SparkGpuArgP(kv_prior), SparkGpuArgP(kv_cur), SparkGpuArgP(step->positions),
			SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgU32(step->rows), SparkGpuArgU32(rank_heads), SparkGpuArgU32(q_first),
			SparkGpuArgU32(group), SparkGpuArgU32(kv_first), SparkGpuArgU32(window), SparkGpuArgF32(c->attention_scale),
			SparkGpuArgP(0), SparkGpuArgU32(0u), SparkGpuArgU32(0u), SparkGpuArgP(0),
			SparkGpuArgU32(kv_chunk / kv_tile), SparkGpuArgU32(max_chunks), SparkGpuArgP(state->received)
		};
		if ( Gemma4Skl2LaunchArgs(GemmaLocalPrefillAttnId(hd, q_warps, true), rank_heads, q_blocks, plan->count * max_chunks, attn_threads, 1u, shared_bytes, stream, a, 19u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const SparkGpuArg m[13] =
		{
			SparkGpuArgP(state->received), SparkGpuArgP(step->positions), SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgP(state->gate_logits),
			SparkGpuArgU32(step->rows), SparkGpuArgU32(rank_heads), SparkGpuArgU32(window), SparkGpuArgU32(kv_chunk),
			SparkGpuArgU32(max_chunks), SparkGpuArgF32(c->attention_scale), SparkGpuArgU32(gate_stride), SparkGpuArgU32(gate_mode),
			SparkGpuArgP(state->merged)
		};
		if ( Gemma4Skl2LaunchArgs(GemmaLocalPrefillMergeId(hd), rank_heads, max_seq_rows, plan->count, hd / 2u, 1u, 0u, stream, m, 13u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const SparkGpuArg a[19] =
	{
		SparkGpuArgP(state->query), SparkGpuArgP(kv_prior), SparkGpuArgP(kv_cur), SparkGpuArgP(step->positions),
		SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgU32(step->rows), SparkGpuArgU32(rank_heads), SparkGpuArgU32(q_first),
		SparkGpuArgU32(group), SparkGpuArgU32(kv_first), SparkGpuArgU32(window), SparkGpuArgF32(c->attention_scale),
		SparkGpuArgP(state->gate_logits), SparkGpuArgU32(gate_stride), SparkGpuArgU32(gate_mode), SparkGpuArgP(state->merged),
		SparkGpuArgU32(0u), SparkGpuArgU32(1u), SparkGpuArgP(0)
	};
	if ( Gemma4Skl2LaunchArgs(GemmaLocalPrefillAttnId(hd, q_warps, false), rank_heads, q_blocks, plan->count, attn_threads, 1u, shared_bytes, stream, a, 19u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLaunchLocalPrefillQDispatch(const GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
	uint32_t hd, uint32_t gate_mode,
	const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan *plan, uint32_t max_seq_rows, uint32_t rank_heads,
	uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, uint32_t gate_stride, bool use_split_k,
	uint32_t kv_chunk, uint32_t max_chunks)
{
	const uint32_t big_qw = GemmaLocalPrefillQWarps(hd, 0u);
	const uint32_t half_qw = big_qw > 1u ? (big_qw / 2u) : 1u;
	const uint32_t big_q_tile = big_qw * 16u;
	const uint32_t z_mult = plan->count * (use_split_k ? max_chunks : 1u);
	if ( hd == 256u )
	{
		const uint32_t q4_ctas = rank_heads * ((max_seq_rows + 63u) / 64u) * z_mult;
		if ( max_seq_rows >= 64u && q4_ctas >= step->multiprocessors )
			return GemmaLaunchLocalPrefillAttn(state, step, stream, hd, 4u, gate_mode, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
				q_first, group, kv_first, window, gate_stride, use_split_k, kv_chunk, max_chunks);
	}
	const uint32_t big_ctas = rank_heads * ((max_seq_rows + big_q_tile - 1u) / big_q_tile) * z_mult;
	const bool use_half_q = (half_qw < big_qw) && (big_ctas < step->multiprocessors);
	return GemmaLaunchLocalPrefillAttn(state, step, stream, hd, use_half_q ? half_qw : 0u, gate_mode, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
		q_first, group, kv_first, window, gate_stride, use_split_k, kv_chunk, max_chunks);
}

static inline SparkStatus GemmaLaunchLocalPrefillGateDispatch(const GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
	bool full, const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan *plan, uint32_t max_seq_rows, uint32_t rank_heads,
	uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, bool fuse_gate, uint64_t buf_cap_bytes)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t hd = full ? c->full_dim : c->sliding_dim;
	const uint32_t kv_chunk = hd == 512u ? 1024u : (hd == 256u ? 256u : 512u);
	const uint32_t gate_stride = c->head_gate != 0u ? (full ? GemmaFullGateRows(c) : GemmaSlidingGateRows(c)) : (rank_heads * hd);
	uint32_t max_chunks = 1u;
	for ( uint32_t s = 0u; s < plan->count; ++s )
	{
		const uint32_t c_base = plan->win_begin[s] / kv_chunk;
		const uint32_t c_end = (plan->old_ctx[s] + plan->row_len[s] - 1u) / kv_chunk + 1u;
		const uint32_t nc = c_end > c_base ? (c_end - c_base) : 1u;
		if ( nc > max_chunks )
			max_chunks = nc;
	}
	const uint64_t cap_need = (uint64_t)max_chunks * GemmaBaseC(state)->max_rows * rank_heads * (hd + 2u) * sizeof(float);
	const bool use_split_k = max_chunks > 1u && cap_need <= buf_cap_bytes;
	const uint32_t gate_mode = !fuse_gate ? 0u : (c->output_gate != 0u ? 1u : (c->head_gate != 0u ? 2u : 0u));
	return GemmaLaunchLocalPrefillQDispatch(state, step, stream, hd, gate_mode, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
		q_first, group, kv_first, window, gate_stride, use_split_k, kv_chunk, max_chunks);
}

static inline SparkStatus GemmaLaunchExactGateOut(const GemmaState *state, const GemmaLayer *layer, uint32_t rows, uint32_t width, uint32_t hd,
	uint32_t gate_stride, bool head_gate, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t id = rows == 1u ? (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r1 : (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r4;
	const SparkGpuArg a[10] =
	{
		SparkGpuArgP(state->merged), SparkGpuArgP(state->gate_logits), SparkGpuArgP(layer->out), SparkGpuArgP(state->partial),
		SparkGpuArgU32(rows), SparkGpuArgU32(width), SparkGpuArgU32(c->hidden), SparkGpuArgU32(hd), SparkGpuArgU32(gate_stride),
		SparkGpuArgU32(head_gate ? 1u : 0u)
	};
	if ( Gemma4Skl2LaunchArgs(id, (c->hidden + 15u) / 16u, 1u, 1u, 128u, 1u, 0u, stream, a, 10u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct GemmaPrefillScanCtx
{
	GemmaPrefillSeqPlan *plan;
	uint32_t window;
	uint32_t kv_tile_align;
	uint32_t grain;
	uint32_t degree;
	uint32_t max_seq_rows;
	uint32_t max_seq_prior;
	uint32_t max_seq_peer;
} GemmaPrefillScanCtx;

static inline void GemmaOnPrefillRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	GemmaPrefillScanCtx *x = (GemmaPrefillScanCtx *)vctx;
	GemmaPrefillSeqPlan *p = x->plan;
	const uint32_t raw_win = (x->window != 0u && old_ctx + 1u > x->window) ? (old_ctx + 1u - x->window) : 0u;
	const uint32_t win_begin = raw_win & ~(x->kv_tile_align - 1u);
	const uint32_t prior_keys = old_ctx > win_begin ? old_ctx - win_begin : 0u;
	const uint32_t b0 = win_begin / x->grain, b1 = (old_ctx + x->grain - 1u) / x->grain;
	const uint32_t peer_keys = prior_keys != 0u ? (((b1 - b0 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[s] = seq_id;
	p->row_begin[s] = r0;
	p->row_len[s] = len;
	p->old_ctx[s] = old_ctx;
	p->win_begin[s] = win_begin;
	p->b0[s] = b0;
	p->prior_off[s] = p->total_prior;
	p->prior_keys[s] = prior_keys;
	p->peer_off[s] = p->total_peer;
	p->peer_keys[s] = peer_keys;
	p->total_prior += prior_keys;
	p->total_peer += peer_keys;
	if ( len > x->max_seq_rows ) x->max_seq_rows = len;
	if ( prior_keys > x->max_seq_prior ) x->max_seq_prior = prior_keys;
	if ( peer_keys > x->max_seq_peer ) x->max_seq_peer = peer_keys;
}

static inline SparkStatus GemmaAttention(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer, bool full)
{
	const GemmaConfig *c = GemmaCfg(state);
	const CudaStageState *base = GemmaBaseC(state);
	const uint32_t hd = full ? c->full_dim : c->sliding_dim;
	const uint32_t kvh = full ? c->full_kv_heads : c->sliding_kv_heads;
	const uint32_t qw = full ? GemmaFullQ(c) : GemmaSlidingQ(c);
	const uint32_t fused = full ? GemmaFullFused(c) : GemmaSlidingFused(c);
	const uint32_t heads = full ? c->full_heads : c->sliding_heads;
	const uint32_t warps = GM_THREADS / LM_WARP_LANES;
	const uint32_t tasks = heads + 2u * kvh;
	const uint32_t local_v = (fused / c->tp_degree) >> 3u;
	const uint32_t rope_w = full ? GemmaFullRopeWidth(c) : hd;
	const uint32_t rot_pairs = full ? c->full_rope_pairs : 0u;
	const uint32_t prep_flags = (c->qk_norm_weighted != 0u ? 1u : 0u) | (c->norm_round_first != 0u ? 2u : 0u) |
		(c->value_norm != 0u ? 4u : 0u) | ((full && c->key_is_value != 0u) ? 8u : 0u) | ((!full || c->full_rope != 0u) ? 16u : 0u);
	const float rope_scale = full ? c->full_rope_scale : 1.0f;
	const uint32_t rows = step->rows, degree = base->tp_degree, local_rows = fused / degree;
	const uint32_t width = qw / degree, exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(heads, hd, degree) * sizeof(float) + c->hidden * sizeof(uint16_t) - 1u) /
		(c->hidden * sizeof(uint16_t));
	const uint64_t stride = units * c->hidden * sizeof(uint16_t) / sizeof(float);
	const LmKvShardView *view = full ? &state->full_views[layer->kv_index] : &state->sliding_views[layer->kv_index];
	bool gate_done = false, gate_applied = false;
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > state->record_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( c->output_gate != 0u || c->head_gate != 0u )
	{
		const uint32_t gate_out = c->output_gate != 0u ? width : (full ? GemmaFullGateRows(c) : GemmaSlidingGateRows(c));
		const bool both_split = local_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && gate_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
		const bool both_nosplit = local_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && gate_out > LM_SKINNY_SPLIT_MAX_OUTPUTS;
		const bool allow_multi = both_split || both_nosplit;
		const bool dual_n_ok = (local_rows & 1u) == 0u && (gate_out & 1u) == 0u && (c->head_gate == 0u || rows <= 128u || local_rows < 640u);
		if ( (prefill_wave || (exact == 0u && rows > 8u)) && (c->hidden & 63u) == 0u && dual_n_ok )
		{
			if ( GemmaDualDenseMma(layer->qkv, layer->gate, state->normed, state->attn_local, state->gate_logits, rows, c->hidden, local_rows, gate_out, stream) == LM_LAUNCH_OK )
				gate_done = true;
		}
		else if ( !prefill_wave && both_split && rows >= 2u && (rows <= 8u || exact != 0u) && c->hidden >= 2048u && (c->hidden & 7u) == 0u )
		{
			SparkGpuError ge;
			if ( rows <= 8u )
			{
				const uint32_t nt = (local_rows + 3u) / 4u + (gate_out + 3u) / 4u;
				ge = Gemma4Skl2_g4_exact_split_dense_r8_b4(nt, 1u, 1u, 0u, 1u, stream,
					layer->qkv, layer->gate, state->normed, state->attn_local, 0, state->gate_logits, 0, rows, c->hidden, local_rows, gate_out);
			}
			else
			{
				const uint32_t nt = (local_rows + 1u) / 2u + (gate_out + 1u) / 2u;
				ge = Gemma4Skl2_g4_exact_split_dense_r16_b2(nt, (rows + 15u) / 16u, 1u, 0u, 1u, stream,
					layer->qkv, layer->gate, state->normed, state->attn_local, 0, state->gate_logits, 0, rows, c->hidden, local_rows, gate_out);
			}
			if ( ge == SPARK_GPU_SUCCESS )
				gate_done = true;
		}
		else if ( !prefill_wave && allow_multi && (rows <= 8u || exact != 0u) )
		{
			const uint32_t allow_split = both_split ? 2u : 0u;
			const LmSkinnyDenseTarget targets[2] =
			{
				{ layer->qkv, state->attn_local, (float *)0, local_rows, local_rows, 0u, LmScaleTensorNone() },
				{ layer->gate, state->gate_logits, (float *)0, gate_out, gate_out, 0u, LmScaleTensorNone() }
			};
			if ( LmSkinnyDenseMultiC(LM_FMT_BF16, targets, 2u, state->normed, rows, c->hidden, stream, exact, allow_split, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) == LM_LAUNCH_OK )
				gate_done = true;
		}
	}
	if ( !gate_done && GemmaLinearBf16(layer->qkv, state->normed, state->attn_local, rows, c->hidden, local_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, local_rows, state->attn_local, state->attn_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t rank_heads = heads / degree;
	const uint32_t group = heads / kvh;
	const bool uniform_kvh = (degree == 1u) || ((heads % degree) == 0u && ((group % rank_heads) == 0u || (rank_heads % group) == 0u));
	const uint32_t q_first = base->tp_rank * rank_heads;
	const uint32_t kv_first = q_first / group;
	const uint32_t kv_last = (q_first + rank_heads - 1u) / group;
	const uint32_t local_kvh = kv_last - kv_first + 1u;
	const uint32_t window = full ? 0u : layer->window;
	const uint32_t grain = view->shard.grain;
	const uint32_t kv_tile_align = GemmaLocalPrefillKvTile(hd);
	GemmaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	GemmaPrefillScanCtx scan = { &plan, window, kv_tile_align, grain, degree, 0u, 0u, 0u };
	bool plan_ok = false;
	if ( prefill_wave && uniform_kvh && (hd % 64u) == 0u )
		plan_ok = CudaStageScanPrefillRunsC(step, GM_PREFILL_MAX_SEQS, &plan.count, GemmaOnPrefillRun, &scan);
	const uint64_t unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t);
	const uint64_t peer_bytes = (uint64_t)plan.total_peer * local_kvh * (2u * hd) * sizeof(uint16_t);
	const uint32_t a2a_units = (degree > 1u && plan.total_prior != 0u) ? (uint32_t)((peer_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
	const uint64_t prior_bytes = (uint64_t)local_kvh * plan.total_prior * (2u * hd) * sizeof(uint16_t);
	const uint64_t buf_cap_bytes = (uint64_t)degree * state->record_stride * sizeof(float);
	const bool use_local_prefill = plan_ok && (uint64_t)degree * a2a_stride_bytes <= buf_cap_bytes && prior_bytes <= buf_cap_bytes;
	const float *inv_freq_ptr = full ? state->full_inv_freq : state->full_inv_freq + (c->full_dim / 2u);
	if ( use_local_prefill )
	{
		uint16_t *kv_cur = state->slot;
		uint16_t *kv_prior = (uint16_t *)state->send;
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuArg pa[25] =
		{
			SparkGpuArgP(state->attn_gathered), SparkGpuArgP(c->qk_norm_weighted != 0u ? layer->q_norm : (const float *)0),
			SparkGpuArgP(c->qk_norm_weighted != 0u ? layer->k_norm : (const float *)0), SparkGpuArgP(step->positions),
			SparkGpuArgP(step->positions), SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(inv_freq_ptr),
			SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query), SparkGpuArgP(kv_cur),
			SparkGpuArgU32(rows), SparkGpuArgU32(heads), SparkGpuArgU32(kvh), SparkGpuArgU32(c->tp_degree), SparkGpuArgU32(local_v),
			SparkGpuArgU32(q_first), SparkGpuArgU32(rank_heads), SparkGpuArgU32(kv_first), SparkGpuArgU32(local_kvh),
			SparkGpuArgU32(rope_w), SparkGpuArgU32(rot_pairs), SparkGpuArgF32(c->norm_epsilon), SparkGpuArgF32(c->query_multiply),
			SparkGpuArgF32(rope_scale), SparkGpuArgU32(prep_flags)
		};
		const SparkGpuError pe = Gemma4Skl2LaunchArgs(GemmaAttnPrepId(hd, true), rows, 1u, 1u, 128u, 1u, 0u, stream, pa, 25u);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( pe != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				if ( Gemma4Skl2_g4_prior_kv_pack_256((scan.max_seq_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream,
						view, step->sequence_of_row, &plan, rank_heads, group, local_kvh, kvh, hd >> 3u, a2a_stride_bytes, state->send) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->send, state->received);
				if ( status != SPARK_STATUS_OK )
					return status;
				if ( Gemma4Skl2_g4_prior_kv_unpack_256((scan.max_seq_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream,
						view->shard.degree, view->shard.grain, state->received, a2a_stride_bytes, &plan, local_kvh, hd >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Gemma4Skl2_g4_prior_kv_direct_256((scan.max_seq_prior + 7u) / 8u, local_kvh, plan.count, 0u, 1u, stream,
					view, step->sequence_of_row, &plan, kv_first, local_kvh, kvh, hd >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const bool fuse_gate = (c->output_gate != 0u || c->head_gate != 0u) && gate_done;
		if ( GemmaLaunchLocalPrefillGateDispatch(state, step, stream, full, kv_prior, kv_cur, &plan, scan.max_seq_rows, rank_heads,
				q_first, group, kv_first, window, fuse_gate, buf_cap_bytes) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		gate_applied = fuse_gate;
	}
	else
	{
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuArg pa[20] =
		{
			SparkGpuArgP(state->attn_gathered), SparkGpuArgP(c->qk_norm_weighted != 0u ? layer->q_norm : (const float *)0),
			SparkGpuArgP(c->qk_norm_weighted != 0u ? layer->k_norm : (const float *)0), SparkGpuArgP(step->positions),
			SparkGpuArgP(step->tree != 0u ? step->slots : step->positions), SparkGpuArgP(step->sequence_of_row),
			SparkGpuArgP(inv_freq_ptr), SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query),
			SparkGpuArgU32(rows), SparkGpuArgU32(heads), SparkGpuArgU32(kvh), SparkGpuArgU32(c->tp_degree), SparkGpuArgU32(local_v),
			SparkGpuArgU32(rope_w), SparkGpuArgU32(rot_pairs), SparkGpuArgF32(c->norm_epsilon), SparkGpuArgF32(c->query_multiply),
			SparkGpuArgF32(rope_scale), SparkGpuArgU32(prep_flags)
		};
		const SparkGpuError pe = Gemma4Skl2LaunchArgs(GemmaAttnPrepId(hd, false), (tasks + warps - 1u) / warps, rows, 1u, GM_THREADS, 1u, 0u, stream, pa, 20u);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( pe != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t fast_gqa_id = (heads % kvh == 0u) ? GemmaGqaDecodeId(hd, heads / kvh) : (uint32_t)GEMMA4SKL2_COUNT;
		if ( fast_gqa_id != (uint32_t)GEMMA4SKL2_COUNT && exact == 0u && step->tree == 0u && rows >= 32u && rows <= 64u )
		{
			const uint32_t dec_threads = (heads / kvh) * 32u;
			const uint32_t gqa_w = LmGqaShardWidth(heads, hd, degree);
			const uint32_t gqa_rec = LmGqaShardRecordFloats(heads, hd, degree);
			const SparkGpuArg da[14] =
			{
				SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query), SparkGpuArgP(step->sequence_of_row),
				SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions), SparkGpuArgF32(c->attention_scale),
				SparkGpuArgP(state->send), SparkGpuArgU64(stride), SparkGpuArgU32(rows), SparkGpuArgU32(window),
				SparkGpuArgU32(kvh), SparkGpuArgU32(heads), SparkGpuArgU32(gqa_w), SparkGpuArgU32(gqa_rec)
			};
			if ( Gemma4Skl2LaunchArgs(fast_gqa_id, rows, kvh, 1u, dec_threads, 1u, 0u, stream, da, 14u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * 2u * kvh * hd * (uint32_t)sizeof(uint16_t),
				2u * kvh * hd * (uint32_t)sizeof(uint16_t), kvh, hd, hd, LmKvShardToAnyView(*view),
				state->query, heads, step->sequence_of_row, step->context_length, step->positions, c->attention_scale,
				state->send, stride, rows, stream, (const uint32_t *)0, 0u, 1u, window,
				step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
				step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( LmGqaShardMergeLaunchC(hd, state->received, stride, degree, heads, base->tp_rank, state->merged, rows, stream, (const float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( c->output_gate != 0u || c->head_gate != 0u )
	{
		if ( !gate_applied )
		{
			const uint32_t gate_out = c->output_gate != 0u ? width : (full ? GemmaFullGateRows(c) : GemmaSlidingGateRows(c));
			if ( !gate_done && GemmaLinearBf16(layer->gate, state->normed, state->gate_logits, rows, c->hidden, gate_out, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( !prefill_wave && rows <= 4u && width >= 256u && width <= 1024u && (width & 7u) == 0u )
				return GemmaLaunchExactGateOut(state, layer, rows, width, hd, gate_out, c->head_gate != 0u, stream);
			if ( c->output_gate != 0u )
			{
				if ( Gemma4Skl2_g4_output_gate_round_256(rows, 1u, 1u, 0u, 1u, stream, state->merged, state->gate_logits, width) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Gemma4Skl2_g4_head_gate_bcast_128(rows, 1u, 1u, 0u, 1u, stream, state->merged, state->gate_logits, width / hd, hd, gate_out) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if ( GemmaLinearBf16(layer->out, state->merged, state->partial, rows, width, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLaunchExactSplitGateUpRows(GemmaState *state, const GemmaLayer *layer, uint32_t act_mode, bool has_router,
	uint32_t rm, uint32_t id, uint32_t rows, uint32_t ffn_rows, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t npg = (rm == 4u || rm == 8u) ? 2u : 1u;
	const uint32_t nt = (ffn_rows + npg - 1u) / npg + (has_router ? (c->experts + 2u * npg - 1u) / (2u * npg) : 0u);
	const SparkGpuArg a[12] =
	{
		SparkGpuArgP(layer->gate_up), SparkGpuArgP(has_router ? layer->router_proj : (const uint16_t *)0),
		SparkGpuArgP(state->normed), SparkGpuArgP(state->intermediate),
		SparkGpuArgP(has_router && c->router_float == 0u ? state->router_logits : (uint16_t *)0),
		SparkGpuArgP(has_router && c->router_float != 0u ? state->router_probs : (float *)0),
		SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(ffn_rows), SparkGpuArgU32(has_router ? c->experts : 0u),
		SparkGpuArgU32(act_mode), SparkGpuArgF32(layer->swiglu_limit)
	};
	if ( Gemma4Skl2LaunchArgs(id, nt, (rows + rm - 1u) / rm, 1u, GM_THREADS, 1u, 0u, stream, a, 12u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLaunchExactSplitGateUp(GemmaState *state, const GemmaLayer *layer, uint32_t act_mode, bool has_router, uint32_t rows, uint32_t ffn_rows, SparkGpuStream stream)
{
	if ( rows == 1u ) return GemmaLaunchExactSplitGateUpRows(state, layer, act_mode, has_router, 1u, (uint32_t)GEMMA4SKL2_g4_exact_split_gu_r1, rows, ffn_rows, stream);
	if ( rows <= 4u ) return GemmaLaunchExactSplitGateUpRows(state, layer, act_mode, has_router, 4u, (uint32_t)GEMMA4SKL2_g4_exact_split_gu_r4, rows, ffn_rows, stream);
	if ( rows <= 8u ) return GemmaLaunchExactSplitGateUpRows(state, layer, act_mode, has_router, 8u, (uint32_t)GEMMA4SKL2_g4_exact_split_gu_r8, rows, ffn_rows, stream);
	return GemmaLaunchExactSplitGateUpRows(state, layer, act_mode, has_router, 16u, (uint32_t)GEMMA4SKL2_g4_exact_split_gu_r16, rows, ffn_rows, stream);
}

static inline SparkStatus GemmaLaunchExactGateUp(GemmaState *state, const GemmaLayer *layer, uint32_t act_mode, uint32_t rows, uint32_t ffn_rows, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t id = rows == 1u ? (uint32_t)GEMMA4SKL2_g4_exact_gate_up_act_r1 :
		rows <= 4u ? (uint32_t)GEMMA4SKL2_g4_exact_gate_up_act_r4 :
		rows <= 8u ? (uint32_t)GEMMA4SKL2_g4_exact_gate_up_act_r8 : (uint32_t)GEMMA4SKL2_g4_exact_gate_up_act_r16;
	const SparkGpuArg a[8] =
	{
		SparkGpuArgP(layer->gate_up), SparkGpuArgP(state->normed), SparkGpuArgP(state->intermediate),
		SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(ffn_rows), SparkGpuArgU32(act_mode), SparkGpuArgF32(layer->swiglu_limit)
	};
	if ( Gemma4Skl2LaunchArgs(id, (ffn_rows + 3u) / 4u, 1u, 1u, 128u, 1u, 0u, stream, a, 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlpGateUpAct(GemmaState *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t act_mode)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows, ffn_rows = layer->ffn_rows, exact = step->commit == 0u ? 1u : 0u;
	const bool prefill_wave = CudaStagePrefillWave(step);
	const bool has_sig_router = c->moe != 0u && c->sigmoid_router != 0u && layer->router_proj != 0;
	bool fused_router = false;
	state->router_fused_done = 0u;
	if ( c->moe != 0u && c->sigmoid_router != 0u )
	{
		if ( has_sig_router && (prefill_wave || (exact == 0u && rows > 8u)) && (c->hidden & 63u) == 0u )
		{
			if ( c->router_float != 0u )
			{
				if ( (prefill_wave || rows >= 64u) && (ffn_rows & 31u) == 0u && (c->experts & 1u) == 0u )
				{
					if ( GemmaDenseGateUpRouterF32Mma(act_mode, layer->gate_up, layer->router_proj, state->normed, state->intermediate,
							state->router_probs, rows, c->hidden, ffn_rows, c->experts, layer->swiglu_limit, stream) != LM_LAUNCH_OK )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					state->router_fused_done = 1u;
					return SPARK_STATUS_OK;
				}
			}
			else
			{
				const uint32_t gu_out = 2u * ffn_rows;
				const bool dual_n_ok = ((gu_out + c->experts <= 1024u) && (gu_out & 15u) == 0u && (c->experts & 15u) == 0u) ||
					((gu_out & 31u) == 0u && (c->experts & 31u) == 0u);
				if ( dual_n_ok && GemmaDualDenseMma(layer->gate_up, layer->router_proj, state->normed, state->gate_up, state->router_logits,
						rows, c->hidden, gu_out, c->experts, stream) == LM_LAUNCH_OK )
				{
					fused_router = true;
					state->router_fused_done = 1u;
				}
			}
		}
	}
	if ( !fused_router && !prefill_wave && (rows <= 8u || exact != 0u) && (c->hidden & 7u) == 0u )
	{
		if ( 2u * ffn_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && c->hidden >= 2048u )
		{
			if ( has_sig_router && c->experts <= LM_SKINNY_SPLIT_MAX_OUTPUTS )
			{
				if ( GemmaLaunchExactSplitGateUp(state, layer, act_mode, true, rows, ffn_rows, stream) != SPARK_STATUS_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				state->router_fused_done = 1u;
				return SPARK_STATUS_OK;
			}
			return GemmaLaunchExactSplitGateUp(state, layer, act_mode, false, rows, ffn_rows, stream);
		}
		if ( 2u * ffn_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && c->hidden >= 256u && rows <= 16u )
			return GemmaLaunchExactGateUp(state, layer, act_mode, rows, ffn_rows, stream);
	}
	if ( !fused_router && (prefill_wave || (exact == 0u && rows > 8u)) && (ffn_rows < 512u || rows > 64u) && (ffn_rows & 15u) == 0u && (c->hidden & 63u) == 0u )
	{
		if ( GemmaDenseGateUpActMma(act_mode, layer->gate_up, state->normed, state->intermediate, rows, c->hidden, ffn_rows, layer->swiglu_limit, step->multiprocessors, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !fused_router && GemmaLinearBf16(layer->gate_up, state->normed, state->gate_up, rows, c->hidden, 2u * ffn_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Gemma4Skl2_g4_gate_up_act_256(LmVecBlocksC(ffn_rows, GM_THREADS), rows, 1u, 0u, 1u, stream,
			state->gate_up, state->intermediate, ffn_rows, act_mode, act_mode == 2u ? layer->swiglu_limit : (float)INFINITY) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlp(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t act_mode = c->gelu_mlp != 0u ? 0u : (layer->swiglu_limit != (float)INFINITY ? 2u : 1u);
	const SparkStatus status = GemmaMlpGateUpAct(state, layer, step, stream, act_mode);
	if ( status != SPARK_STATUS_OK ||
		GemmaLinearBf16(layer->down, state->intermediate, state->partial, step->rows, layer->ffn_rows, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaRunExpertsBody(GemmaState *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream,
	bool gelu, bool has_shared, const uint16_t *act_in, uint16_t *output)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows, routes = rows * c->top_k;
	const bool prefill_wave = CudaStagePrefillWave(step);
	if ( !prefill_wave && rows == 1u )
	{
		const uint32_t w1_blocks = (c->moe_inter + 8u - 1u) / 8u;
		if ( Gemma4Skl2_g4_moe_b1_w1_w3_act_128(w1_blocks, routes, 1u, 0u, 1u, stream,
				layer->moe_w1, layer->moe_w3, act_in, state->packed_weight, state->route_global, state->group_row_offset, state->expert_act,
				c->local_experts, c->hidden, c->moe_inter, gelu ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const bool half_warp = c->moe_inter == 128u;
		const uint32_t w2_cols = half_warp ? 32u : 8u;
		const uint32_t w2_blocks = (c->hidden + w2_cols - 1u) / w2_cols;
		const uint32_t w2_id = half_warp ? (uint32_t)GEMMA4SKL2_g4_moe_b1_w2_fin_hw_128 : (uint32_t)GEMMA4SKL2_g4_moe_b1_w2_fin_fw_128;
		const SparkGpuArg wa[11] =
		{
			SparkGpuArgP(layer->moe_w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert),
			SparkGpuArgP(has_shared ? state->partial : (const uint16_t *)0), SparkGpuArgP(output),
			SparkGpuArgU32(c->top_k), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden),
			SparkGpuArgU32(has_shared ? 1u : 0u)
		};
		if ( Gemma4Skl2LaunchArgs(w2_id, w2_blocks, 1u, 1u, 128u, 1u, 0u, stream, wa, 11u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	LmLocalExpertRoutes expert_routes;
	GemmaExpertRoutes(state, step, rows, &expert_routes);
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const uint32_t local_mean = (routes + c->experts - 1u) / c->experts;
	const bool use_fast_moe = (exact != 0u) || (!prefill_wave && (rows <= 8u || local_mean <= 3u));
	if ( !use_fast_moe && (prefill_wave || rows >= 16u || routes >= 128u) && (c->hidden & 63u) == 0u && (c->moe_inter & 63u) == 0u && c->local_experts <= 256u )
	{
		if ( GemmaMoeW1W3ActMma(state, layer, act_in, rows, step->multiprocessors, gelu, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( c->hidden >= 256u && c->local_experts <= 256u )
	{
		const uint32_t id = local_mean <= 1u ? (uint32_t)GEMMA4SKL2_g4_moe_exact_w1_w3_r4 : (uint32_t)GEMMA4SKL2_g4_moe_exact_w1_w3_r8;
		const SparkGpuArg ea[11] =
		{
			SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(act_in),
			SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
			SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(gelu ? 1u : 0u), SparkGpuArgF32(layer->swiglu_limit)
		};
		if ( Gemma4Skl2LaunchArgs(id, (c->moe_inter + 7u) / 8u, c->local_experts, 1u, 128u, 1u, 0u, stream, ea, 11u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( GemmaExpertProjection(&expert_routes, layer->moe_w1, act_in, state->expert_gate, 0u, c->hidden, c->moe_inter, step, stream) != LM_LAUNCH_OK ||
			GemmaExpertProjection(&expert_routes, layer->moe_w3, act_in, state->expert_up, 0u, c->hidden, c->moe_inter, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Gemma4Skl2_g4_moe_act_packed_256(LmVecBlocksC(c->moe_inter, GM_THREADS), routes, 1u, 0u, 1u, stream,
				state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, c->local_experts,
				state->expert_act, c->moe_inter, gelu ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !use_fast_moe && (prefill_wave || routes >= 8u) && (c->moe_inter & 63u) == 0u && (c->hidden & 63u) == 0u && c->local_experts <= 256u )
	{
		if ( GemmaMoeDownMma(state, layer, rows, step->multiprocessors, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( use_fast_moe && c->moe_inter == 128u && c->local_experts <= 256u )
	{
		if ( Gemma4Skl2_g4_moe_exact_w2_k128_256((c->hidden + 63u) / 64u, c->local_experts, 1u, 0u, 1u, stream,
				layer->moe_w2, state->expert_act, state->group_row_offset, state->expert_out, c->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( use_fast_moe && c->moe_inter >= 256u && c->moe_inter <= 2048u && c->local_experts <= 256u )
	{
		const uint32_t w2_smem = 8u * c->moe_inter * (uint32_t)sizeof(uint16_t);
		const uint32_t stream_w = local_mean <= 8u ? 1u : 0u;
		if ( Gemma4Skl2_g4_moe_exact_w2_gen_128((c->hidden + 7u) / 8u, c->local_experts, 1u, w2_smem, 1u, stream,
				layer->moe_w2, state->expert_act, state->group_row_offset, state->expert_out, c->moe_inter, c->hidden, stream_w) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( GemmaExpertProjection(&expert_routes, layer->moe_w2, state->expert_act, state->expert_out, 1u, c->moe_inter, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t fin_flags = (has_shared ? 1u : 0u) | (c->local_experts == c->experts ? 2u : 0u);
	const uint32_t fin_x = rows >= step->multiprocessors ? 1u : LmVecBlocksC(c->hidden, GM_THREADS);
	if ( Gemma4Skl2_g4_moe_local_finalize_256(fin_x, rows, 1u, 0u, 1u, stream,
			state->expert_out, state->route_packed_row, state->route_expert,
			has_shared ? state->partial : (const uint16_t *)0, output,
			c->top_k, c->local_experts, c->hidden, fin_flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaRouteExperts(GemmaState *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream,
	bool sigmoid, const void *logits_ptr)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows, routes = rows * c->top_k;
	const float *aux_f32 = sigmoid ? layer->expert_bias : layer->expert_scale;
	const uint32_t bf16_in = sigmoid ? (c->router_float != 0u ? 0u : 1u) : 1u;
	if ( routes <= 256u )
	{
		const uint32_t tile_m = LmLaunchGroupedTileM(rows, c->top_k, c->local_experts + 1u);
		const uint32_t n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		const uint32_t n_down = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		const uint32_t id = sigmoid ? (uint32_t)GEMMA4SKL2_g4_moe_sigmoid_route_small_256 : (uint32_t)GEMMA4SKL2_g4_moe_softmax_route_small_256;
		const SparkGpuArg a[22] =
		{
			SparkGpuArgP(logits_ptr), SparkGpuArgP(aux_f32), SparkGpuArgU32(rows), SparkGpuArgU32(c->experts), SparkGpuArgU32(c->top_k),
			SparkGpuArgU32(state->expert_first), SparkGpuArgU32(c->local_experts), SparkGpuArgF32(c->routed_scale), SparkGpuArgU32(bf16_in),
			SparkGpuArgP(step->route_fault), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight), SparkGpuArgP(state->route_global),
			SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->packed_weight),
			SparkGpuArgU32(tile_m), SparkGpuArgU32(n_up), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgU32(n_down), SparkGpuArgP(state->tile_prefix_down)
		};
		if ( Gemma4Skl2LaunchArgs(id, 1u, 1u, 1u, GM_THREADS, 1u, 0u, stream, a, 22u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint32_t warps = GM_THREADS / LM_WARP_LANES;
	const uint32_t id = sigmoid ? (uint32_t)GEMMA4SKL2_g4_moe_sigmoid_topk_local_256 : (uint32_t)GEMMA4SKL2_g4_moe_softmax_topk_local_256;
	const SparkGpuArg a[12] =
	{
		SparkGpuArgP(logits_ptr), SparkGpuArgP(aux_f32), SparkGpuArgU32(rows), SparkGpuArgU32(c->experts), SparkGpuArgU32(c->top_k),
		SparkGpuArgU32(state->expert_first), SparkGpuArgU32(c->local_experts), SparkGpuArgF32(c->routed_scale), SparkGpuArgU32(bf16_in),
		SparkGpuArgP(step->route_fault), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight)
	};
	if ( Gemma4Skl2LaunchArgs(id, (rows + warps - 1u) / warps, 1u, 1u, GM_THREADS, 1u, 0u, stream, a, 12u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return GemmaBuildRoutesPacked(state, rows, routes, stream);
}

static inline SparkStatus GemmaExpertRows(GemmaState *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows;
	if ( GemmaLinearBf16(layer->router_proj, state->attn_full, state->router_logits, rows, c->hidden, c->experts, step, stream) != LM_LAUNCH_OK ||
		GemmaRouteExperts(state, layer, step, stream, false, state->router_logits) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return GemmaRunExpertsBody(state, layer, step, stream, true, false, state->moe_normed, state->partial + (uint64_t)rows * c->hidden);
}

static inline SparkStatus GemmaSigmoidExpertRows(GemmaState *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows;
	const bool already_projected = state->router_fused_done != 0u;
	state->router_fused_done = 0u;
	if ( !already_projected )
	{
		const int32_t st = c->router_float != 0u ?
			GemmaLinearF32(layer->router_proj, state->normed, state->router_probs, rows, c->hidden, c->experts, step, stream) :
			GemmaLinearBf16(layer->router_proj, state->normed, state->router_logits, rows, c->hidden, c->experts, step, stream);
		if ( st != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( GemmaRouteExperts(state, layer, step, stream, true, c->router_float != 0u ? (const void *)state->router_probs : (const void *)state->router_logits) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return GemmaRunExpertsBody(state, layer, step, stream, false, true, state->normed, state->partial + (uint64_t)rows * c->hidden);
}

static inline uint16_t *GemmaBranchRows(GemmaState *state, const SparkStageRunnerStep *step, GemmaBranch branch)
{
	return state->partial + (uint64_t)branch * step->rows * GemmaCfg(state)->hidden;
}

static inline SparkStatus GemmaRmsNorm(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const float *weight)
{
	const GemmaConfig *c = GemmaCfg(state);
	if ( Gemma4Skl2_g4_add_rms_norm_256(step->rows, 1u, 1u, 0u, 1u, stream,
			step->hidden_bf16, 0, weight, state->normed, c->hidden, c->norm_epsilon, c->norm_round_first != 0u ? 1u : 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAddRmsNorm(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, GemmaBranch branch, const float *weight)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t flags = (c->norm_round_first != 0u ? 1u : 0u) | 2u;
	if ( Gemma4Skl2_g4_add_rms_norm_256(step->rows, 1u, 1u, 0u, 1u, stream,
			GemmaBranchRows(state, step, branch), step->hidden_bf16, weight, state->normed, c->hidden, c->norm_epsilon, flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaPostAttnNorm(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer)
{
	const GemmaConfig *c = GemmaCfg(state);
	const bool triple = c->moe != 0u && c->sigmoid_router == 0u;
	const uint32_t flags = (c->norm_round_first != 0u ? 1u : 0u) | (triple ? 4u : 0u);
	if ( Gemma4Skl2_g4_post_norm_add_next_256(step->rows, 1u, 1u, 0u, 1u, stream,
			step->hidden_bf16, state->partial, layer->post_attn_norm, 0, layer->pre_ff_norm, state->normed,
			triple ? layer->router_scale : (const float *)0, triple ? state->attn_full : (uint16_t *)0,
			triple ? layer->pre_ff_norm_2 : (const float *)0, triple ? state->moe_normed : (uint16_t *)0,
			c->hidden, c->post_epsilon, c->norm_epsilon, triple ? (float)(1.0 / sqrt((double)c->hidden)) : 1.0f, flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaPostFfnNorm(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer, const float *next_norm)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows;
	if ( c->moe != 0u )
	{
		if ( Gemma4Skl2_g4_moe_combine_next_256(rows, 1u, 1u, 0u, 1u, stream,
				step->hidden_bf16, state->partial, state->partial + (uint64_t)rows * c->hidden,
				layer->post_ff_norm_1, layer->post_ff_norm_2, layer->post_ff_norm, layer->layer_scalar,
				next_norm, next_norm != 0 ? state->normed : (uint16_t *)0,
				c->hidden, c->post_epsilon, c->norm_epsilon, c->norm_round_first != 0u ? 1u : 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const uint32_t flags = (c->norm_round_first != 0u ? 1u : 0u) | (c->layer_scalar != 0u ? 2u : 0u);
	if ( Gemma4Skl2_g4_post_norm_add_next_256(rows, 1u, 1u, 0u, 1u, stream,
			step->hidden_bf16, state->partial, layer->post_ff_norm, c->layer_scalar != 0u ? layer->layer_scalar : (const float *)0,
			next_norm, next_norm != 0 ? state->normed : (uint16_t *)0, 0, 0, 0, 0,
			c->hidden, c->post_epsilon, c->norm_epsilon, 1.0f, flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAllReduce(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, GemmaBranch branch, uint32_t blocks)
{
	uint16_t *rows = GemmaBranchRows(state, step, branch);
	return CudaStageRound(GemmaBaseC(state), stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, blocks * step->rows, 0u, rows, rows);
}

static inline SparkStatus GemmaLayerDone(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, uint32_t index)
{
	const GemmaConfig *c = GemmaCfg(state);
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->tap_slab != 0 && state->tap_output[index] >= 0 )
	{
		status = NormSkl2_lm_copy_rows_strided_pdl_bf16x8(LmGridBlocksC(GM_THREADS, c->hidden), step->rows, 1u, 0u, 1u, stream,
			step->hidden_bf16, state->tap_slab + (uint64_t)step->dispatch_row_offset * state->tap_stride +
			(uint64_t)state->tap_output[index] * c->hidden, step->rows, c->hidden, state->tap_stride) == SPARK_GPU_SUCCESS
			? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status == SPARK_STATUS_OK )
		CudaStageLayerDone(GemmaBaseC(state), index);
	return status;
}

static inline SparkStatus GemmaStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	GemmaState *state = (GemmaState *)model;
	GemmaFrame *frame = (GemmaFrame *)frame_void;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	SparkGpuStream stream = (SparkGpuStream)queue;
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( step == 0 || step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	frame->step = step;
	frame->stream = stream;
	state->router_fused_done = 0u;
	if ( c->embed_norm != 0u )
	{
		if ( NormSkl2_head_rmsnorm_f32_pdl_bf16(1u, step->rows, 1u, 0u, 1u, stream,
				step->hidden_bf16, 0, step->hidden_bf16, step->rows, 1u, c->hidden, c->norm_epsilon, 1.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( c->embed_scale != 1.0f )
	{
		const uint64_t width = (uint64_t)step->rows * c->hidden;
		if ( NormSkl2_lm_scale_elements_bf16_pdl(LmVecBlocksC(width, GM_THREADS), 1u, 1u, 0u, 1u, stream,
				step->hidden_bf16, width, c->embed_scale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return GemmaRmsNorm(state, step, stream, state->layers[0].input_norm);
}

static inline SparkStatus GemmaStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	GemmaState *state = (GemmaState *)model;
	const GemmaFrame *frame = (const GemmaFrame *)frame_void;
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const GemmaConfig *c = GemmaCfg(state);
	const GemmaLayer *layer = &state->layers[index];
	const bool full = GemmaIsFull(c, index);
	SparkStatus status;
	(void)queue;
	if ( c->pre_norm != 0u )
	{
		const bool moe = c->moe != 0u && index >= c->first_moe_layer;
		const GemmaBranch ffn = moe ? GEMMA_EXPERT_BRANCH : GEMMA_ATTENTION_BRANCH;
		status = GemmaAttention(state, step, stream, layer, full);
		if ( status == SPARK_STATUS_OK )
			status = GemmaAllReduce(state, step, stream, GEMMA_ATTENTION_BRANCH, 1u);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = GemmaAddRmsNorm(state, step, stream, GEMMA_ATTENTION_BRANCH, layer->pre_ff_norm);
		if ( status == SPARK_STATUS_OK )
			status = GemmaMlp(state, step, stream, layer);
		if ( c->moe != 0u && c->sigmoid_router != 0u && status == SPARK_STATUS_OK && moe )
			status = GemmaSigmoidExpertRows(state, layer, step, stream);
		if ( status == SPARK_STATUS_OK )
			status = GemmaAllReduce(state, step, stream, ffn, 1u);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( index + 1u < c->layers )
			status = GemmaAddRmsNorm(state, step, stream, ffn, state->layers[index + 1u].input_norm);
		else
		{
			const uint64_t width = (uint64_t)step->rows * c->hidden;
			if ( NormSkl2_add_elements_pdl_exact_bf16x8(LmVecBlocksC(width, GM_THREADS), 1u, 1u, 0u, 1u, stream,
					step->hidden_bf16, GemmaBranchRows(state, step, ffn), width) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else
	{
		status = GemmaAttention(state, step, stream, layer, full);
		if ( status == SPARK_STATUS_OK )
			status = GemmaAllReduce(state, step, stream, GEMMA_ATTENTION_BRANCH, 1u);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = GemmaPostAttnNorm(state, step, stream, layer);
		if ( status == SPARK_STATUS_OK )
			status = GemmaMlp(state, step, stream, layer);
		if ( c->moe != 0u && status == SPARK_STATUS_OK )
			status = GemmaExpertRows(state, layer, step, stream);
		if ( status == SPARK_STATUS_OK )
			status = GemmaAllReduce(state, step, stream, GEMMA_ATTENTION_BRANCH, c->moe != 0u ? 2u : 1u);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = GemmaPostFfnNorm(state, step, stream, layer, index + 1u < c->layers ? state->layers[index + 1u].input_norm : (const float *)0);
	}
	if ( status == SPARK_STATUS_OK )
		status = CudaStageLaunched();
	if ( status == SPARK_STATUS_OK )
		status = GemmaLayerDone(state, step, stream, index);
	return status;
}

static inline SparkStatus GemmaStepEnd(void *model, void *frame_void, SparkStatus status, void *queue) { (void)model; (void)frame_void; (void)queue; return status; }

static inline SparkStatus GemmaStep(void *model, const SparkStageRunnerStep *step, void *stream_void)
{
	const GemmaConfig *c = GemmaCfg((const GemmaState *)model);
	GemmaFrame frame;
	SparkStatus status = GemmaStepBegin(model, step, &frame, stream_void);
	for ( uint32_t index = 0u; index < c->layers && status == SPARK_STATUS_OK; ++index ) status = GemmaStepLayer(model, &frame, index, stream_void);
	return GemmaStepEnd(model, &frame, status, stream_void);
}

static inline SparkStatus GemmaKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	GemmaState *state = (GemmaState *)model;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const SparkStatus status = CudaStageKeepRowsCheck(base, step, kept);
	if ( status != SPARK_STATUS_OK || step->tree == 0u ) return status;
	const uint32_t full_layers = GemmaCountFull(c), sliding_layers = c->layers - full_layers;
	const uint32_t s_elems = 2u * GemmaSlidingKv(c), f_elems = 2u * GemmaFullKv(c);
	const uint32_t s_bytes = s_elems * (uint32_t)sizeof(uint16_t), f_bytes = f_elems * (uint32_t)sizeof(uint16_t);
	CudaStageKeepMoveViewsC(c->page_slots, c->page_slots * s_bytes, s_bytes, base, state->sliding_views, sliding_layers, s_elems, step->rows, step, kept, stream, false);
	CudaStageKeepMoveViewsC(c->page_slots, c->page_slots * f_bytes, f_bytes, base, state->full_views, full_layers, f_elems, step->rows, step, kept, stream, false);
	return CudaStageLaunched();
}

static inline uint64_t GemmaPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	GemmaState *state = (GemmaState *)model;
	CudaStageState *base = GemmaBase(state);
	const GemmaConfig *c = GemmaCfg(state);
	const uint64_t rows = base->max_rows, width = rows * c->hidden * sizeof(uint16_t), routes = rows * c->top_k;
	const uint64_t groups = c->moe != 0u ? c->local_experts + 2u : 0u;
	const uint32_t max_fused = GemmaMaxFused(c), max_q = GemmaMaxQ(c), max_kv = GemmaMaxKv(c);
	const CudaStageSlice plan[] =
	{
		{ (void **)&state->normed, width }, { (void **)&state->partial, c->moe != 0u ? 2u * width : width },
		{ (void **)&state->attn_local, rows * (max_fused / base->tp_degree) * sizeof(uint16_t) },
		{ (void **)&state->attn_gathered, rows * max_fused * sizeof(uint16_t) }, { (void **)&state->attn_full, rows * max_fused * sizeof(uint16_t) },
		{ (void **)&state->query, rows * max_q * sizeof(uint16_t) }, { (void **)&state->key, rows * max_kv * sizeof(uint16_t) },
		{ (void **)&state->value, rows * max_kv * sizeof(uint16_t) }, { (void **)&state->slot, rows * 2u * max_kv * sizeof(uint16_t) },
		{ (void **)&state->send, (uint64_t)base->tp_degree * state->record_stride * sizeof(float) },
		{ (void **)&state->received, (uint64_t)base->tp_degree * state->record_stride * sizeof(float) },
		{ (void **)&state->merged, rows * (max_q / base->tp_degree) * sizeof(uint16_t) },
		{ (void **)&state->gate_logits, c->output_gate != 0u ? rows * (max_q / base->tp_degree) * sizeof(uint16_t) : c->head_gate != 0u ? rows * GemmaMaxGateRows(c) * sizeof(uint16_t) : 0u },
		{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * sizeof(uint16_t) }, { (void **)&state->intermediate, rows * state->ffn_rows * sizeof(uint16_t) },
		{ (void **)&state->full_inv_freq, lane == 0u ? (c->full_dim / 2u + c->sliding_dim / 2u) * sizeof(float) : 0u },
		{ (void **)&state->moe_normed, c->moe != 0u ? width : 0u }, { (void **)&state->router_logits, rows * c->experts * sizeof(uint16_t) },
		{ (void **)&state->router_probs, rows * c->experts * sizeof(float) }, { (void **)&state->route_expert, routes * sizeof(uint32_t) },
		{ (void **)&state->route_global, routes * sizeof(uint32_t) }, { (void **)&state->route_weight, routes * sizeof(float) },
		{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) }, { (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
		{ (void **)&state->route_source_token, routes * sizeof(uint32_t) }, { (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
		{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) }, { (void **)&state->packed_weight, routes * sizeof(float) },
		{ (void **)&state->expert_gate, routes * c->moe_inter * sizeof(uint16_t) }, { (void **)&state->expert_up, routes * c->moe_inter * sizeof(uint16_t) },
		{ (void **)&state->expert_act, routes * c->moe_inter * sizeof(uint16_t) }, { (void **)&state->expert_out, routes * c->hidden * sizeof(uint16_t) },
		{ (void **)&base->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus GemmaPrepare(void *model, const SparkStageRunnerConfiguration *configuration)
{
	GemmaState *state = (GemmaState *)model;
	(void)configuration;
	for ( uint32_t index = 0u; index < GemmaCfg(state)->layers; ++index ) state->tap_output[index] = -1;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaShapeFn(void *model)
{
	GemmaState *state = (GemmaState *)model;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	const uint64_t full = LmGqaShardRecordFloats(c->full_heads, c->full_dim, base->tp_degree);
	const uint64_t sliding = LmGqaShardRecordFloats(c->sliding_heads, c->sliding_dim, base->tp_degree);
	state->record_stride = CudaStageRecordStride(base->max_rows, full > sliding ? full : sliding, c->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t GemmaAccepts(const SparkStageRunnerConfiguration *configuration) { return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u; }

static inline SparkStatus GemmaConfigFn(void *model, const SparkStageRunnerConfiguration *configuration)
{
	GemmaState *state = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(state);
	const CudaStagePackCheck checks[] =
	{
		{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", c->hidden }, { "layers", c->layers },
		{ "vocab_rows", c->vocab / configuration->tp_degree }, { "sliding_window", c->window }
	};
	SparkStatus status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, checks);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkNamedPackConfigU32(&state->pack.pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( state->ffn_rows == 0u || state->ffn_rows % 64u != 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if ( c->moe != 0u )
	{
		const uint32_t expected_first = c->local_experts == c->experts ? 0u : configuration->tp_rank * c->local_experts;
		const CudaStagePackCheck moe[] =
		{
			{ "experts", c->experts }, { "local_experts", c->local_experts }, { "expert_first", expected_first }, { "top_k", c->top_k }
		};
		status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, moe);
		if ( status != SPARK_STATUS_OK )
			return status;
		state->expert_first = expected_first;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaHeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	GemmaState *state = (GemmaState *)model;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	geometry->tree_verify = 1u;
	geometry->head_norm_round_first = c->norm_round_first != 0u ? 1u : 0u;
	geometry->logit_softcap = c->logit_softcap;
	geometry->logit_scale = c->logit_scale;
	if ( c->embed_alias_count != 0u )
	{
		geometry->embed_alias_first = c->embed_alias_first;
		geometry->embed_alias_count = c->embed_alias_count;
		geometry->embed_alias_row = c->embed_alias_row;
	}
	return CudaStageHeadCheckC(c->tag, &state->pack.pack, base->tp_degree, c->vocab, c->hidden, geometry, c->untied_head == 0u, false, false);
}

static inline SparkStatus GemmaLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *tensors)
{
	GemmaState *state = (GemmaState *)model;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	GemmaLayer *layer = &state->layers[index];
	const bool full = GemmaIsFull(c, index);
	const uint64_t hidden = c->hidden, norm = hidden * sizeof(float);
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint64_t offset, bytes;
	uint32_t gate_rows = 0u;
	snprintf(key, sizeof(key), "layers.%u.ffn_gate_up", index);
	layer->gate_up_rows = 0u;
	if ( SparkNamedPackTensorRange(&state->pack.pack, c->tag, key, "bf16", &offset, &bytes, &layer->gate_up_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	CudaStageTensorsAdd(tensors, "attn_qkv", "bf16", (uint64_t)((full ? GemmaFullFused(c) : GemmaSlidingFused(c)) / base->tp_degree) * hidden * sizeof(uint16_t), (const void **)&layer->qkv, 0u);
	CudaStageTensorsAdd(tensors, "attn_out", "bf16", hidden * ((full ? GemmaFullQ(c) : GemmaSlidingQ(c)) / base->tp_degree) * sizeof(uint16_t), (const void **)&layer->out, 0u);
	CudaStageTensorsAdd(tensors, "ffn_gate_up", "bf16", (uint64_t)layer->gate_up_rows * hidden * sizeof(uint16_t), (const void **)&layer->gate_up, 0u);
	CudaStageTensorsAdd(tensors, "ffn_down", "bf16", hidden * (layer->gate_up_rows / 2u) * sizeof(uint16_t), (const void **)&layer->down, 0u);
	CudaStageTensorsAdd(tensors, "input_norm", "f32", norm, (const void **)&layer->input_norm, 0u);
	if ( c->pre_norm == 0u )
		CudaStageTensorsAdd(tensors, "post_attn_norm", "f32", norm, (const void **)&layer->post_attn_norm, 0u);
	CudaStageTensorsAdd(tensors, "pre_ff_norm", "f32", norm, (const void **)&layer->pre_ff_norm, 0u);
	if ( c->pre_norm == 0u )
		CudaStageTensorsAdd(tensors, "post_ff_norm", "f32", norm, (const void **)&layer->post_ff_norm, 0u);
	if ( c->layer_scalar != 0u )
		CudaStageTensorsAdd(tensors, "layer_scalar", "f32", (uint64_t)sizeof(float), (const void **)&layer->layer_scalar, 0u);
	if ( c->qk_norm_weighted != 0u )
	{
		CudaStageTensorsAdd(tensors, "attn_q_norm", "f32", (uint64_t)(full ? c->full_dim : c->sliding_dim) * sizeof(float), (const void **)&layer->q_norm, 0u);
		CudaStageTensorsAdd(tensors, "attn_k_norm", "f32", (uint64_t)(full ? c->full_dim : c->sliding_dim) * sizeof(float), (const void **)&layer->k_norm, 0u);
	}
	if ( c->output_gate != 0u )
		CudaStageTensorsAdd(tensors, "attn_gate", "bf16", ((full ? GemmaFullQ(c) : GemmaSlidingQ(c)) / base->tp_degree) * hidden * sizeof(uint16_t), (const void **)&layer->gate, 0u);
	if ( c->head_gate != 0u )
	{
		snprintf(key, sizeof(key), "layers.%u.attn_gate", index);
		if ( SparkNamedPackTensorRange(&state->pack.pack, c->tag, key, "bf16", &offset, &bytes, &gate_rows) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		const uint32_t expect_gate = full ? GemmaFullGateRows(c) : GemmaSlidingGateRows(c);
		if ( gate_rows != expect_gate )
		{
			fprintf(stderr, "%s: layer %u attn_gate has %u rows, the rank's padded head count is %u\n", c->tag, index, gate_rows, expect_gate);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		CudaStageTensorsAdd(tensors, "attn_gate", "bf16", (uint64_t)gate_rows * hidden * sizeof(uint16_t), (const void **)&layer->gate, 0u);
	}
	if ( (c->sigmoid_router != 0u && index >= c->first_moe_layer) || (c->moe != 0u && c->sigmoid_router == 0u) )
	{
		const uint64_t experts = (uint64_t)c->local_experts * c->moe_inter * hidden * sizeof(uint16_t);
		CudaStageTensorsAdd(tensors, "router_proj", "bf16", (uint64_t)c->experts * hidden * sizeof(uint16_t), (const void **)&layer->router_proj, 0u);
		if ( c->sigmoid_router != 0u )
			CudaStageTensorsAdd(tensors, "expert_bias", "f32", (uint64_t)c->experts * sizeof(float), (const void **)&layer->expert_bias, 0u);
		else
		{
			CudaStageTensorsAdd(tensors, "router_scale", "f32", norm, (const void **)&layer->router_scale, 0u);
			CudaStageTensorsAdd(tensors, "expert_scale", "f32", (uint64_t)c->experts * sizeof(float), (const void **)&layer->expert_scale, 0u);
		}
		CudaStageTensorsAdd(tensors, "moe_w1", "bf16", experts, (const void **)&layer->moe_w1, 0u);
		CudaStageTensorsAdd(tensors, "moe_w3", "bf16", experts, (const void **)&layer->moe_w3, 0u);
		CudaStageTensorsAdd(tensors, "moe_w2", "bf16", experts, (const void **)&layer->moe_w2, 0u);
		if ( c->sigmoid_router == 0u )
		{
			CudaStageTensorsAdd(tensors, "post_ff_norm_1", "f32", norm, (const void **)&layer->post_ff_norm_1, 0u);
			CudaStageTensorsAdd(tensors, "pre_ff_norm_2", "f32", norm, (const void **)&layer->pre_ff_norm_2, 0u);
			CudaStageTensorsAdd(tensors, "post_ff_norm_2", "f32", norm, (const void **)&layer->post_ff_norm_2, 0u);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLayerBoundFn(void *model, uint32_t index)
{
	GemmaState *state = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(state);
	GemmaLayer *layer = &state->layers[index];
	layer->ffn_rows = layer->gate_up_rows / 2u;
	if ( layer->gate_up_rows % 128u != 0u || layer->ffn_rows == 0u || layer->ffn_rows > state->ffn_rows )
	{
		fprintf(stderr, "%s: layer %u ffn_gate_up has %u rows; a rank holds gate|up in 64-row blocks of at most %u rows each\n", c->tag,
			index, layer->gate_up_rows, state->ffn_rows);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaArrangeFn(void *model)
{
	GemmaState *state = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(state);
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t index = 0u; index < c->layers; ++index )
	{
		GemmaLayer *layer = &state->layers[index];
		layer->kv_index = GemmaIsFull(c, index) ? full++ : sliding++;
		layer->window = GemmaLayerWindow(c, index);
		layer->swiglu_limit = GemmaLayerSwigluLimit(c, index);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaUploadFn(void *model)
{
	GemmaState *state = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(state);
	float inv_freq[512u];
	const uint32_t pairs = c->full_dim / 2u;
	if ( pairs > 512u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t pair = 0u; pair < pairs; ++pair )
	{
		if ( c->full_rope_pairs != 0u )
			inv_freq[pair] = pair < c->full_rope_pairs ? (float)(1.0 / pow((double)c->full_theta, 2.0 * pair / (double)c->full_dim)) : 0.0f;
		else
			inv_freq[pair] = 0.0f;
	}
	if ( c->yarn_factor > 1.0f )
	{
		const SparkRopePlanDomain yarn = { c->full_theta, c->yarn_factor, c->yarn_original, c->yarn_beta_fast, c->yarn_beta_slow, c->full_rope_scale,
			GemmaFullRopeWidth(c) };
		memset(inv_freq, 0, pairs * sizeof(float));
		SparkRopePlanBuildYarnInvFrequency(&yarn, inv_freq);
		if ( SparkRopePlanYarnTableIsValid(&yarn, inv_freq) == 0u )
		{
			fprintf(stderr, "%s: the YaRN inverse-frequency table is invalid\n", c->tag);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	if ( Gemma4Skl2_g4_init_sliding_inv_freq_256(1u, 1u, 1u, 0u, 1u, (SparkGpuStream)0,
			state->full_inv_freq + pairs, c->sliding_dim / 2u, c->sliding_dim, log2f(c->sliding_theta)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpy(state->full_inv_freq, inv_freq, (uint64_t)pairs * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	GemmaState *state = (GemmaState *)model;
	if ( state == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const GemmaConfig *c = GemmaCfg(state);
	return CudaStageTapPlanApplyC(c->tag, "a layer output is its residual after the feed-forward add", plan, state->tap_output, c->layers, &state->tap_slab, &state->tap_stride, 0);
}

static inline uint32_t GemmaReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const GemmaState *state = (const GemmaState *)model;
	return CudaStageStandardReport(GemmaBaseC(state), fields, state->ffn_rows, state->expert_first);
}

static inline void GemmaLaneSharedCopy(void *to, const void *from)
{
	GemmaState *dst = (GemmaState *)to;
	const GemmaState *src = (const GemmaState *)from;
	dst->full_inv_freq = src->full_inv_freq;
	dst->pack.base.kv_error = src->pack.base.kv_error;
}

static inline void GemmaInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const GemmaConfig *c)
{
	const uint32_t full_layers = GemmaCountFull(c), sliding_layers = c->layers - full_layers;
	const uint32_t s_bytes = 2u * GemmaSlidingKv(c) * (uint32_t)sizeof(uint16_t), f_bytes = 2u * GemmaFullKv(c) * (uint32_t)sizeof(uint16_t);
	memset(kv, 0, 2u * sizeof(kv[0]));
	kv[0].pool = 0u; kv[0].layers = sliding_layers; kv[0].page_slots = c->page_slots; kv[0].page_bytes = c->page_slots * s_bytes; kv[0].slot_bytes = s_bytes; kv[0].views_offset = offsetof(GemmaState, sliding_views);
	kv[1].pool = 1u; kv[1].layers = full_layers; kv[1].page_slots = c->page_slots; kv[1].page_bytes = c->page_slots * f_bytes; kv[1].slot_bytes = f_bytes; kv[1].views_offset = offsetof(GemmaState, full_views);
	memset(spec, 0, sizeof(*spec));
	spec->tag = c->tag; spec->report_tag = c->report_tag; spec->cfg = c; spec->tp_degree = c->tp_degree; spec->hidden = c->hidden; spec->vocab = c->vocab;
	spec->layers = c->layers; spec->epsilon = c->norm_epsilon; spec->pack_alignment = GEMMA_PACK_ALIGNMENT; spec->has_lanes = 1u; spec->has_pack = 1u;
	spec->state_bytes = (uint32_t)sizeof(GemmaState); spec->kv = kv; spec->kv_count = 2u; spec->accepts = GemmaAccepts; spec->prepare = GemmaPrepare;
	spec->config = GemmaConfigFn; spec->shape = GemmaShapeFn; spec->plan = GemmaPlan; spec->head = GemmaHeadFn; spec->layer_tensors = GemmaLayerTensorsFn;
	spec->layer_bound = GemmaLayerBoundFn; spec->arrange = GemmaArrangeFn; spec->upload = GemmaUploadFn; spec->report_fields = GemmaReportFieldsFn;
	spec->lane_shared_copy = GemmaLaneSharedCopy;
}

#define GEMMA_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN) \
	static SparkStatus PREFIX##Open(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom) \
	{ \
		static CudaStageKvViewDesc kv[2]; \
		static SparkGpuStageSpec spec; \
		GemmaInitSpec(kv, &spec, &(CFG)); \
		return SparkGpuStageOpen(&spec, req, model, geom); \
	} \
	const SparkStageRunnerModelInterface *INTERFACE_FN(void) \
	{ \
		static const SparkStageRunnerModelInterface kInterface = \
		{ \
			SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, TAG_STR, NAME_STR, "official", PREFIX##Open, SparkGpuStageDenseManifest, \
			SparkGpuStageBind, SparkGpuStageClose, GemmaStep, SparkGpuStageUnsupportedSideband, SparkGpuStageAttachKv, \
			SparkGpuStageRecurrentCopy, SparkGpuStageResetSlot, SparkGpuStageProbeBuffers, SparkGpuStageReport, \
			0, SparkGpuStageLane, GemmaKeepRows, GemmaTapPlan, 0, 0, 0, GemmaStepBegin, 0, GemmaStepLayer, 0, GemmaStepEnd, \
			(uint32_t)sizeof(GemmaFrame), 0u, 0 \
		}; \
		return &kInterface; \
	}
