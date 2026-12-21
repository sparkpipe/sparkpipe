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
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/gqa_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk_group.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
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
	uint32_t experts, local_experts, top_k, moe_inter, full_rope_dim, first_moe_layer;
	uint32_t embed_alias_first, embed_alias_count, embed_alias_row;
	uint32_t key_is_value, embed_norm, output_gate, untied_head, moe;
	uint32_t head_gate, norm_round_first, qk_norm_weighted, value_norm;
	uint32_t full_rope, gelu_mlp, layer_scalar, pre_norm, sigmoid_router, router_float, layer_table, skip_qk_norm;
	float sliding_theta, full_theta, embed_scale, logit_softcap, logit_scale;
	float norm_epsilon, post_epsilon, query_multiply, attention_scale;
	float routed_scale, full_rope_scale, yarn_factor, yarn_original, yarn_beta_fast, yarn_beta_slow;
	GemmaLayerWindowFn layer_window;
	GemmaLayerLimitFn layer_swiglu_limit;
	const char *tag, *name, *report_tag;
} GemmaConfig;

static inline bool GemmaIsFull(const GemmaConfig *c, uint32_t i) { return c->layer_table != 0u ? (c->layer_window(i) == 0u) : ((i % c->period) == c->phase); }
static inline uint32_t GemmaLayerWindow(const GemmaConfig *c, uint32_t i) { return c->layer_table != 0u ? c->layer_window(i) : (GemmaIsFull(c, i) ? 0u : c->window); }
static inline float GemmaLayerSwigluLimit(const GemmaConfig *c, uint32_t i) { return c->layer_table != 0u ? c->layer_swiglu_limit(i) : (float)INFINITY; }
static inline uint32_t GemmaCountFull(const GemmaConfig *c) { uint32_t n = 0u; for ( uint32_t i = 0u; i < c->layers; ++i ) n += GemmaIsFull(c, i) ? 1u : 0u; return n; }
static inline uint32_t GemmaSlidingQ(const GemmaConfig *c) { return c->sliding_heads * c->sliding_dim; }
static inline uint32_t GemmaSlidingKv(const GemmaConfig *c) { return c->sliding_kv_heads * c->sliding_dim; }
static inline uint32_t GemmaSlidingFused(const GemmaConfig *c) { return GemmaSlidingQ(c) + 2u * GemmaSlidingKv(c); }
static inline uint32_t GemmaFullQ(const GemmaConfig *c) { return c->full_heads * c->full_dim; }
static inline uint32_t GemmaFullKv(const GemmaConfig *c) { return c->full_kv_heads * c->full_dim; }
static inline uint32_t GemmaFullFused(const GemmaConfig *c) { return GemmaFullQ(c) + (c->key_is_value != 0u ? 1u : 2u) * GemmaFullKv(c); }
static inline uint32_t GemmaMaxU32(uint32_t a, uint32_t b) { return a > b ? a : b; }
static inline uint32_t GemmaFullRopeWidth(const GemmaConfig *c) { return c->full_rope_dim != 0u ? c->full_rope_dim : c->full_dim; }
static inline uint32_t GemmaGateRows(const GemmaConfig *c, bool full) { return ((full ? c->full_heads : c->sliding_heads) / c->tp_degree + 1u) & ~1u; }
static inline uint32_t GemmaLocalPrefillKvTile(uint32_t hd) { return hd <= 128u ? 64u : 32u; }
static inline uint32_t GemmaLocalPrefillQWarps(uint32_t hd, uint32_t ovr) { return ovr != 0u ? ovr : (hd <= 128u ? 4u : 2u); }
static inline uint32_t GemmaHdIdx(uint32_t hd) { return hd == 128u ? 0u : (hd == 256u ? 1u : 2u); }

static inline uint32_t GemmaLocalPrefillAttnId(uint32_t hd, uint32_t qw, bool chunked)
{
	const uint32_t c = chunked ? 1u : 0u;
	if ( hd == 128u )
	{
		static const uint32_t k[2][2] = { { GEMMA4SKL2_g4_local_prefill_attn_128_q2, GEMMA4SKL2_g4_local_prefill_attn_128_q2_c }, { GEMMA4SKL2_g4_local_prefill_attn_128_q4, GEMMA4SKL2_g4_local_prefill_attn_128_q4_c } };
		return k[qw == 2u ? 0u : 1u][c];
	}
	if ( hd == 256u )
	{
		static const uint32_t k[3][2] = { { GEMMA4SKL2_g4_local_prefill_attn_256_q1, GEMMA4SKL2_g4_local_prefill_attn_256_q1_c }, { GEMMA4SKL2_g4_local_prefill_attn_256_q2, GEMMA4SKL2_g4_local_prefill_attn_256_q2_c }, { GEMMA4SKL2_g4_local_prefill_attn_256_q4, GEMMA4SKL2_g4_local_prefill_attn_256_q4_c } };
		return k[qw == 1u ? 0u : (qw == 4u ? 2u : 1u)][c];
	}
	static const uint32_t k[2][2] = { { GEMMA4SKL2_g4_local_prefill_attn_512_q1, GEMMA4SKL2_g4_local_prefill_attn_512_q1_c }, { GEMMA4SKL2_g4_local_prefill_attn_512_q2, GEMMA4SKL2_g4_local_prefill_attn_512_q2_c } };
	return k[qw == 1u ? 0u : 1u][c];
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

static inline bool GemmaCodecOk(uint32_t c) { return c == SPARK_WEIGHT_CODEC_BF16 || c == SPARK_WEIGHT_CODEC_FP8_E4M3 || c == SPARK_WEIGHT_CODEC_NVFP4_E2M1; }
static inline const char *GemmaCodecKind(uint32_t c) { return c == SPARK_WEIGHT_CODEC_FP8_E4M3 ? "fp8_e4m3" : (c == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "nvfp4_e2m1" : "bf16"); }
static inline const char *GemmaCodecScaleKind(uint32_t c) { return c == SPARK_WEIGHT_CODEC_FP8_E4M3 ? "f32" : (c == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "ue4m3_f32_global" : 0); }

typedef struct GemmaLayer
{
	const void *qkv, *out, *gate_up, *down, *gate, *moe_w1, *moe_w3, *moe_w2;
	const void *qkv_s, *out_s, *gu_s, *dn_s, *gate_s, *w1_s, *w3_s, *w2_s;
	const uint16_t *router_proj;
	const float *input_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm, *layer_scalar, *q_norm, *k_norm;
	const float *router_scale, *expert_scale, *post_ff_norm_1, *pre_ff_norm_2, *post_ff_norm_2, *expert_bias;
	uint32_t kv_index, ffn_rows, gate_up_rows, window;
	float swiglu_limit;
} GemmaLayer;

typedef struct GemmaState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, expert_first, router_fused_done, linear_codec, expert_codec;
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

static_assert(sizeof(GemmaPrefillSeqPlan) == 2572u, "GemmaPrefillSeqPlan matches skl2 blob[2572, 4]");
static_assert(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");

typedef struct GemmaFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } GemmaFrame;

static inline CudaStageState *GemmaBase(GemmaState *s) { return &s->pack.base; }
static inline const CudaStageState *GemmaBaseC(const GemmaState *s) { return &s->pack.base; }
static inline const GemmaConfig *GemmaCfg(const GemmaState *s) { return (const GemmaConfig *)s->pack.base.spec->cfg; }
static inline uint16_t *GemmaBranchRows(GemmaState *s, const SparkStageRunnerStep *st, GemmaBranch b) { return s->partial + (uint64_t)b * st->rows * GemmaCfg(s)->hidden; }

static inline int32_t GemmaLaunchMma(uint32_t tm, uint32_t tn, uint32_t threads, uint32_t id,
	const uint16_t *w0, const uint16_t *w1, const uint16_t *src, uint16_t *o0, uint16_t *o1,
	uint32_t rows, uint32_t K, uint32_t n0, uint32_t n1, SparkGpuStream s)
{
	const uint32_t nt = (n0 + tn - 1u) / tn + (n1 != 0u ? (n1 + tn - 1u) / tn : 0u);
	LmWeightPrefetchNote(s, w0, (uint64_t)n0 * K * sizeof(uint16_t));
	if ( w1 != 0 && n1 != 0u ) LmWeightPrefetchNote(s, w1, (uint64_t)n1 * K * sizeof(uint16_t));
	const SparkGpuArg a[9] = { SparkGpuArgP(w0), SparkGpuArgP(w1), SparkGpuArgP(src), SparkGpuArgP(o0), SparkGpuArgP(o1),
		SparkGpuArgU32(rows), SparkGpuArgU32(K), SparkGpuArgU32(n0), SparkGpuArgU32(n1) };
	return Gemma4Skl2LaunchArgs(id, ((rows + tm - 1u) / tm) * nt, 1u, 1u, threads, 1u, tn == 128u ? 98304u : 0u, s, a, 9u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaDenseMma(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N, uint32_t sms, SparkGpuStream s)
{
	if ( rows > 96u && N >= 512u && ((rows + 127u) / 128u) * ((N + 127u) / 128u) * 2u >= (sms != 0u ? sms : 48u) )
		return GemmaLaunchMma(128u, 128u, 256u, (uint32_t)GEMMA4SKL2_g4_dense_mma_128x128, w, 0, src, dst, 0, rows, K, N, 0u, s);
	if ( rows > 128u && N >= 512u )
		return GemmaLaunchMma(128u, 64u, 256u, (uint32_t)GEMMA4SKL2_g4_dense_mma_128x64, w, 0, src, dst, 0, rows, K, N, 0u, s);
	uint32_t tm = 64u, tn = 64u, th = 256u, id = (uint32_t)GEMMA4SKL2_g4_dense_mma_64x64;
	if ( rows <= 16u ) {
		tm = 16u;
		if ( N <= 1024u ) { tn = 16u; th = 32u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_16x16; }
		else if ( N >= 4096u && (N & 63u) == 0u ) { tn = 64u; th = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_16x64; }
		else { tn = 32u; th = 64u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_16x32; }
	} else if ( rows <= 32u ) { tm = 32u; tn = N <= 1024u ? 16u : 32u; th = N <= 1024u ? 64u : 128u; id = N <= 1024u ? (uint32_t)GEMMA4SKL2_g4_dense_mma_32x16 : (uint32_t)GEMMA4SKL2_g4_dense_mma_32x32; }
	else if ( rows <= 64u ) { tn = N <= 1024u ? 16u : 32u; th = 128u; id = N <= 1024u ? (uint32_t)GEMMA4SKL2_g4_dense_mma_64x16 : (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32; }
	else if ( (rows <= 128u && !(N >= 2048u && (N & 63u) == 0u)) || N <= 256u ) { tn = 32u; th = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32; }
	return GemmaLaunchMma(tm, tn, th, id, w, 0, src, dst, 0, rows, K, N, 0u, s);
}

static inline int32_t GemmaDualDenseMma(const uint16_t *w0, const uint16_t *w1, const uint16_t *src, uint16_t *o0, uint16_t *o1,
	uint32_t rows, uint32_t K, uint32_t n0, uint32_t n1, SparkGpuStream s)
{
	const bool sn = (n0 + n1) <= 1024u;
	uint32_t tm = 64u, tn = 64u, th = 256u, id = (uint32_t)GEMMA4SKL2_g4_dense_mma_64x64;
	if ( rows <= 16u ) { tm = 16u; tn = sn ? 16u : 32u; th = sn ? 32u : 64u; id = sn ? (uint32_t)GEMMA4SKL2_g4_dense_mma_16x16 : (uint32_t)GEMMA4SKL2_g4_dense_mma_16x32; }
	else if ( rows <= 32u ) { tm = 32u; tn = sn ? 16u : 32u; th = sn ? 64u : 128u; id = sn ? (uint32_t)GEMMA4SKL2_g4_dense_mma_32x16 : (uint32_t)GEMMA4SKL2_g4_dense_mma_32x32; }
	else if ( rows <= 64u && sn ) { tn = 16u; th = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_64x16; }
	else if ( rows > 96u && ((rows + 127u) / 128u) * ((n0 + 127u) / 128u + (n1 != 0u ? (n1 + 127u) / 128u : 0u)) >= 24u ) { tm = 128u; tn = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_128x128; }
	else if ( rows <= 128u ) { tn = 32u; th = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_64x32; }
	else if ( rows > 1024u ) { tm = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_mma_128x64; }
	return GemmaLaunchMma(tm, tn, th, id, w0, w1, src, o0, o1, rows, K, n0, n1, s);
}

static inline int32_t GemmaLaunchGateUpActMma(uint32_t tm, uint32_t tn, uint32_t threads, uint32_t smem, bool router, uint32_t id,
	const uint16_t *gu_w, const uint16_t *rt_w, const uint16_t *act, uint16_t *out_inter, float *rt_f32,
	uint32_t rows, uint32_t K, uint32_t ffn_rows, uint32_t experts, uint32_t act_mode, float limit, SparkGpuStream stream)
{
	const uint32_t nt = (ffn_rows + tn - 1u) / tn + (router ? (experts + tn - 1u) / tn : 0u);
	LmWeightPrefetchNote(stream, gu_w, (uint64_t)2u * ffn_rows * K * sizeof(uint16_t));
	if ( router && rt_w != 0 ) LmWeightPrefetchNote(stream, rt_w, (uint64_t)experts * K * sizeof(uint16_t));
	const SparkGpuArg a[11] = { SparkGpuArgP(gu_w), SparkGpuArgP(rt_w), SparkGpuArgP(act), SparkGpuArgP(out_inter), SparkGpuArgP(rt_f32),
		SparkGpuArgU32(rows), SparkGpuArgU32(K), SparkGpuArgU32(ffn_rows), SparkGpuArgU32(experts), SparkGpuArgU32(act_mode), SparkGpuArgF32(limit) };
	return Gemma4Skl2LaunchArgs(id, (rows + tm - 1u) / tm, nt, 1u, threads, 1u, smem, stream, a, 11u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaMoeW1W3ActMma(const GemmaState *state, const GemmaLayer *layer, const uint16_t *act, uint32_t rows, uint32_t sms, bool gelu, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t mean = (rows * c->top_k + c->experts - 1u) / c->experts;
	const uint32_t tm = (c->local_experts < 64u && mean >= 50u) ? 128u : mean >= 22u ? 64u : mean >= 10u ? 32u : 16u;
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, state->group_row_offset, state->tile_prefix_up, CudaStageTileShift(tm), c->moe_inter / 64u, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	static const uint32_t kIds[4] = { GEMMA4SKL2_g4_moe_mma_w1_act_m16, GEMMA4SKL2_g4_moe_mma_w1_act_m32, GEMMA4SKL2_g4_moe_mma_w1_act_m64, GEMMA4SKL2_g4_moe_mma_w1_act_m128 };
	const uint32_t smem = (tm == 64u ? 2u : 3u) * (tm + 128u) * 128u;
	const SparkGpuArg a[13] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(act), SparkGpuArgP(state->packed_weight),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
		SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(gelu ? 1u : 0u), SparkGpuArgF32(layer->swiglu_limit) };
	return Gemma4Skl2LaunchArgs(kIds[CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(sms, smem), 1u, 1u, tm == 16u ? 128u : 256u, 1u, smem, stream, a, 13u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaMoeDownMma(const GemmaState *state, const GemmaLayer *layer, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t stream_out = c->local_experts == c->experts ? 1u : 0u, mean = (rows * c->top_k + c->experts - 1u) / c->experts;
	const uint32_t tm = (c->moe_inter != 128u && (c->hidden & 127u) == 0u && mean >= 96u) ? 128u : mean >= 22u ? 64u : mean >= 10u ? 32u : 16u;
	if ( c->moe_inter == 128u && (c->hidden & 127u) == 0u )
	{
		if ( Gemma4Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, state->group_row_offset, state->tile_prefix_down, CudaStageTileShift(tm), c->hidden / 128u, c->local_experts) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		static const uint32_t kK128[3] = { GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m16, GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m32, GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m64 };
		const uint32_t smem = 2u * (tm + 128u) * 128u;
		const SparkGpuArg a[10] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
			SparkGpuArgP(state->tile_prefix_down), SparkGpuArgP(state->expert_out), SparkGpuArgU32(0u), SparkGpuArgU32(c->hidden / 128u),
			SparkGpuArgU32(stream_out), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
		return Gemma4Skl2LaunchArgs(kK128[CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(sms, smem), 1u, 1u, 256u, 1u, smem, stream, a, 10u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	const uint32_t tn = (tm >= 64u && (c->hidden & 127u) == 0u) ? 128u : 64u;
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, state->group_row_offset, state->tile_prefix_down, CudaStageTileShift(tm), c->hidden / tn, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	const uint32_t id = tm == 16u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_16x64 : tm == 32u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_32x64 :
		tm == 128u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_128x128 : tn == 128u ? (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_64x128 : (uint32_t)GEMMA4SKL2_g4_moe_mma_w2_64x64;
	const uint32_t smem = (tm == 64u ? 2u : 3u) * (tm + tn) * 128u;
	const SparkGpuArg a[9] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->tile_prefix_down), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter),
		SparkGpuArgU32(c->hidden), SparkGpuArgU32(stream_out) };
	return Gemma4Skl2LaunchArgs(id, CudaStagePersistentBlocks(sms, smem), 1u, 1u, tm == 16u ? 128u : 256u, 1u, smem, stream, a, 9u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaExactDenseLaunch(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t K, uint32_t N, SparkGpuStream s)
{
	LmWeightPrefetchNote(s, w, (uint64_t)N * K * sizeof(uint16_t));
	if ( N <= LM_SKINNY_SPLIT_MAX_OUTPUTS && K >= 2048u )
		return (rows <= 8u
			? Gemma4Skl2_g4_exact_split_dense_r8_b4((N + 3u) / 4u, 1u, 1u, 0u, 1u, s, w, 0, src, dst, dst_f32, 0, 0, rows, K, N, 0u)
			: Gemma4Skl2_g4_exact_split_dense_r16_b2((N + 1u) / 2u, (rows + 15u) / 16u, 1u, 0u, 1u, s, w, 0, src, dst, dst_f32, 0, 0, rows, K, N, 0u)) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	if ( K >= 256u )
	{
		const SparkGpuError e = rows <= 4u ? Gemma4Skl2_g4_exact_dense_w1x4_r4_n4((N + 15u) / 16u, 1u, 1u, 0u, 1u, s, w, src, dst, dst_f32, rows, K, N) :
			rows <= 8u ? Gemma4Skl2_g4_exact_dense_w1x4_r8_n2((N + 7u) / 8u, 1u, 1u, 0u, 1u, s, w, src, dst, dst_f32, rows, K, N) :
			rows <= 16u ? Gemma4Skl2_g4_exact_dense_w1x4_r16_n2((N + 7u) / 8u, 1u, 1u, 0u, 1u, s, w, src, dst, dst_f32, rows, K, N) :
			Gemma4Skl2_g4_exact_dense_w2x4_r16_n2_sw((N + 7u) / 8u, (rows + 31u) / 32u, 1u, 0u, 1u, s, w, src, dst, dst_f32, rows, K, N);
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( K != 128u && K != 64u ) return LM_LAUNCH_ERR_SHAPE;
	static const uint32_t kSm[2][3] = {
		{ GEMMA4SKL2_g4_exact_smallk_l8_r4, GEMMA4SKL2_g4_exact_smallk_l8_r8, GEMMA4SKL2_g4_exact_smallk_l8_r16 },
		{ GEMMA4SKL2_g4_exact_smallk_l16_r4, GEMMA4SKL2_g4_exact_smallk_l16_r8, GEMMA4SKL2_g4_exact_smallk_l16_r16 }
	};
	const uint32_t rm = rows <= 4u ? 4u : (rows <= 8u ? 8u : 16u), ct = K == 128u ? 16u : 32u;
	const SparkGpuArg a[6] = { SparkGpuArgP(w), SparkGpuArgP(src), SparkGpuArgP(dst), SparkGpuArgP(dst_f32), SparkGpuArgU32(rows), SparkGpuArgU32(N) };
	return Gemma4Skl2LaunchArgs(kSm[K == 128u ? 1u : 0u][rows <= 4u ? 0u : (rows <= 8u ? 1u : 2u)], (N + ct - 1u) / ct, (rows + rm - 1u) / rm, 1u, 128u, 1u, 0u, s, a, 6u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaProject(uint32_t codec, const void *w, const void *ws, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows,
	uint32_t K, uint32_t N, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill = CudaStagePrefillWave(step);
	if ( codec == SPARK_WEIGHT_CODEC_BF16 )
	{
		const bool mma_n_ok = (N & 31u) == 0u || (N <= 1024u && (N & 15u) == 0u);
		if ( (prefill || (exact == 0u && rows > 8u)) && dst_f32 == 0 && (K & 63u) == 0u && mma_n_ok )
			return GemmaDenseMma((const uint16_t *)w, src, dst, rows, K, N, step->multiprocessors, stream);
		if ( !prefill && rows >= 2u && (K & 7u) == 0u )
		{
			const int32_t fast = GemmaExactDenseLaunch((const uint16_t *)w, src, dst, dst_f32, rows, K, N, stream);
			if ( fast != LM_LAUNCH_ERR_SHAPE ) return fast;
		}
	}
	return LmLinearDispatchC(LmWeightCodecFormatC(codec), w, LmWeightCodecScaleTensorC(codec, ws, 1u, N, K), src, dst, dst_f32, rows, K, N, prefill, exact, step->multiprocessors, stream);
}

static inline int32_t GemmaExpertProjection(uint32_t codec, const LmLocalExpertRoutes *r, const void *w, const void *ws, const uint16_t *act, uint16_t *out, uint32_t down,
	uint32_t K, uint32_t N, const SparkStageRunnerStep *step, SparkGpuStream s)
{
	const uint32_t exact = step->commit == 0u ? 1u : 0u;
	const bool prefill = CudaStagePrefillWave(step);
	const LmWeightFormat fmt = LmWeightCodecFormatC(codec);
	const LmScaleTensor sc = LmWeightCodecScaleTensorC(codec, ws, r->local_experts, N, K);
	if ( exact == 0u && LmFormatInfo(fmt).stream_supported != 0u && (prefill || (r->rows > 1u && (down != 0u ? r->routes >= 8u : (r->rows >= 16u || r->routes >= 128u)))) )
	{
		const int32_t st = LmStreamGemmGroupedC(fmt, w, sc, act, out, r->group_row_offset, down != 0u ? 0 : r->route_source_token, r->local_experts, r->routes, K, N, r->multiprocessors, s);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return down != 0u ? LmLocalExpertsDownC(fmt, r, w, sc, act, out, K, N, s, exact) : LmLocalExpertsUpC(fmt, r, w, sc, act, out, K, N, s, exact);
}

static inline SparkStatus GemmaLaunchLocalPrefill(const GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
	bool full, const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan *plan, uint32_t max_seq_rows, uint32_t rank_heads,
	uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, bool fuse_gate, uint64_t buf_cap_bytes)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t hd = full ? c->full_dim : c->sliding_dim, kv_chunk = hd == 512u ? 1024u : (hd == 256u ? 256u : 512u);
	const uint32_t gate_stride = c->head_gate != 0u ? GemmaGateRows(c, full) : (rank_heads * hd);
	uint32_t max_chunks = 1u;
	for ( uint32_t s = 0u; s < plan->count; ++s )
	{
		const uint32_t c0 = plan->win_begin[s] / kv_chunk, c1 = (plan->old_ctx[s] + plan->row_len[s] - 1u) / kv_chunk + 1u;
		if ( c1 > c0 && c1 - c0 > max_chunks ) max_chunks = c1 - c0;
	}
	const bool split_k = max_chunks > 1u && (uint64_t)max_chunks * GemmaBaseC(state)->max_rows * rank_heads * (hd + 2u) * sizeof(float) <= buf_cap_bytes;
	const uint32_t gate_mode = !fuse_gate ? 0u : (c->output_gate != 0u ? 1u : (c->head_gate != 0u ? 2u : 0u));
	const uint32_t big_qw = GemmaLocalPrefillQWarps(hd, 0u), half_qw = big_qw > 1u ? (big_qw / 2u) : 1u, z_mult = plan->count * (split_k ? max_chunks : 1u);
	uint32_t q_warps = big_qw;
	if ( hd == 256u && max_seq_rows >= 64u && rank_heads * ((max_seq_rows + 63u) / 64u) * z_mult >= step->multiprocessors ) q_warps = 4u;
	else if ( half_qw < big_qw && rank_heads * ((max_seq_rows + big_qw * 16u - 1u) / (big_qw * 16u)) * z_mult < step->multiprocessors ) q_warps = half_qw;
	const uint32_t v_warps = hd <= 128u ? 1u : (hd / 128u), kv_tile = GemmaLocalPrefillKvTile(hd);
	const uint32_t sh = 2u * kv_tile * hd * 2u + (v_warps > 1u ? q_warps * v_warps * (kv_tile / 2u) * 32u * 4u : 0u);
	const uint32_t q_blocks = (max_seq_rows + q_warps * 16u - 1u) / (q_warps * 16u);
	const SparkGpuArg a[19] = {
		SparkGpuArgP(state->query), SparkGpuArgP(kv_prior), SparkGpuArgP(kv_cur), SparkGpuArgP(step->positions),
		SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgU32(step->rows), SparkGpuArgU32(rank_heads), SparkGpuArgU32(q_first),
		SparkGpuArgU32(group), SparkGpuArgU32(kv_first), SparkGpuArgU32(window), SparkGpuArgF32(c->attention_scale),
		SparkGpuArgP(split_k ? 0 : state->gate_logits), SparkGpuArgU32(split_k ? 0u : gate_stride), SparkGpuArgU32(split_k ? 0u : gate_mode),
		SparkGpuArgP(split_k ? 0 : state->merged), SparkGpuArgU32(split_k ? kv_chunk / kv_tile : 0u), SparkGpuArgU32(split_k ? max_chunks : 1u),
		SparkGpuArgP(split_k ? state->received : 0)
	};
	if ( Gemma4Skl2LaunchArgs(GemmaLocalPrefillAttnId(hd, q_warps, split_k), rank_heads, q_blocks, z_mult, q_warps * v_warps * 32u, 1u, sh, stream, a, 19u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( split_k )
	{
		static const uint32_t kMerge[3] = { GEMMA4SKL2_g4_local_prefill_merge_128, GEMMA4SKL2_g4_local_prefill_merge_256, GEMMA4SKL2_g4_local_prefill_merge_512 };
		const SparkGpuArg m[13] = { SparkGpuArgP(state->received), SparkGpuArgP(step->positions), SparkGpuArgBuf(plan, 2572u, 4u), SparkGpuArgP(state->gate_logits),
			SparkGpuArgU32(step->rows), SparkGpuArgU32(rank_heads), SparkGpuArgU32(window), SparkGpuArgU32(kv_chunk), SparkGpuArgU32(max_chunks),
			SparkGpuArgF32(c->attention_scale), SparkGpuArgU32(gate_stride), SparkGpuArgU32(gate_mode), SparkGpuArgP(state->merged) };
		if ( Gemma4Skl2LaunchArgs(kMerge[GemmaHdIdx(hd)], rank_heads, max_seq_rows, plan->count, hd / 2u, 1u, 0u, stream, m, 13u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

typedef struct GemmaPrefillScanCtx
{
	GemmaPrefillSeqPlan *plan;
	uint32_t window, kv_tile_align, grain, degree, max_seq_rows, max_seq_prior, max_seq_peer;
} GemmaPrefillScanCtx;

static inline void GemmaOnPrefillRun(void *vctx, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	GemmaPrefillScanCtx *x = (GemmaPrefillScanCtx *)vctx;
	GemmaPrefillSeqPlan *p = x->plan;
	const uint32_t raw_win = (x->window != 0u && old_ctx + 1u > x->window) ? (old_ctx + 1u - x->window) : 0u;
	const uint32_t wb = raw_win & ~(x->kv_tile_align - 1u), pk = old_ctx > wb ? old_ctx - wb : 0u;
	const uint32_t b0 = wb / x->grain, b1 = (old_ctx + x->grain - 1u) / x->grain;
	const uint32_t peerk = pk != 0u ? (((b1 - b0 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[s] = seq_id; p->row_begin[s] = r0; p->row_len[s] = len; p->old_ctx[s] = old_ctx; p->win_begin[s] = wb; p->b0[s] = b0;
	p->prior_off[s] = p->total_prior; p->prior_keys[s] = pk; p->peer_off[s] = p->total_peer; p->peer_keys[s] = peerk;
	p->total_prior += pk; p->total_peer += peerk;
	if ( len > x->max_seq_rows ) x->max_seq_rows = len;
	if ( pk > x->max_seq_prior ) x->max_seq_prior = pk;
	if ( peerk > x->max_seq_peer ) x->max_seq_peer = peerk;
}

static inline SparkStatus GemmaAttention(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer, bool full)
{
	const GemmaConfig *c = GemmaCfg(state);
	const CudaStageState *base = GemmaBaseC(state);
	const uint32_t hd = full ? c->full_dim : c->sliding_dim, kvh = full ? c->full_kv_heads : c->sliding_kv_heads;
	const uint32_t qw = full ? GemmaFullQ(c) : GemmaSlidingQ(c), fused = full ? GemmaFullFused(c) : GemmaSlidingFused(c);
	const uint32_t heads = full ? c->full_heads : c->sliding_heads, warps = GM_THREADS / LM_WARP_LANES;
	const uint32_t rows = step->rows, degree = base->tp_degree, local_rows = fused / degree, width = qw / degree;
	const uint32_t exact = step->commit == 0u ? 1u : 0u, local_v = local_rows >> 3u;
	const uint32_t prep_flags = (c->qk_norm_weighted != 0u ? 1u : 0u) | (c->norm_round_first != 0u ? 2u : 0u) |
		(c->value_norm != 0u ? 4u : 0u) | ((full && c->key_is_value != 0u) ? 8u : 0u) | ((!full || c->full_rope != 0u) ? 16u : 0u) | (c->skip_qk_norm != 0u ? 32u : 0u);
	const bool prefill_wave = CudaStagePrefillWave(step);
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(heads, hd, degree) * sizeof(float) + c->hidden * sizeof(uint16_t) - 1u) / (c->hidden * sizeof(uint16_t));
	const uint64_t stride = units * c->hidden * sizeof(uint16_t) / sizeof(float);
	const LmKvShardView *view = full ? &state->full_views[layer->kv_index] : &state->sliding_views[layer->kv_index];
	const bool has_gate = c->output_gate != 0u || c->head_gate != 0u;
	const uint32_t gate_out = c->output_gate != 0u ? width : GemmaGateRows(c, full);
	bool gate_done = false, gate_applied = false;
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > state->record_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const bool lin_bf16 = state->linear_codec == SPARK_WEIGHT_CODEC_BF16;
	if ( has_gate && lin_bf16 )
	{
		const bool both_split = local_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && gate_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
		const bool allow_multi = both_split || (local_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && gate_out > LM_SKINNY_SPLIT_MAX_OUTPUTS);
		const bool dual_n_ok = (local_rows & 1u) == 0u && (gate_out & 1u) == 0u && (c->head_gate == 0u || rows <= 128u || local_rows < 640u);
		if ( (prefill_wave || (exact == 0u && rows > 8u)) && (c->hidden & 63u) == 0u && dual_n_ok )
			gate_done = GemmaDualDenseMma((const uint16_t *)layer->qkv, (const uint16_t *)layer->gate, state->normed, state->attn_local, state->gate_logits, rows, c->hidden, local_rows, gate_out, stream) == LM_LAUNCH_OK;
		else if ( !prefill_wave && both_split && rows >= 2u && (rows <= 8u || exact != 0u) && c->hidden >= 2048u && (c->hidden & 7u) == 0u )
			gate_done = (rows <= 8u
				? Gemma4Skl2_g4_exact_split_dense_r8_b4((local_rows + 3u) / 4u + (gate_out + 3u) / 4u, 1u, 1u, 0u, 1u, stream, layer->qkv, layer->gate, state->normed, state->attn_local, 0, state->gate_logits, 0, rows, c->hidden, local_rows, gate_out)
				: Gemma4Skl2_g4_exact_split_dense_r16_b2((local_rows + 1u) / 2u + (gate_out + 1u) / 2u, (rows + 15u) / 16u, 1u, 0u, 1u, stream, layer->qkv, layer->gate, state->normed, state->attn_local, 0, state->gate_logits, 0, rows, c->hidden, local_rows, gate_out)) == SPARK_GPU_SUCCESS;
		else if ( !prefill_wave && allow_multi && (rows <= 8u || exact != 0u) )
		{
			const LmSkinnyDenseTarget t[2] = { { layer->qkv, state->attn_local, 0, local_rows, local_rows, 0u, LmScaleTensorNone() }, { layer->gate, state->gate_logits, 0, gate_out, gate_out, 0u, LmScaleTensorNone() } };
			gate_done = LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, state->normed, rows, c->hidden, stream, exact, both_split ? 2u : 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) == LM_LAUNCH_OK;
		}
	}
	if ( !gate_done && GemmaProject(state->linear_codec, layer->qkv, layer->qkv_s, state->normed, state->attn_local, 0, rows, c->hidden, local_rows, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageAllGather(base, stream, rows, local_rows, c->hidden, state->attn_local, state->attn_gathered);
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t rank_heads = heads / degree, group = heads / kvh, q_first = base->tp_rank * rank_heads;
	const uint32_t kv_first = q_first / group, local_kvh = (q_first + rank_heads - 1u) / group - kv_first + 1u, window = full ? 0u : layer->window;
	const bool uniform_kvh = (degree == 1u) || ((heads % degree) == 0u && ((group % rank_heads) == 0u || (rank_heads % group) == 0u));
	GemmaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	GemmaPrefillScanCtx scan = { &plan, window, GemmaLocalPrefillKvTile(hd), view->shard.grain, degree, 0u, 0u, 0u };
	const bool plan_ok = prefill_wave && uniform_kvh && (hd % 64u) == 0u && CudaStageScanPrefillRunsC(step, GM_PREFILL_MAX_SEQS, &plan.count, GemmaOnPrefillRun, &scan);
	const uint64_t unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t), buf_cap_bytes = (uint64_t)degree * state->record_stride * sizeof(float);
	const uint32_t a2a_units = (degree > 1u && plan.total_prior != 0u) ? (uint32_t)(((uint64_t)plan.total_peer * local_kvh * (2u * hd) * sizeof(uint16_t) + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride = (uint64_t)a2a_units * unit_bytes, prior_bytes = (uint64_t)local_kvh * plan.total_prior * (2u * hd) * sizeof(uint16_t);
	const float *inv_freq = full ? state->full_inv_freq : state->full_inv_freq + (c->full_dim / 2u);
	static const uint32_t kPrep[2][3] = {
		{ GEMMA4SKL2_g4_attn_prep_store_128, GEMMA4SKL2_g4_attn_prep_store_256, GEMMA4SKL2_g4_attn_prep_store_512 },
		{ GEMMA4SKL2_g4_attn_prep_store_local_128, GEMMA4SKL2_g4_attn_prep_store_local_256, GEMMA4SKL2_g4_attn_prep_store_local_512 }
	};
	if ( plan_ok && (uint64_t)degree * a2a_stride <= buf_cap_bytes && prior_bytes <= buf_cap_bytes )
	{
		uint16_t *kv_prior = (uint16_t *)state->send;
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuArg pa[25] = {
			SparkGpuArgP(state->attn_gathered), SparkGpuArgP(c->qk_norm_weighted ? layer->q_norm : 0), SparkGpuArgP(c->qk_norm_weighted ? layer->k_norm : 0),
			SparkGpuArgP(step->positions), SparkGpuArgP(step->positions), SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(inv_freq),
			SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query), SparkGpuArgP(state->slot), SparkGpuArgU32(rows), SparkGpuArgU32(heads),
			SparkGpuArgU32(kvh), SparkGpuArgU32(c->tp_degree), SparkGpuArgU32(local_v), SparkGpuArgU32(q_first), SparkGpuArgU32(rank_heads),
			SparkGpuArgU32(kv_first), SparkGpuArgU32(local_kvh), SparkGpuArgU32(full ? GemmaFullRopeWidth(c) : hd), SparkGpuArgU32(full ? c->full_rope_pairs : 0u),
			SparkGpuArgF32(c->norm_epsilon), SparkGpuArgF32(c->query_multiply), SparkGpuArgF32(full ? c->full_rope_scale : 1.0f), SparkGpuArgU32(prep_flags)
		};
		const SparkGpuError pe = Gemma4Skl2LaunchArgs(kPrep[1][GemmaHdIdx(hd)], rows, 1u, 1u, 128u, 1u, 0u, stream, pa, 25u);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				if ( Gemma4Skl2_g4_prior_kv_pack_256((scan.max_seq_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, rank_heads, group, local_kvh, kvh, hd >> 3u, a2a_stride, state->send) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->send, state->received);
				if ( status != SPARK_STATUS_OK ) return status;
				if ( Gemma4Skl2_g4_prior_kv_unpack_256((scan.max_seq_peer + 7u) / 8u, degree, plan.count, 0u, 1u, stream, view->shard.degree, view->shard.grain, state->received, a2a_stride, &plan, local_kvh, hd >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( Gemma4Skl2_g4_prior_kv_direct_256((scan.max_seq_prior + 7u) / 8u, local_kvh, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, kv_first, local_kvh, kvh, hd >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		gate_applied = has_gate && gate_done;
		if ( GemmaLaunchLocalPrefill(state, step, stream, full, kv_prior, state->slot, &plan, scan.max_seq_rows, rank_heads, q_first, group, kv_first, window, gate_applied, buf_cap_bytes) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const SparkGpuArg pa[20] = {
			SparkGpuArgP(state->attn_gathered), SparkGpuArgP(c->qk_norm_weighted ? layer->q_norm : 0), SparkGpuArgP(c->qk_norm_weighted ? layer->k_norm : 0),
			SparkGpuArgP(step->positions), SparkGpuArgP(step->tree != 0u ? step->slots : step->positions), SparkGpuArgP(step->sequence_of_row),
			SparkGpuArgP(inv_freq), SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query), SparkGpuArgU32(rows), SparkGpuArgU32(heads),
			SparkGpuArgU32(kvh), SparkGpuArgU32(c->tp_degree), SparkGpuArgU32(local_v), SparkGpuArgU32(full ? GemmaFullRopeWidth(c) : hd),
			SparkGpuArgU32(full ? c->full_rope_pairs : 0u), SparkGpuArgF32(c->norm_epsilon), SparkGpuArgF32(c->query_multiply),
			SparkGpuArgF32(full ? c->full_rope_scale : 1.0f), SparkGpuArgU32(prep_flags)
		};
		const SparkGpuError pe = Gemma4Skl2LaunchArgs(kPrep[0][GemmaHdIdx(hd)], (heads + 2u * kvh + warps - 1u) / warps, rows, 1u, GM_THREADS, 1u, 0u, stream, pa, 20u);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t fast_id = (heads % kvh == 0u) ? GemmaGqaDecodeId(hd, group) : (uint32_t)GEMMA4SKL2_COUNT;
		if ( fast_id != (uint32_t)GEMMA4SKL2_COUNT && exact == 0u && step->tree == 0u && rows >= 16u && rows * kvh >= 64u && rows <= 64u )
		{
			const SparkGpuArg da[14] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query), SparkGpuArgP(step->sequence_of_row),
				SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions), SparkGpuArgF32(c->attention_scale), SparkGpuArgP(state->send),
				SparkGpuArgU64(stride), SparkGpuArgU32(rows), SparkGpuArgU32(window), SparkGpuArgU32(kvh), SparkGpuArgU32(heads),
				SparkGpuArgU32(LmGqaShardWidth(heads, hd, degree)), SparkGpuArgU32(LmGqaShardRecordFloats(heads, hd, degree)) };
			if ( Gemma4Skl2LaunchArgs(fast_id, rows, kvh, 1u, group * 32u, 1u, 0u, stream, da, 14u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * 2u * kvh * hd * (uint32_t)sizeof(uint16_t), 2u * kvh * hd * (uint32_t)sizeof(uint16_t),
				kvh, hd, hd, LmKvShardToAnyView(*view), state->query, heads, step->sequence_of_row, step->context_length, step->positions, c->attention_scale,
				state->send, stride, rows, stream, 0, 0u, 1u, window, step->tree ? step->fork_positions : 0, step->tree ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
		if ( status != SPARK_STATUS_OK ) return status;
		if ( LmGqaShardMergeLaunchC(hd, state->received, stride, degree, heads, base->tp_rank, state->merged, rows, stream, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( has_gate && !gate_applied )
	{
		const uint32_t gcodec = c->output_gate != 0u ? state->linear_codec : SPARK_WEIGHT_CODEC_BF16;
		if ( !gate_done && GemmaProject(gcodec, layer->gate, layer->gate_s, state->normed, state->gate_logits, 0, rows, c->hidden, gate_out, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( lin_bf16 && !prefill_wave && (rows <= 8u || exact != 0u) && width >= 256u && width <= 1024u && (width & 7u) == 0u )
		{
			const SparkGpuArg a[10] = { SparkGpuArgP(state->merged), SparkGpuArgP(state->gate_logits), SparkGpuArgP(layer->out), SparkGpuArgP(state->partial),
				SparkGpuArgU32(rows), SparkGpuArgU32(width), SparkGpuArgU32(c->hidden), SparkGpuArgU32(hd), SparkGpuArgU32(gate_out), SparkGpuArgU32(c->head_gate != 0u ? 1u : 0u) };
			if ( Gemma4Skl2LaunchArgs(rows == 1u ? (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r1 : (rows <= 4u ? (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r4 : (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r8), (c->hidden + 15u) / 16u, rows <= 4u ? 1u : (rows + 7u) / 8u, 1u, 128u, 1u, 0u, stream, a, 10u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		const SparkGpuError ge = c->output_gate != 0u
			? Gemma4Skl2_g4_output_gate_round_256(rows, 1u, 1u, 0u, 1u, stream, state->merged, state->gate_logits, width)
			: Gemma4Skl2_g4_head_gate_bcast_128(rows, 1u, 1u, 0u, 1u, stream, state->merged, state->gate_logits, width / hd, hd, gate_out);
		if ( ge != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( GemmaProject(state->linear_codec, layer->out, layer->out_s, state->merged, state->partial, 0, rows, width, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlp(GemmaState *state, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows, ffn = layer->ffn_rows, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t act_mode = c->gelu_mlp != 0u ? 0u : (layer->swiglu_limit != (float)INFINITY ? 2u : 1u);
	const bool prefill = CudaStagePrefillWave(step), has_rt = c->moe != 0u && c->sigmoid_router != 0u && layer->router_proj != 0;
	const bool lin_bf16 = state->linear_codec == SPARK_WEIGHT_CODEC_BF16;
	bool fused_rt = false, done = false;
	state->router_fused_done = 0u;
	if ( lin_bf16 && has_rt && (prefill || (exact == 0u && rows > 8u)) && (c->hidden & 63u) == 0u )
	{
		if ( c->router_float != 0u )
		{
			if ( (prefill || rows >= 64u) && (ffn & 31u) == 0u && (c->experts & 1u) == 0u )
			{
				const uint32_t tm = rows <= 16u ? 16u : (rows <= 32u ? 32u : 64u), th = rows <= 16u ? 64u : (rows <= 32u ? 128u : 256u);
				const uint32_t id = rows <= 16u ? (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_16x32 : (rows <= 32u ? (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_32x32 : (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_64x32);
				if ( GemmaLaunchGateUpActMma(tm, 32u, th, 0u, true, id, (const uint16_t *)layer->gate_up, layer->router_proj, state->normed, state->intermediate, state->router_probs, rows, c->hidden, ffn, c->experts, act_mode, layer->swiglu_limit, stream) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				state->router_fused_done = 1u; done = true;
			}
		}
		else
		{
			const uint32_t gu = 2u * ffn;
			if ( (((gu + c->experts <= 1024u) && (gu & 15u) == 0u && (c->experts & 15u) == 0u) || ((gu & 31u) == 0u && (c->experts & 31u) == 0u)) &&
				GemmaDualDenseMma((const uint16_t *)layer->gate_up, layer->router_proj, state->normed, state->gate_up, state->router_logits, rows, c->hidden, gu, c->experts, stream) == LM_LAUNCH_OK )
				{ fused_rt = true; state->router_fused_done = 1u; }
		}
	}
	if ( lin_bf16 && !done && !fused_rt && !prefill && (rows <= 8u || exact != 0u) && (c->hidden & 7u) == 0u )
	{
		if ( 2u * ffn <= LM_SKINNY_SPLIT_MAX_OUTPUTS && c->hidden >= 2048u )
		{
			const bool rt = has_rt && c->experts <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
			const uint32_t idx = rows == 1u ? 0u : (rows <= 4u ? 1u : (rows <= 8u ? 2u : 3u));
			static const uint32_t kRm[4] = { 1u, 4u, 8u, 16u };
			static const uint32_t kId[4] = { GEMMA4SKL2_g4_exact_split_gu_r1, GEMMA4SKL2_g4_exact_split_gu_r4, GEMMA4SKL2_g4_exact_split_gu_r8, GEMMA4SKL2_g4_exact_split_gu_r16 };
			const uint32_t rm = kRm[idx], npg = (rm == 4u || rm == 8u) ? 2u : 1u;
			const uint32_t nt = (ffn + npg - 1u) / npg + (rt ? (c->experts + 2u * npg - 1u) / (2u * npg) : 0u);
			const SparkGpuArg a[12] = { SparkGpuArgP(layer->gate_up), SparkGpuArgP(rt ? layer->router_proj : 0), SparkGpuArgP(state->normed), SparkGpuArgP(state->intermediate),
				SparkGpuArgP(rt && c->router_float == 0u ? state->router_logits : 0), SparkGpuArgP(rt && c->router_float != 0u ? state->router_probs : 0),
				SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(ffn), SparkGpuArgU32(rt ? c->experts : 0u), SparkGpuArgU32(act_mode), SparkGpuArgF32(layer->swiglu_limit) };
			if ( Gemma4Skl2LaunchArgs(kId[idx], nt, (rows + rm - 1u) / rm, 1u, GM_THREADS, 1u, 0u, stream, a, 12u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( rt ) state->router_fused_done = 1u;
			done = true;
		}
		else if ( 2u * ffn > LM_SKINNY_SPLIT_MAX_OUTPUTS && c->hidden >= 256u && rows <= 16u )
		{
			static const uint32_t kId[4] = { GEMMA4SKL2_g4_exact_gate_up_act_r1, GEMMA4SKL2_g4_exact_gate_up_act_r4, GEMMA4SKL2_g4_exact_gate_up_act_r8, GEMMA4SKL2_g4_exact_gate_up_act_r16 };
			const SparkGpuArg a[8] = { SparkGpuArgP(layer->gate_up), SparkGpuArgP(state->normed), SparkGpuArgP(state->intermediate),
				SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(ffn), SparkGpuArgU32(act_mode), SparkGpuArgF32(layer->swiglu_limit) };
			if ( Gemma4Skl2LaunchArgs(kId[rows == 1u ? 0u : (rows <= 4u ? 1u : (rows <= 8u ? 2u : 3u))], (ffn + 3u) / 4u, 1u, 1u, 128u, 1u, 0u, stream, a, 8u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			done = true;
		}
	}
	if ( lin_bf16 && !done && !fused_rt && (prefill || (exact == 0u && rows > 8u)) && (ffn < 512u || rows > 64u) && (ffn & 15u) == 0u && (c->hidden & 63u) == 0u )
	{
		uint32_t tm = 16u, tn = 16u, th = 32u, smem = 0u, id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_16x16;
		if ( rows > 128u )
		{
			if ( ffn >= 512u && (ffn & 63u) == 0u ) { tm = 128u; tn = 64u; th = 256u; smem = 3u * 256u * 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_128x64; }
			else { tm = 64u; tn = 16u; th = 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_64x16; }
		}
		else if ( rows > 64u && ffn >= 512u && (ffn & 31u) == 0u ) { tm = 64u; tn = 32u; th = 128u; smem = 3u * 128u * 128u; id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_64x32; }
		else if ( rows > 16u ) { tm = 32u; tn = 16u; th = 64u; id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_32x16; }
		if ( GemmaLaunchGateUpActMma(tm, tn, th, smem, false, id, (const uint16_t *)layer->gate_up, 0, state->normed, state->intermediate, 0, rows, c->hidden, ffn, 0u, act_mode, layer->swiglu_limit, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		done = true;
	}
	if ( !done )
	{
		if ( !fused_rt && GemmaProject(state->linear_codec, layer->gate_up, layer->gu_s, state->normed, state->gate_up, 0, rows, c->hidden, 2u * ffn, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Gemma4Skl2_g4_gate_up_act_256(LmVecBlocksC(ffn, GM_THREADS), rows, 1u, 0u, 1u, stream, state->gate_up, state->intermediate, ffn, act_mode, act_mode == 2u ? layer->swiglu_limit : (float)INFINITY) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( GemmaProject(state->linear_codec, layer->down, layer->dn_s, state->intermediate, state->partial, 0, rows, ffn, c->hidden, step, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaRunExperts(GemmaState *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, bool sigmoid)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t rows = step->rows, routes = rows * c->top_k, exact = step->commit == 0u ? 1u : 0u;
	const bool prefill = CudaStagePrefillWave(step), gelu = !sigmoid, has_shared = sigmoid;
	const uint16_t *act_in = sigmoid ? state->normed : state->moe_normed;
	uint16_t *output = state->partial + (uint64_t)rows * c->hidden;
	const void *logits_ptr = (sigmoid && c->router_float != 0u) ? (const void *)state->router_probs : (const void *)state->router_logits;
	const bool already_proj = sigmoid && state->router_fused_done != 0u;
	if ( sigmoid ) state->router_fused_done = 0u;
	if ( !already_proj )
	{
		const int32_t st = (sigmoid && c->router_float != 0u)
			? GemmaProject(SPARK_WEIGHT_CODEC_BF16, layer->router_proj, 0, act_in, 0, state->router_probs, rows, c->hidden, c->experts, step, stream)
			: GemmaProject(SPARK_WEIGHT_CODEC_BF16, layer->router_proj, 0, sigmoid ? state->normed : state->attn_full, state->router_logits, 0, rows, c->hidden, c->experts, step, stream);
		if ( st != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const float *aux_f32 = sigmoid ? layer->expert_bias : layer->expert_scale;
	const uint32_t bf16_in = (sigmoid && c->router_float != 0u) ? 0u : 1u;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, c->top_k, c->local_experts + 1u);
	const uint32_t n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N, n_dn = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( routes <= 256u )
	{
		const SparkGpuArg a[22] = { SparkGpuArgP(logits_ptr), SparkGpuArgP(aux_f32), SparkGpuArgU32(rows), SparkGpuArgU32(c->experts), SparkGpuArgU32(c->top_k),
			SparkGpuArgU32(state->expert_first), SparkGpuArgU32(c->local_experts), SparkGpuArgF32(c->routed_scale), SparkGpuArgU32(bf16_in),
			SparkGpuArgP(step->route_fault), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight), SparkGpuArgP(state->route_global),
			SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->packed_weight),
			SparkGpuArgU32(tile_m), SparkGpuArgU32(n_up), SparkGpuArgP(state->tile_prefix_up), SparkGpuArgU32(n_dn), SparkGpuArgP(state->tile_prefix_down) };
		if ( Gemma4Skl2LaunchArgs(sigmoid ? (uint32_t)GEMMA4SKL2_g4_moe_sigmoid_route_small_256 : (uint32_t)GEMMA4SKL2_g4_moe_softmax_route_small_256, 1u, 1u, 1u, GM_THREADS, 1u, 0u, stream, a, 22u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t warps = GM_THREADS / LM_WARP_LANES;
		const SparkGpuArg a[12] = { SparkGpuArgP(logits_ptr), SparkGpuArgP(aux_f32), SparkGpuArgU32(rows), SparkGpuArgU32(c->experts), SparkGpuArgU32(c->top_k),
			SparkGpuArgU32(state->expert_first), SparkGpuArgU32(c->local_experts), SparkGpuArgF32(c->routed_scale), SparkGpuArgU32(bf16_in),
			SparkGpuArgP(step->route_fault), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->route_weight) };
		if ( Gemma4Skl2LaunchArgs(sigmoid ? (uint32_t)GEMMA4SKL2_g4_moe_sigmoid_topk_local_256 : (uint32_t)GEMMA4SKL2_g4_moe_softmax_topk_local_256, (rows + warps - 1u) / warps, 1u, 1u, GM_THREADS, 1u, 0u, stream, a, 12u) != SPARK_GPU_SUCCESS ||
			Gemma4Skl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, c->top_k, c->local_experts + 1u,
				state->group_row_offset, state->route_packed_row, state->route_source_token, state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_dn, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const bool ex_bf16 = state->expert_codec == SPARK_WEIGHT_CODEC_BF16;
	if ( ex_bf16 && !prefill && rows == 1u )
	{
		const bool hw = c->moe_inter == 128u;
		const SparkGpuArg wa[11] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert),
			SparkGpuArgP(has_shared ? state->partial : 0), SparkGpuArgP(output), SparkGpuArgU32(c->top_k), SparkGpuArgU32(c->local_experts),
			SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(has_shared ? 1u : 0u) };
		if ( Gemma4Skl2_g4_moe_b1_w1_w3_act_128((c->moe_inter + 7u) / 8u, routes, 1u, 0u, 1u, stream, layer->moe_w1, layer->moe_w3, act_in, state->packed_weight,
				state->route_global, state->group_row_offset, state->expert_act, c->local_experts, c->hidden, c->moe_inter, gelu ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS ||
			Gemma4Skl2LaunchArgs(hw ? (uint32_t)GEMMA4SKL2_g4_moe_b1_w2_fin_hw_128 : (uint32_t)GEMMA4SKL2_g4_moe_b1_w2_fin_fw_128, (c->hidden + (hw ? 31u : 7u)) / (hw ? 32u : 8u), 1u, 1u, 128u, 1u, 0u, stream, wa, 11u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const LmLocalExpertRoutes er = { state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down, rows, routes, c->top_k, c->local_experts, step->multiprocessors };
	const uint32_t mean = (routes + c->experts - 1u) / c->experts;
	const bool fast_moe = exact != 0u || (!prefill && (rows <= 8u || mean <= 3u));
	if ( ex_bf16 && !fast_moe && (prefill || rows >= 16u || routes >= 128u) && (c->hidden & 63u) == 0u && (c->moe_inter & 63u) == 0u && c->local_experts <= 256u )
	{
		if ( GemmaMoeW1W3ActMma(state, layer, act_in, rows, step->multiprocessors, gelu, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( ex_bf16 && c->hidden >= 256u && c->local_experts <= 256u )
	{
		const SparkGpuArg ea[11] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(act_in), SparkGpuArgP(state->packed_weight),
			SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->hidden),
			SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(gelu ? 1u : 0u), SparkGpuArgF32(layer->swiglu_limit) };
		if ( Gemma4Skl2LaunchArgs(mean <= 1u ? (uint32_t)GEMMA4SKL2_g4_moe_exact_w1_w3_r4 : (uint32_t)GEMMA4SKL2_g4_moe_exact_w1_w3_r8, (c->moe_inter + 7u) / 8u, c->local_experts, 1u, 128u, 1u, 0u, stream, ea, 11u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( GemmaExpertProjection(state->expert_codec, &er, layer->moe_w1, layer->w1_s, act_in, state->expert_gate, 0u, c->hidden, c->moe_inter, step, stream) != LM_LAUNCH_OK ||
		GemmaExpertProjection(state->expert_codec, &er, layer->moe_w3, layer->w3_s, act_in, state->expert_up, 0u, c->hidden, c->moe_inter, step, stream) != LM_LAUNCH_OK ||
		Gemma4Skl2_g4_moe_act_packed_256(LmVecBlocksC(c->moe_inter, GM_THREADS), routes, 1u, 0u, 1u, stream, state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, c->local_experts, state->expert_act, c->moe_inter, gelu ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( ex_bf16 && !fast_moe && (prefill || routes >= 8u) && (c->moe_inter & 63u) == 0u && (c->hidden & 63u) == 0u && c->local_experts <= 256u )
	{
		if ( GemmaMoeDownMma(state, layer, rows, step->multiprocessors, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( ex_bf16 && fast_moe && c->moe_inter == 128u && c->local_experts <= 256u )
	{
		if ( Gemma4Skl2_g4_moe_exact_w2_k128_256((c->hidden + 63u) / 64u, c->local_experts, 1u, 0u, 1u, stream, layer->moe_w2, state->expert_act, state->group_row_offset, state->expert_out, c->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( ex_bf16 && fast_moe && c->moe_inter >= 256u && c->moe_inter <= 2048u && c->local_experts <= 256u )
	{
		if ( Gemma4Skl2_g4_moe_exact_w2_gen_128((c->hidden + 7u) / 8u, c->local_experts, 1u, 8u * c->moe_inter * (uint32_t)sizeof(uint16_t), 1u, stream, layer->moe_w2, state->expert_act, state->group_row_offset, state->expert_out, c->moe_inter, c->hidden, mean <= 8u ? 1u : 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( GemmaExpertProjection(state->expert_codec, &er, layer->moe_w2, layer->w2_s, state->expert_act, state->expert_out, 1u, c->moe_inter, c->hidden, step, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( Gemma4Skl2_g4_moe_local_finalize_256(rows >= step->multiprocessors ? 1u : LmVecBlocksC(c->hidden, GM_THREADS), rows, 1u, 0u, 1u, stream,
			state->expert_out, state->route_packed_row, state->route_expert, has_shared ? state->partial : 0, output, c->top_k, c->local_experts, c->hidden,
			(has_shared ? 1u : 0u) | (c->local_experts == c->experts ? 2u : 0u)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaNorm(GemmaState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, const uint16_t *src, uint16_t *res, const float *w)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t flags = (c->norm_round_first != 0u ? 1u : 0u) | (res != 0 ? 2u : 0u);
	return Gemma4Skl2_g4_add_rms_norm_256(step->rows, 1u, 1u, 0u, 1u, stream, src, res, w, s->normed, c->hidden, c->norm_epsilon, flags) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus GemmaAllReduce(GemmaState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, GemmaBranch b, uint32_t blocks)
{
	uint16_t *rows = GemmaBranchRows(s, step, b);
	return CudaStageRound(GemmaBaseC(s), stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, blocks * step->rows, 0u, rows, rows);
}

static inline SparkStatus GemmaStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	GemmaState *state = (GemmaState *)model;
	GemmaFrame *frame = (GemmaFrame *)frame_void;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	SparkGpuStream stream = (SparkGpuStream)queue;
	SparkStatus status = CudaStageCheckTreeBeginC(step, false, 0);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( step == 0 || step->rows == 0u || step->rows > base->max_rows || step->sequences == 0u || step->sequences > base->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	frame->step = step; frame->stream = stream; state->router_fused_done = 0u;
	if ( c->embed_norm != 0u )
	{
		if ( NormSkl2_head_rmsnorm_f32_pdl_bf16(1u, step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, 0, step->hidden_bf16, step->rows, 1u, c->hidden, c->norm_epsilon, 1.0f) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( c->embed_scale != 1.0f )
	{
		const uint64_t width = (uint64_t)step->rows * c->hidden;
		if ( NormSkl2_lm_scale_elements_bf16_pdl(LmVecBlocksC(width, GM_THREADS), 1u, 1u, 0u, 1u, stream, step->hidden_bf16, width, c->embed_scale) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return GemmaNorm(state, step, stream, step->hidden_bf16, 0, state->layers[0].input_norm);
}

static inline SparkStatus GemmaStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	GemmaState *state = (GemmaState *)model;
	const GemmaFrame *frame = (const GemmaFrame *)frame_void;
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const GemmaConfig *c = GemmaCfg(state);
	const GemmaLayer *layer = &state->layers[index];
	const float *next_norm = index + 1u < c->layers ? state->layers[index + 1u].input_norm : 0;
	SparkStatus status = GemmaAttention(state, step, stream, layer, GemmaIsFull(c, index));
	(void)queue;
	if ( status == SPARK_STATUS_OK ) status = GemmaAllReduce(state, step, stream, GEMMA_ATTENTION_BRANCH, 1u);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( c->pre_norm != 0u )
	{
		const bool moe = c->moe != 0u && index >= c->first_moe_layer;
		const GemmaBranch ffn = moe ? GEMMA_EXPERT_BRANCH : GEMMA_ATTENTION_BRANCH;
		status = GemmaNorm(state, step, stream, GemmaBranchRows(state, step, GEMMA_ATTENTION_BRANCH), step->hidden_bf16, layer->pre_ff_norm);
		if ( status == SPARK_STATUS_OK ) status = GemmaMlp(state, step, stream, layer);
		if ( status == SPARK_STATUS_OK && c->moe != 0u && c->sigmoid_router != 0u && moe ) status = GemmaRunExperts(state, layer, step, stream, true);
		if ( status == SPARK_STATUS_OK ) status = GemmaAllReduce(state, step, stream, ffn, 1u);
		if ( status != SPARK_STATUS_OK ) return status;
		if ( next_norm != 0 ) status = GemmaNorm(state, step, stream, GemmaBranchRows(state, step, ffn), step->hidden_bf16, next_norm);
		else if ( NormSkl2_add_elements_pdl_exact_bf16x8(LmVecBlocksC((uint64_t)step->rows * c->hidden, GM_THREADS), 1u, 1u, 0u, 1u, stream, step->hidden_bf16, GemmaBranchRows(state, step, ffn), (uint64_t)step->rows * c->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const bool triple = c->moe != 0u && c->sigmoid_router == 0u;
		if ( Gemma4Skl2_g4_post_norm_add_next_256(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, state->partial, layer->post_attn_norm, 0, layer->pre_ff_norm, state->normed,
				triple ? layer->router_scale : 0, triple ? state->attn_full : 0, triple ? layer->pre_ff_norm_2 : 0, triple ? state->moe_normed : 0,
				c->hidden, c->post_epsilon, c->norm_epsilon, triple ? (float)(1.0 / sqrt((double)c->hidden)) : 1.0f, (c->norm_round_first ? 1u : 0u) | (triple ? 4u : 0u)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = GemmaMlp(state, step, stream, layer);
		if ( status == SPARK_STATUS_OK && c->moe != 0u ) status = GemmaRunExperts(state, layer, step, stream, false);
		if ( status == SPARK_STATUS_OK ) status = GemmaAllReduce(state, step, stream, GEMMA_ATTENTION_BRANCH, c->moe != 0u ? 2u : 1u);
		if ( status != SPARK_STATUS_OK ) return status;
		const SparkGpuError pe = c->moe != 0u
			? Gemma4Skl2_g4_moe_combine_next_256(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, state->partial, state->partial + (uint64_t)step->rows * c->hidden, layer->post_ff_norm_1, layer->post_ff_norm_2, layer->post_ff_norm, layer->layer_scalar, next_norm, next_norm != 0 ? state->normed : 0, c->hidden, c->post_epsilon, c->norm_epsilon, c->norm_round_first ? 1u : 0u)
			: Gemma4Skl2_g4_post_norm_add_next_256(step->rows, 1u, 1u, 0u, 1u, stream, step->hidden_bf16, state->partial, layer->post_ff_norm, c->layer_scalar ? layer->layer_scalar : 0, next_norm, next_norm != 0 ? state->normed : 0, 0, 0, 0, 0, c->hidden, c->post_epsilon, c->norm_epsilon, 1.0f, (c->norm_round_first ? 1u : 0u) | (c->layer_scalar ? 2u : 0u));
		if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( status == SPARK_STATUS_OK ) status = CudaStageLaunched();
	if ( status == SPARK_STATUS_OK && state->tap_slab != 0 && state->tap_output[index] >= 0 )
		status = NormSkl2_lm_copy_rows_strided_pdl_bf16x8(LmGridBlocksC(c->hidden, GM_THREADS), step->rows, 1u, 0u, 1u, stream,
			step->hidden_bf16, state->tap_slab + (uint64_t)step->dispatch_row_offset * state->tap_stride + (uint64_t)state->tap_output[index] * c->hidden, step->rows, c->hidden, state->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	if ( status == SPARK_STATUS_OK ) CudaStageLayerDone(GemmaBaseC(state), index);
	return status;
}

static inline SparkStatus GemmaStepEnd(void *m, void *f, SparkStatus st, void *q) { (void)m; (void)f; (void)q; return st; }

CUDA_STAGE_DEFINE_STEP(GemmaStep, GemmaStepBegin, GemmaStepLayer, GemmaStepEnd, GemmaFrame, GemmaCfg((const GemmaState *)model)->layers)

static inline SparkStatus GemmaKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t fl = GemmaCountFull(c), se = 2u * GemmaSlidingKv(c), fe = 2u * GemmaFullKv(c);
	return CudaStageKeepMoveTwoViewsC(c->page_slots, se * 2u, s->sliding_views, c->layers - fl, se, fe * 2u, s->full_views, fl, fe, GemmaBaseC(s), step, kept, stream_void, false);
}

static inline uint64_t GemmaPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	GemmaState *s = (GemmaState *)model;
	const CudaStageState *base = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	const uint64_t rows = base->max_rows, width = rows * c->hidden * 2u, routes = rows * c->top_k, groups = c->moe ? c->local_experts + 2u : 0u;
	const uint32_t mf = GemmaMaxU32(GemmaSlidingFused(c), GemmaFullFused(c)), mq = GemmaMaxU32(GemmaSlidingQ(c), GemmaFullQ(c)), mkv = GemmaMaxU32(GemmaSlidingKv(c), GemmaFullKv(c));
	const uint32_t mg = GemmaMaxU32(GemmaGateRows(c, false), GemmaGateRows(c, true));
	const CudaStageSlice plan[] = {
		{ (void **)&s->normed, width }, { (void **)&s->partial, c->moe ? 2u * width : width },
		{ (void **)&s->attn_local, rows * (mf / base->tp_degree) * 2u }, { (void **)&s->attn_gathered, rows * mf * 2u }, { (void **)&s->attn_full, rows * mf * 2u },
		{ (void **)&s->query, rows * mq * 2u }, { (void **)&s->key, rows * mkv * 2u }, { (void **)&s->value, rows * mkv * 2u }, { (void **)&s->slot, rows * 2u * mkv * 2u },
		{ (void **)&s->send, (uint64_t)base->tp_degree * s->record_stride * 4u }, { (void **)&s->received, (uint64_t)base->tp_degree * s->record_stride * 4u },
		{ (void **)&s->merged, rows * (mq / base->tp_degree) * 2u },
		{ (void **)&s->gate_logits, c->output_gate ? rows * (mq / base->tp_degree) * 2u : c->head_gate ? rows * mg * 2u : 0u },
		{ (void **)&s->gate_up, rows * 2u * s->ffn_rows * 2u }, { (void **)&s->intermediate, rows * s->ffn_rows * 2u },
		{ (void **)&s->full_inv_freq, lane == 0u ? (c->full_dim / 2u + c->sliding_dim / 2u) * 4u : 0u },
		{ (void **)&s->moe_normed, c->moe ? width : 0u }, { (void **)&s->router_logits, rows * c->experts * 2u },
		{ (void **)&s->router_probs, rows * c->experts * 4u }, { (void **)&s->route_expert, routes * 4u },
		{ (void **)&s->route_global, routes * 4u }, { (void **)&s->route_weight, routes * 4u },
		{ (void **)&s->group_row_offset, groups * 4u }, { (void **)&s->route_packed_row, routes * 4u },
		{ (void **)&s->route_source_token, routes * 4u }, { (void **)&s->tile_prefix_up, groups * 4u },
		{ (void **)&s->tile_prefix_down, groups * 4u }, { (void **)&s->packed_weight, routes * 4u },
		{ (void **)&s->expert_gate, routes * c->moe_inter * 2u }, { (void **)&s->expert_up, routes * c->moe_inter * 2u },
		{ (void **)&s->expert_act, routes * c->moe_inter * 2u }, { (void **)&s->expert_out, routes * c->hidden * 2u },
	};
	return CUDA_STAGE_PLACE(plan, base_ptr);
}

static inline SparkStatus GemmaPrepare(void *m, const SparkStageRunnerConfiguration *cf)
{
	GemmaState *s = (GemmaState *)m;
	s->linear_codec = cf->linear_weight_codec;
	s->expert_codec = cf->expert_weight_codec != 0u ? cf->expert_weight_codec : cf->linear_weight_codec;
	for ( uint32_t i = 0u; i < GemmaCfg(s)->layers; ++i ) s->tap_output[i] = -1;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaShapeFn(void *m)
{
	GemmaState *s = (GemmaState *)m;
	const CudaStageState *b = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	const uint64_t f = LmGqaShardRecordFloats(c->full_heads, c->full_dim, b->tp_degree), sl = LmGqaShardRecordFloats(c->sliding_heads, c->sliding_dim, b->tp_degree);
	s->record_stride = CudaStageRecordStride(b->max_rows, f > sl ? f : sl, c->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t GemmaAccepts(const SparkStageRunnerConfiguration *cf)
{ return (GemmaCodecOk(cf->linear_weight_codec) && (cf->expert_weight_codec == 0u || GemmaCodecOk(cf->expert_weight_codec))) ? 1u : 0u; }

static inline SparkStatus GemmaConfigFn(void *model, const SparkStageRunnerConfiguration *cf)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	if ( !s || !cf || cf->tp_degree == 0u || cf->tp_rank >= cf->tp_degree || (c->vocab % cf->tp_degree) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cf->tp_degree }, { "tp_rank", cf->tp_rank }, { "hidden", c->hidden }, { "layers", c->layers },
		{ "vocab_rows", c->vocab / cf->tp_degree }, { "sliding_window", c->window }
	};
	SparkStatus st = CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, checks);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( SparkNamedPackConfigU32(&s->pack.pack, "ffn_rows", &s->ffn_rows) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( s->ffn_rows == 0u || s->ffn_rows % 64u != 0u ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if ( c->moe != 0u )
	{
		const uint32_t ef = c->local_experts == c->experts ? 0u : cf->tp_rank * c->local_experts;
		const CudaStagePackCheck moe[] = { { "experts", c->experts }, { "local_experts", c->local_experts }, { "expert_first", ef }, { "top_k", c->top_k } };
		st = CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, moe);
		if ( st != SPARK_STATUS_OK ) return st;
		s->expert_first = ef;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaHeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	g->tree_verify = 1u; g->head_norm_round_first = c->norm_round_first ? 1u : 0u; g->logit_softcap = c->logit_softcap; g->logit_scale = c->logit_scale;
	if ( c->embed_alias_count != 0u ) { g->embed_alias_first = c->embed_alias_first; g->embed_alias_count = c->embed_alias_count; g->embed_alias_row = c->embed_alias_row; }
	return CudaStageHeadCheckC(c->tag, &s->pack.pack, GemmaBaseC(s)->tp_degree, c->vocab, c->hidden, g, c->untied_head == 0u, false, false);
}

static inline void GemmaAddW(CudaStageTensors *t, uint32_t codec, const char *nm, uint64_t g, uint64_t r, uint64_t col, const void **w, const void **ws)
{
	const char *sk = GemmaCodecScaleKind(codec);
	CudaStageTensorsAdd(t, nm, GemmaCodecKind(codec), SparkWeightCodecPayloadBytes(codec, g * r, col), w, 0u);
	*ws = 0;
	if ( sk != 0 ) CudaStageTensorsAddScaled(t, nm, ".scale", sk, SparkWeightCodecScaleBytes(codec, g, r, col), ws, 0u);
}

static inline SparkStatus GemmaLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	GemmaState *s = (GemmaState *)model;
	const CudaStageState *b = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	GemmaLayer *l = &s->layers[index];
	const bool full = GemmaIsFull(c, index);
	const uint64_t h = c->hidden, norm = h * sizeof(float);
	const uint32_t lc = s->linear_codec, ec = s->expert_codec;
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint64_t off, bytes;
	uint32_t gate_rows = 0u;
	snprintf(key, sizeof(key), "layers.%u.ffn_gate_up", index);
	l->gate_up_rows = 0u;
	if ( SparkNamedPackTensorRange(&s->pack.pack, c->tag, key, GemmaCodecKind(lc), &off, &bytes, &l->gate_up_rows) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	GemmaAddW(t, lc, "attn_qkv", 1u, (full ? GemmaFullFused(c) : GemmaSlidingFused(c)) / b->tp_degree, h, &l->qkv, &l->qkv_s);
	GemmaAddW(t, lc, "attn_out", 1u, h, (full ? GemmaFullQ(c) : GemmaSlidingQ(c)) / b->tp_degree, &l->out, &l->out_s);
	GemmaAddW(t, lc, "ffn_gate_up", 1u, l->gate_up_rows, h, &l->gate_up, &l->gu_s);
	GemmaAddW(t, lc, "ffn_down", 1u, h, l->gate_up_rows / 2u, &l->down, &l->dn_s);
	CudaStageTensorsAdd(t, "input_norm", "f32", norm, (const void **)&l->input_norm, 0u);
	if ( c->pre_norm == 0u ) CudaStageTensorsAdd(t, "post_attn_norm", "f32", norm, (const void **)&l->post_attn_norm, 0u);
	CudaStageTensorsAdd(t, "pre_ff_norm", "f32", norm, (const void **)&l->pre_ff_norm, 0u);
	if ( c->pre_norm == 0u ) CudaStageTensorsAdd(t, "post_ff_norm", "f32", norm, (const void **)&l->post_ff_norm, 0u);
	if ( c->layer_scalar != 0u ) CudaStageTensorsAdd(t, "layer_scalar", "f32", 4u, (const void **)&l->layer_scalar, 0u);
	if ( c->qk_norm_weighted != 0u )
	{
		const uint64_t qk = (uint64_t)(full ? c->full_dim : c->sliding_dim) * 4u;
		CudaStageTensorsAdd(t, "attn_q_norm", "f32", qk, (const void **)&l->q_norm, 0u);
		CudaStageTensorsAdd(t, "attn_k_norm", "f32", qk, (const void **)&l->k_norm, 0u);
	}
	if ( c->output_gate != 0u ) GemmaAddW(t, lc, "attn_gate", 1u, (full ? GemmaFullQ(c) : GemmaSlidingQ(c)) / b->tp_degree, h, &l->gate, &l->gate_s);
	if ( c->head_gate != 0u )
	{
		snprintf(key, sizeof(key), "layers.%u.attn_gate", index);
		if ( SparkNamedPackTensorRange(&s->pack.pack, c->tag, key, "bf16", &off, &bytes, &gate_rows) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( gate_rows != GemmaGateRows(c, full) ) { fprintf(stderr, "%s: layer %u attn_gate has %u rows, expected %u\n", c->tag, index, gate_rows, GemmaGateRows(c, full)); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
		l->gate_s = 0; CudaStageTensorsAdd(t, "attn_gate", "bf16", (uint64_t)gate_rows * h * 2u, &l->gate, 0u);
	}
	if ( (c->sigmoid_router != 0u && index >= c->first_moe_layer) || (c->moe != 0u && c->sigmoid_router == 0u) )
	{
		CudaStageTensorsAdd(t, "router_proj", "bf16", (uint64_t)c->experts * h * 2u, (const void **)&l->router_proj, 0u);
		if ( c->sigmoid_router != 0u ) CudaStageTensorsAdd(t, "expert_bias", "f32", (uint64_t)c->experts * 4u, (const void **)&l->expert_bias, 0u);
		else
		{
			CudaStageTensorsAdd(t, "router_scale", "f32", norm, (const void **)&l->router_scale, 0u);
			CudaStageTensorsAdd(t, "expert_scale", "f32", (uint64_t)c->experts * 4u, (const void **)&l->expert_scale, 0u);
			CudaStageTensorsAdd(t, "post_ff_norm_1", "f32", norm, (const void **)&l->post_ff_norm_1, 0u);
			CudaStageTensorsAdd(t, "pre_ff_norm_2", "f32", norm, (const void **)&l->pre_ff_norm_2, 0u);
			CudaStageTensorsAdd(t, "post_ff_norm_2", "f32", norm, (const void **)&l->post_ff_norm_2, 0u);
		}
		GemmaAddW(t, ec, "moe_w1", c->local_experts, c->moe_inter, h, &l->moe_w1, &l->w1_s);
		GemmaAddW(t, ec, "moe_w3", c->local_experts, c->moe_inter, h, &l->moe_w3, &l->w3_s);
		GemmaAddW(t, ec, "moe_w2", c->local_experts, h, c->moe_inter, &l->moe_w2, &l->w2_s);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLayerBoundFn(void *model, uint32_t index)
{
	GemmaState *s = (GemmaState *)model;
	GemmaLayer *l = &s->layers[index];
	l->ffn_rows = l->gate_up_rows / 2u;
	if ( l->gate_up_rows % 128u != 0u || l->ffn_rows == 0u || l->ffn_rows > s->ffn_rows )
	{
		fprintf(stderr, "%s: layer %u ffn_gate_up has %u rows; a rank holds gate|up in 64-row blocks of at most %u rows each\n", GemmaCfg(s)->tag, index, l->gate_up_rows, s->ffn_rows);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaArrangeFn(void *model)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t i = 0u; i < c->layers; ++i )
	{
		s->layers[i].kv_index = GemmaIsFull(c, i) ? full++ : sliding++;
		s->layers[i].window = GemmaLayerWindow(c, i);
		s->layers[i].swiglu_limit = GemmaLayerSwigluLimit(c, i);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaUploadFn(void *model)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	float inv_freq[512u];
	const uint32_t pairs = c->full_dim / 2u;
	if ( pairs > 512u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < pairs; ++p )
		inv_freq[p] = (c->full_rope_pairs != 0u && p < c->full_rope_pairs) ? (float)(1.0 / pow((double)c->full_theta, 2.0 * p / (double)c->full_dim)) : 0.0f;
	if ( c->yarn_factor > 1.0f )
	{
		const SparkRopePlanDomain yarn = { c->full_theta, c->yarn_factor, c->yarn_original, c->yarn_beta_fast, c->yarn_beta_slow, c->full_rope_scale, GemmaFullRopeWidth(c) };
		memset(inv_freq, 0, pairs * sizeof(float));
		SparkRopePlanBuildYarnInvFrequency(&yarn, inv_freq);
		if ( SparkRopePlanYarnTableIsValid(&yarn, inv_freq) == 0u ) { fprintf(stderr, "%s: the YaRN inverse-frequency table is invalid\n", c->tag); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	}
	if ( Gemma4Skl2_g4_init_sliding_inv_freq_256(1u, 1u, 1u, 0u, 1u, (SparkGpuStream)0, s->full_inv_freq + pairs, c->sliding_dim / 2u, c->sliding_dim, log2f(c->sliding_theta)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpy(s->full_inv_freq, inv_freq, (uint64_t)pairs * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaTapPlan(void *m, const SparkStageRunnerTapPlan *p)
{
	GemmaState *s = (GemmaState *)m;
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(GemmaCfg(s)->tag, "a layer output is its residual after the feed-forward add", p, s->tap_output, GemmaCfg(s)->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t GemmaReportFieldsFn(const void *m, CudaStageReportField *f)
{ const GemmaState *s = (const GemmaState *)m; return CudaStageStandardReport(GemmaBaseC(s), f, s->ffn_rows, s->expert_first); }

static inline void GemmaLaneSharedCopy(void *to, const void *from)
{
	((GemmaState *)to)->full_inv_freq = ((const GemmaState *)from)->full_inv_freq;
	((GemmaState *)to)->pack.base.kv_error = ((const GemmaState *)from)->pack.base.kv_error;
}

static inline void GemmaInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const GemmaConfig *c)
{
	const uint32_t fl = GemmaCountFull(c), sl = c->layers - fl, sb = 2u * GemmaSlidingKv(c) * 2u, fb = 2u * GemmaFullKv(c) * 2u;
	memset(kv, 0, 2u * sizeof(kv[0]));
	if ( sl != 0u ) {
		kv[0].pool = 0u; kv[0].layers = sl; kv[0].page_slots = c->page_slots; kv[0].page_bytes = c->page_slots * sb; kv[0].slot_bytes = sb; kv[0].views_offset = offsetof(GemmaState, sliding_views);
		kv[1].pool = 1u; kv[1].layers = fl; kv[1].page_slots = c->page_slots; kv[1].page_bytes = c->page_slots * fb; kv[1].slot_bytes = fb; kv[1].views_offset = offsetof(GemmaState, full_views);
	} else {
		kv[0].pool = 0u; kv[0].layers = fl; kv[0].page_slots = c->page_slots; kv[0].page_bytes = c->page_slots * fb; kv[0].slot_bytes = fb; kv[0].views_offset = offsetof(GemmaState, full_views);
	}
	memset(spec, 0, sizeof(*spec));
	spec->tag = c->tag; spec->report_tag = c->report_tag; spec->cfg = c; spec->tp_degree = c->tp_degree; spec->hidden = c->hidden; spec->vocab = c->vocab;
	spec->layers = c->layers; spec->epsilon = c->norm_epsilon; spec->pack_alignment = GEMMA_PACK_ALIGNMENT; spec->has_lanes = 1u; spec->has_pack = 1u;
	spec->state_bytes = (uint32_t)sizeof(GemmaState); spec->kv = kv; spec->kv_count = sl != 0u ? 2u : 1u; spec->accepts = GemmaAccepts; spec->prepare = GemmaPrepare;
	spec->config = GemmaConfigFn; spec->shape = GemmaShapeFn; spec->plan = GemmaPlan; spec->head = GemmaHeadFn; spec->layer_tensors = GemmaLayerTensorsFn;
	spec->layer_bound = GemmaLayerBoundFn; spec->arrange = GemmaArrangeFn; spec->upload = GemmaUploadFn; spec->report_fields = GemmaReportFieldsFn;
	spec->lane_shared_copy = GemmaLaneSharedCopy;
}

#define GEMMA_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, PREFIX##Open, 2u, GemmaInitSpec, CFG) \
	SPARK_GPU_STAGE_DEFINE_INTERFACE(INTERFACE_FN, TAG_STR, NAME_STR, "official", PREFIX##Open, GemmaStep, GemmaStepBegin, \
		GemmaStepLayer, GemmaStepEnd, GemmaFrame, .lane = SparkGpuStageLane, .keep_rows = GemmaKeepRows, .tap_plan = GemmaTapPlan)
