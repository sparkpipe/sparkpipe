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
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_qwen38_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_qwen38_embedded.h"

#define QH_THREADS 256u
#define QH_SCALE_K 128u
#define QH_PREFILL_MAX_SEQS 64u
#define QH_GQA_MAX_SPLITS 12u
#define QH_VERIFY_INVARIANT_SEQS 8u
#define QH_MOE_LANE_ROWS 1024u
#define QH_MAX_LAYERS 128u
#define QH_MAX_ATTN_LAYERS 32u
#define QH_PLE_HISTORY 4u

typedef struct QwenHybridConfig
{
	uint32_t tp_degree, hidden, layers, vocab, period, phase;
	uint32_t gdn_key_heads, gdn_value_heads, heads, kv_heads, head_dim, rope_dim;
	uint32_t page_slots, verify_rows, experts, local_experts, top_k, moe_inter, shared_rows;
	uint32_t streams, hc_low_rank, ple_layer, ple_orders, ple_heads_per_order, ple_head_dim, ple_conv, ple_dilation, ple_eos;
	uint32_t index_heads, index_dim, index_budget, index_ratio, expert_codec, ple_table_codec;
	uint32_t rank_heads, moe, gdn_sigmoid_gate, rope_rounded_terms, tied_head;
	float rope_theta;
	const char *tag, *name, *dump_env, *report_tag;
} QwenHybridConfig;

static inline bool QwenIsAttn(const QwenHybridConfig *c, uint32_t i) { return (i % c->period) == c->phase; }
static inline uint32_t QwenAttnLayers(const QwenHybridConfig *c) { return c->layers / c->period; }
static inline uint32_t QwenGdnLayers(const QwenHybridConfig *c) { return c->layers - QwenAttnLayers(c); }
static inline uint32_t QwenQWidth(const QwenHybridConfig *c) { return c->heads * c->head_dim; }
static inline uint32_t QwenKvWidth(const QwenHybridConfig *c) { return c->kv_heads * c->head_dim; }
static inline uint32_t QwenQkvWidth(const QwenHybridConfig *c) { return 2u * QwenQWidth(c) + 2u * QwenKvWidth(c); }
static inline bool QwenIsHyper(const QwenHybridConfig *c) { return c->streams > 1u; }
static inline uint32_t QwenResidual(const QwenHybridConfig *c) { return c->streams * c->hidden; }
static inline bool QwenIsPle(const QwenHybridConfig *c) { return c->ple_layer < c->layers; }
static inline uint32_t QwenPleColumns(const QwenHybridConfig *c) { return c->ple_orders * c->ple_heads_per_order; }
static inline uint32_t QwenPleSpan(const QwenHybridConfig *c) { return (c->ple_conv - 1u) * c->ple_dilation + 1u; }
static inline bool QwenIsIndexer(const QwenHybridConfig *c) { return c->index_heads > 0u; }
static inline uint32_t QwenIndexWidth(const QwenHybridConfig *c) { return (c->index_heads + 1u) * c->index_dim; }
static inline uint32_t QwenIndexBlocks(const QwenHybridConfig *c) { return c->index_budget / c->index_ratio; }
static inline uint32_t QwenIndexTail(const QwenHybridConfig *c) { return c->index_ratio - 1u; }
static inline bool QwenTreeVerify(const QwenHybridConfig *c) { return !QwenIsPle(c) && !QwenIsIndexer(c) && c->verify_rows != 0u; }
static inline uint32_t QwenKvSlotBytes(const QwenHybridConfig *c) { return 2u * QwenKvWidth(c) * 2u; }
static inline uint32_t QwenIndexPageSlots(const QwenHybridConfig *c) { return c->index_ratio ? c->page_slots / c->index_ratio : 0u; }
static inline uint32_t QwenIndexSlotBytes(const QwenHybridConfig *c) { return QwenIsIndexer(c) ? c->index_dim * 2u : 16u; }
static inline uint32_t QwenLaneBucket(uint32_t x) { return x >= 32u ? 2u : (x >= 16u ? 1u : 0u); }
static inline uint32_t QwenHiddenBucket(uint32_t h) { return h <= 2048u ? 0u : (h <= 4096u ? 1u : 2u); }
static inline uint32_t QwenExact(const SparkStageRunnerStep *step) { return step->commit == 0u && step->sequences < QH_VERIFY_INVARIANT_SEQS ? 1u : 0u; }

typedef struct QwenHybridLayer
{
	const uint8_t *mix_weight, *out_weight, *ffn_gate_up, *ffn_down;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	const void *mix_scale, *out_scale, *ffn_gate_up_scale, *ffn_down_scale;
	const float *gdn_a_log, *gdn_dt_bias, *q_norm, *k_norm, *input_norm, *post_norm, *hc_norm[2], *index_q_norm, *index_k_norm;
	const uint16_t *gdn_ba, *gdn_conv, *gdn_norm, *moe_router, *moe_shared_gate_up, *moe_shared_down, *moe_shared_gate, *hc_down[2], *hc_up[2], *hc_inject[2], *index_qk;
	uint32_t recurrent_index, kv_index;
} QwenHybridLayer;

typedef struct QwenHybridState
{
	CudaStagePackStateC pack;
	const char *linear_kind;
	uint32_t linear_codec, linear_bytes, ffn_rows, expert_first, gdn_heads, gdn_qk, gdn_v, gdn_channels, attn_rows, attn_width;
	uint64_t gdn_state_bytes, gdn_window_bytes, record_stride, tap_stride, ple_window_bytes;
	QwenHybridLayer layers[QH_MAX_LAYERS];
	FILE *dump;
	int16_t tap_output[QH_MAX_LAYERS];
	uint16_t *dump_rows, *tap_slab, *normed, *partial, *gate_up, *intermediate;
	uint16_t *qkv, *z, *ba, *gdn_qkvz, *value, *query_heads, *key_heads, *mixed;
	uint16_t *attn_local, *attn_gathered, *attn_query, *merged, *merged_gate;
	uint16_t *router_logits, *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gate_up, *shared_act, *shared_out, *shared_logit;
	uint16_t *gdn_window, *replay_qkv, *replay_ba, *replay_ple, *replay_index, *residual, *hc_normed, *hc_low, *hc_up;
	uint16_t *ple_embed, *ple_key, *ple_query, *ple_value, *ple_gated, *ple_conv_in, *ple_conv_out, *ple_window, *index_qk, *index_query, *index_key, *index_tail;
	float *retention, *write_gate, *send, *received, *router_probs, *route_weight, *packed_weight, *gdn_snapshots, *hc_inject, *index_scores;
	uint32_t *dump_positions, *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *packed_expert, *tile_prefix_up, *tile_prefix_down;
	uint32_t *row_lane, *row_ordinal, *index_local_selected, *index_mask;
	uint8_t *gdn_state;
	const float *final_hc_norm, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_table_scale;
	const uint16_t *final_hc_down, *final_hc_up, *ple_key_weight, *ple_value_weight, *ple_conv_weight;
	const uint8_t *ple_table;
	const int64_t *ple_multipliers, *ple_vocab_sizes, *ple_offsets;
	int64_t *ple_ids;
	int32_t *ple_history;
	uint32_t ple_table_first, ple_table_rows, max_positions, index_local_stride, index_global_stride, index_mask_words, hc_pending_inject;
	uint64_t split_gqa_floats, *index_candidates, *index_gathered;
	LmKvShardView index_views[QH_MAX_ATTN_LAYERS], kv_views[QH_MAX_ATTN_LAYERS];
} QwenHybridState;

typedef struct QwenPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[QH_PREFILL_MAX_SEQS], row_begin[QH_PREFILL_MAX_SEQS], row_len[QH_PREFILL_MAX_SEQS], old_ctx[QH_PREFILL_MAX_SEQS];
	uint32_t prior_off[QH_PREFILL_MAX_SEQS], peer_off[QH_PREFILL_MAX_SEQS], peer_keys[QH_PREFILL_MAX_SEQS];
} QwenPrefillSeqPlan;

typedef struct QwenBf16Part { const uint16_t *weight; uint16_t *output; uint32_t out_dim, first_block; } QwenBf16Part;
typedef struct QwenBf16MultiArgs { QwenBf16Part part[3]; uint32_t count, total_blocks; const uint16_t *activation; uint32_t rows, input_dim; } QwenBf16MultiArgs;

static_assert(sizeof(QwenPrefillSeqPlan) == 1804u, "QwenPrefillSeqPlan matches skl2 blob[1804, 4]");
static_assert(sizeof(QwenBf16MultiArgs) == 96u, "QwenBf16MultiArgs matches skl2 blob[96, 8]");
static_assert(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");

typedef struct QwenHybridFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } QwenHybridFrame;

static inline CudaStageState *QwenBase(QwenHybridState *s) { return &s->pack.base; }
static inline const CudaStageState *QwenBaseC(const QwenHybridState *s) { return &s->pack.base; }
static inline const QwenHybridConfig *QwenCfg(const QwenHybridState *s) { return (const QwenHybridConfig *)s->pack.base.spec->cfg; }

static inline int32_t QwenLaunchExactBf16Multi(QwenBf16MultiArgs args, SparkGpuStream stream)
{
	const uint32_t rows = args.rows, tn = rows <= 8u ? 16u : (rows <= 16u ? 8u : 4u);
	uint32_t blk = 0u;
	for ( uint32_t i = 0u; i < args.count; ++i )
	{
		LmWeightPrefetchNote(stream, args.part[i].weight, (uint64_t)args.part[i].out_dim * args.input_dim * sizeof(uint16_t));
		args.part[i].first_block = blk; blk += (args.part[i].out_dim + tn - 1u) / tn;
	}
	args.total_blocks = blk;
	static const uint32_t kIds[4] = { QWENSKL2_qwen_exact_bf16_multi_w1x4_r4_n4, QWENSKL2_qwen_exact_bf16_multi_w2x4_r4_n4,
		QWENSKL2_qwen_exact_bf16_multi_w4x2_r4_n4, QWENSKL2_qwen_exact_bf16_multi_w4x2_r8_n2 };
	const SparkGpuArg a[1] = { SparkGpuArgBuf(&args, 96u, 8u) };
	return QwenSkl2LaunchArgs(kIds[rows <= 4u ? 0u : (rows <= 8u ? 1u : (rows <= 16u ? 2u : 3u))], blk, rows <= 16u ? 1u : (rows + 31u) / 32u, 1u, rows <= 4u ? 128u : 256u, 1u, 0u, stream, a, 1u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenLaunchBf16MultiOrSkinny(const QwenBf16Part *parts, uint32_t count, const uint16_t *act, uint32_t rows, uint32_t K, uint32_t exact, SparkGpuStream s)
{
	if ( rows >= 2u && rows <= 32u && K >= 256u && (K & 7u) == 0u )
	{
		QwenBf16MultiArgs args;
		memset(&args, 0, sizeof(args));
		for ( uint32_t i = 0u; i < count; ++i ) args.part[i] = parts[i];
		args.count = count; args.activation = act; args.rows = rows; args.input_dim = K;
		return QwenLaunchExactBf16Multi(args, s);
	}
	LmSkinnyDenseTarget t[4];
	for ( uint32_t i = 0u; i < count; ++i ) t[i] = (LmSkinnyDenseTarget){ parts[i].weight, parts[i].output, 0, parts[i].out_dim, parts[i].out_dim, 0u, LmScaleTensorNone() };
	return LmSkinnyDenseMultiC(LM_FMT_BF16, t, count, act, rows, K, s, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

static inline int32_t QwenLaunchBf16Mma(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N, SparkGpuStream s)
{
	const SparkGpuArg a[6] = { SparkGpuArgP(w), SparkGpuArgP(src), SparkGpuArgP(dst), SparkGpuArgU32(rows), SparkGpuArgU32(K), SparkGpuArgU32(N) };
	LmWeightPrefetchNote(s, w, (uint64_t)N * K * sizeof(uint16_t));
	if ( (N < 512u || (rows <= 32u && N < 1280u)) && (K % 256u) == 0u )
	{
		const bool wide = rows > 16u && (N >= 16u || rows >= 1024u);
		const uint32_t tm = wide ? 32u : 16u;
		return QwenSkl2LaunchArgs(wide ? (uint32_t)QWENSKL2_qwen_bf16_smalln_mma_wide_32 : (uint32_t)QWENSKL2_qwen_bf16_smalln_mma_16,
			((rows + tm - 1u) / tm) * ((N + 15u) / 16u), 1u, 1u, 128u, 1u, wide ? 49152u : 0u, s, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( N < 512u ) return LM_LAUNCH_ERR_SHAPE;
	if ( rows > 96u && ((rows + 127u) / 128u) * ((N + 127u) / 128u) >= 24u )
		return LinearSkl2LaunchArgs(LINEARSKL2_std_gemm_bf16_128x128, ((rows + 127u) / 128u) * ((N + 127u) / 128u), 1u, 1u, 256u, 1u, 98304u, s, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	static const uint32_t kIds[4] = { QWENSKL2_qwen_bf16_dense_mma_16x64, QWENSKL2_qwen_bf16_dense_mma_32x64, QWENSKL2_qwen_bf16_dense_mma_64x64, QWENSKL2_qwen_bf16_dense_mma_128x64 };
	const uint32_t idx = rows <= 16u ? 0u : (rows <= 32u ? 1u : (rows <= 64u ? 2u : 3u)), tm = 16u << idx;
	return QwenSkl2LaunchArgs(kIds[idx], ((rows + tm - 1u) / tm) * ((N + 63u) / 64u), 1u, 1u, rows <= 16u ? 128u : 256u, 1u, 0u, s, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenProject(LmWeightFormat fmt, const void *w, const float *sc_rows, const uint16_t *src, uint16_t *dst,
	uint32_t rows, uint32_t K, uint32_t N, uint32_t exact, uint32_t sms, SparkGpuStream s, bool force_stream)
{
	if ( fmt == LM_FMT_BF16 )
	{
		const bool use_mma = force_stream || (exact == 0u && rows >= LM_SKINNY_ROWS_WIDE);
		if ( use_mma && (K % 64u) == 0u && (N & 1u) == 0u )
		{
			const int32_t st = QwenLaunchBf16Mma((const uint16_t *)w, src, dst, rows, K, N, s);
			if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		}
		else if ( !use_mma && rows >= 2u && rows <= 32u && K >= 256u && (K & 7u) == 0u && N > 384u )
		{
			QwenBf16MultiArgs args;
			memset(&args, 0, sizeof(args));
			args.part[0] = (QwenBf16Part){ (const uint16_t *)w, dst, N, 0u };
			args.count = 1u; args.activation = src; args.rows = rows; args.input_dim = K;
			return QwenLaunchExactBf16Multi(args, s);
		}
	}
	const LmScaleTensor sc = sc_rows ? LmScaleTensorBuild(sc_rows, LM_SCALE_ENCODING_F32, 1u, N, K, 1u, QH_SCALE_K) : LmScaleTensorNone();
	return LmLinearDispatchC(fmt, w, sc, src, dst, 0, rows, K, N, force_stream, exact, sms, s);
}

static inline int32_t QwenLinear(const QwenHybridState *s, const uint8_t *w, const void *sc, const uint16_t *src, uint16_t *dst,
	uint32_t rows, uint32_t K, uint32_t N, uint32_t exact, uint32_t sms, SparkGpuStream st, bool force_stream)
{
	if ( s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 )
		return LmLinearDispatchC(LM_FMT_NVFP4, w, LmWeightCodecScaleTensorC(s->linear_codec, sc, 1u, N, K), src, dst, 0, rows, K, N, force_stream, exact, sms, st);
	return QwenProject(s->linear_bytes == 1u ? LM_FMT_FP8 : LM_FMT_BF16, w, s->linear_bytes == 1u ? (const float *)sc : 0, src, dst, rows, K, N, exact, sms, st, force_stream);
}

static inline SparkStatus QwenGdnRecur(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, const uint16_t *qkv,
	const uint16_t *ba, const uint32_t *kept, uint32_t commit, SparkGpuStream stream, uint32_t qkv_stride, uint16_t *replay_qkv_out)
{
	const CudaStageState *base = QwenBaseC(state);
	const uint32_t rows = step->rows, seqs = step->sequences, heads = state->gdn_heads, tree = step->tree != 0u && commit == 0u ? 1u : 0u;
	uint8_t *pool = state->gdn_state + (uint64_t)layer->recurrent_index * base->slots * state->gdn_state_bytes;
	uint16_t *win = state->gdn_window + (uint64_t)layer->recurrent_index * base->slots * (state->gdn_window_bytes / 2u);
	const uint32_t istride = qkv_stride != 0u ? qkv_stride : state->gdn_channels;
	if ( tree == 0u && commit != 0u && kept == 0 && CudaStagePrefillWave(step) )
	{
		const uint32_t rt = (rows + LM_CAUSAL_CONV_TILE_ROWS - 1u) / LM_CAUSAL_CONV_TILE_ROWS;
		const uint32_t ct = (state->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
		if ( QwenSkl2_qwen_gdn_conv_prefill_2d_4_128_pdl(seqs, ct, rt, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, state->query_heads, state->key_heads, state->value, state->gdn_qk, state->gdn_v, istride, seqs, rt == 1u ? 1u : 0u, step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			(rt > 1u && QwenSkl2_qwen_gdn_conv_window_commit_4_pdl(seqs, (state->gdn_channels + QH_THREADS - 1u) / QH_THREADS, 1u, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, state->gdn_channels, istride, seqs, step->sequence_row_indices) != SPARK_GPU_SUCCESS) ||
			SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS || seqs == 0u || heads == 0u ||
			(step->positions != 0 && QwenSkl2_qwen_gdn_exact_edge_pre_128_128_pdl(seqs, heads, QH_VALUE_DIM / LM_WARP_LANES, 0u, 1u, stream, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed, state->gdn_qk / QH_KEY_DIM, heads, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS) ||
			(heads <= 8u
				? QwenSkl2_qwen_gdn_scalar_chunk_128_128_16_pdl(seqs, heads, 8u, 76800u, 1u, stream, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed, state->gdn_qk / QH_KEY_DIM, heads, seqs, commit, step->sequence_row_indices)
				: heads <= 12u ? QwenSkl2_qwen_gdn_scalar_chunk_128_128_32_pdl(seqs, heads, 4u, 74752u, 1u, stream, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed, state->gdn_qk / QH_KEY_DIM, heads, seqs, commit, step->sequence_row_indices)
				: heads <= 24u ? QwenSkl2_qwen_gdn_scalar_chunk_128_128_64_pdl(seqs, heads, 2u, 70656u, 1u, stream, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed, state->gdn_qk / QH_KEY_DIM, heads, seqs, commit, step->sequence_row_indices)
				: QwenSkl2_qwen_gdn_scalar_chunk_128_128_128_pdl(seqs, heads, 1u, 62464u, 1u, stream, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed, state->gdn_qk / QH_KEY_DIM, heads, seqs, commit, step->sequence_row_indices)) != SPARK_GPU_SUCCESS ||
			(step->positions != 0 && QwenSkl2_qwen_gdn_exact_edge_post_128_128_pdl(seqs, heads, QH_VALUE_DIM / LM_WARP_LANES, 0u, 1u, stream, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed, state->gdn_qk / QH_KEY_DIM, heads, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	if ( tree == 0u )
	{
		const uint32_t gb = (heads + (QH_THREADS / LM_WARP_LANES) - 1u) / (QH_THREADS / LM_WARP_LANES);
		if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seqs )
		{
			const uint32_t cb = (state->gdn_channels + QH_THREADS - 1u) / QH_THREADS;
			if ( QwenSkl2_qwen_gdn_conv_split_serial_4_128_pdl(seqs, cb + gb, 1u, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, replay_qkv_out, state->gdn_qk, state->gdn_v, heads, istride, cb, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( QwenSkl2_gdn_conv_split_tiled_4_128_pdl(seqs, (state->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, state->query_heads, state->key_heads, state->value, replay_qkv_out, state->gdn_qk, state->gdn_v, heads, istride, seqs, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			QwenSkl2_qwen_gdn_gate_only_128_pdl(gb, rows, 1u, 0u, 1u, stream, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->retention, state->write_gate, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmCausalConvLaunchC(QH_CONV, LM_CONV_SWISH, 0u, 1u, win, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, state->qkv, state->gdn_channels, seqs, commit, step->sequence_row_indices, rows, stream, step->parent_rows) != SPARK_GPU_SUCCESS ||
		QwenSkl2_qwen_gdn_split_expand_gate_256_128_pdl(rows, 1u, 1u, 0u, 1u, stream, state->qkv, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, state->gdn_qk, state->gdn_v, heads, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkGpuError de = (commit != 0u && kept == 0 && CudaStagePrefillWave(step))
		? LmDeltaRuleChunkLaunchC(QH_VALUE_DIM, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, state->mixed, heads, 1u, seqs, commit, step->sequence_row_indices, stream)
		: LmDeltaRuleLaunchC(QH_VALUE_DIM, rows, pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept, state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, state->mixed, heads, 1u, seqs, commit, step->sequence_row_indices, stream, tree ? step->state_loads : 0, tree ? step->state_saves : 0, tree ? state->gdn_snapshots : 0);
	if ( de != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenGdn(QwenHybridState *state, const QwenHybridFrame *frame, const QwenHybridLayer *layer)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, heads = state->gdn_heads, exact = QwenExact(step), sms = step->multiprocessors, qkvz_w = state->gdn_channels + state->gdn_v;
	const uint64_t replay = (uint64_t)layer->recurrent_index * c->verify_rows, ba_w = (uint64_t)heads + heads;
	const bool prefill = CudaStagePrefillWave(step), nv4 = state->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	const bool fused_qkvz = (nv4 || ((prefill || rows >= LM_SKINNY_ROWS_WIDE) && exact == 0u)) && step->tree == 0u;
	uint16_t *qkv_dst = step->commit == 0u ? state->replay_qkv + replay * state->gdn_channels : state->qkv;
	uint16_t *ba_dst = step->commit == 0u ? state->replay_ba + replay * ba_w : state->ba;
	if ( !nv4 && !prefill && (rows < LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		if ( state->linear_bytes == 2u )
		{
			const QwenBf16Part parts[3] = {
				{ (const uint16_t *)layer->mix_weight, qkv_dst, state->gdn_channels, 0u },
				{ (const uint16_t *)(layer->mix_weight + (uint64_t)state->gdn_channels * c->hidden * 2u), state->z, state->gdn_v, 0u },
				{ layer->gdn_ba, ba_dst, 2u * heads, 0u }
			};
			if ( QwenLaunchBf16MultiOrSkinny(parts, 3u, state->normed, rows, c->hidden, exact, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const float *ms = (const float *)layer->mix_scale;
			const LmSkinnyDenseTarget t[2] = {
				{ layer->mix_weight, qkv_dst, 0, state->gdn_channels, state->gdn_channels, 0u, LmScaleTensorBuild(ms, LM_SCALE_ENCODING_F32, 1u, state->gdn_channels, c->hidden, 1u, QH_SCALE_K) },
				{ layer->mix_weight + (uint64_t)state->gdn_channels * c->hidden, state->z, 0, state->gdn_v, state->gdn_v, 0u, LmScaleTensorBuild(ms + (uint64_t)state->gdn_channels * (c->hidden / QH_SCALE_K), LM_SCALE_ENCODING_F32, 1u, state->gdn_v, c->hidden, 1u, QH_SCALE_K) }
			};
			if ( LmSkinnyDenseMultiC(LM_FMT_FP8, t, 2u, state->normed, rows, c->hidden, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK ||
				QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, ba_dst, rows, c->hidden, 2u * heads, exact, sms, stream, false) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else if ( fused_qkvz )
	{
		if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, state->gdn_qkvz, rows, c->hidden, qkvz_w, exact, sms, stream, prefill) != LM_LAUNCH_OK ||
			QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, ba_dst, rows, c->hidden, 2u * heads, exact, sms, stream, prefill) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( nv4 )
	{
		if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, state->gdn_qkvz, rows, c->hidden, qkvz_w, exact, sms, stream, prefill) != LM_LAUNCH_OK ||
			LmSplit2RowsLaunch(state->gdn_qkvz, qkv_dst, state->z, rows, state->gdn_channels, state->gdn_v, stream) != SPARK_GPU_SUCCESS ||
			QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, ba_dst, rows, c->hidden, 2u * heads, exact, sms, stream, prefill) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, qkv_dst, rows, c->hidden, state->gdn_channels, exact, sms, stream, prefill) != LM_LAUNCH_OK ||
		QwenLinear(state, layer->mix_weight + (uint64_t)state->gdn_channels * c->hidden * state->linear_bytes,
			layer->mix_scale ? (const float *)layer->mix_scale + (uint64_t)state->gdn_channels * (c->hidden / QH_SCALE_K) : 0, state->normed, state->z, rows, c->hidden, state->gdn_v, exact, sms, stream, prefill) != LM_LAUNCH_OK ||
		QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, ba_dst, rows, c->hidden, 2u * heads, exact, sms, stream, prefill) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkStatus st = QwenGdnRecur(state, layer, step, fused_qkvz ? state->gdn_qkvz : qkv_dst,
		ba_dst, 0, step->commit, stream, fused_qkvz ? qkvz_w : 0u, fused_qkvz && step->commit == 0u ? state->replay_qkv + replay * state->gdn_channels : 0);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( st != SPARK_STATUS_OK ) return st;
	const SparkGpuArg ga[8] = { SparkGpuArgP(state->mixed), SparkGpuArgP(fused_qkvz ? state->gdn_qkvz : state->z), SparkGpuArgP(layer->gdn_norm),
		SparkGpuArgP(state->mixed), SparkGpuArgU32(rows), SparkGpuArgU32(heads), SparkGpuArgU32(fused_qkvz ? qkvz_w : state->gdn_v), SparkGpuArgU32(fused_qkvz ? state->gdn_channels : 0u) };
	if ( QwenSkl2LaunchArgs(c->gdn_sigmoid_gate ? (uint32_t)QWENSKL2_head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16 : (uint32_t)QWENSKL2_head_rmsnorm_silu_gate_pdl_exact_128_bf16, (heads + 7u) >> 3u, rows, 1u, QH_THREADS, 1u, 0u, stream, ga, 8u) != SPARK_GPU_SUCCESS ||
		QwenLinear(state, layer->out_weight, layer->out_scale, state->mixed, state->partial, rows, state->gdn_v, c->hidden, exact, sms, stream, prefill) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenIndexPrepare(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, bool force_stream, bool host_dense)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const uint32_t rows = step->rows, sms = step->multiprocessors, exact = QwenExact(step);
	const uint32_t q_dim = c->index_heads * c->index_dim, idx_blocks = QwenIndexBlocks(c), idx_tail = QwenIndexTail(c), idx_ps = QwenIndexPageSlots(c);
	uint16_t *tail = state->index_tail + (uint64_t)layer->kv_index * base->slots * idx_tail * c->index_dim;
	const bool fast_skip = c->index_dim <= 256u && (c->index_dim & 7u) == 0u && c->index_heads + 1u <= QH_THREADS / LM_WARP_LANES && c->rope_dim == 64u && (c->hidden % 64u) == 0u && (q_dim % 64u) == 0u;
	const float rope_step = -2.0f * log2f(c->rope_theta) / (float)c->rope_dim;
	const uint32_t qprep_id = c->index_heads <= 4u ? (uint32_t)QWENSKL2_index_q_prep_qonly_128 : (uint32_t)QWENSKL2_index_q_prep_qonly_256;
	const uint32_t qprep_blk = c->index_heads <= 4u ? 128u : QH_THREADS;
	const SparkGpuArg qa[15] = { SparkGpuArgP(state->index_qk), SparkGpuArgP(layer->index_q_norm), SparkGpuArgP(step->positions),
		SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length), SparkGpuArgP(state->index_query), SparkGpuArgP(state->index_key),
		SparkGpuArgU32(rows), SparkGpuArgU32(c->index_heads), SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->rope_dim),
		SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks), SparkGpuArgF32(rope_step), SparkGpuArgF32(QH_EPSILON) };
	if ( fast_skip )
	{
		if ( host_dense )
		{
			if ( QwenProject(LM_FMT_BF16, layer->index_qk + (uint64_t)q_dim * c->hidden, 0, state->normed, state->index_key, rows, c->hidden, c->index_dim, exact, sms, stream, force_stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( !force_stream && (rows < LM_SKINNY_ROWS_WIDE || exact != 0u) )
		{
			if ( QwenSkl2_index_qk_exact_skip_128((QwenIndexWidth(c) + 7u) >> 3u, (rows + 7u) >> 3u, 1u, 0u, 1u, stream, layer->index_qk, state->normed, state->index_qk, state->index_key, step->sequence_of_row, step->context_length, step->positions, rows, c->hidden, q_dim, c->index_dim, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(qprep_id, rows, 1u, 1u, qprep_blk, 1u, 0u, stream, qa, 15u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const SparkGpuArg ma[11] = { SparkGpuArgP(layer->index_qk), SparkGpuArgP(state->normed), SparkGpuArgP(state->index_qk),
				SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions),
				SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(q_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks) };
			if ( QwenProject(LM_FMT_BF16, layer->index_qk + (uint64_t)q_dim * c->hidden, 0, state->normed, state->index_key, rows, c->hidden, c->index_dim, exact, sms, stream, force_stream) != LM_LAUNCH_OK ||
				QwenSkl2LaunchArgs(rows > 32u ? (uint32_t)QWENSKL2_index_q_mma_skip_64x64 : (uint32_t)QWENSKL2_index_q_mma_skip_32x64, q_dim / 64u, rows > 32u ? (rows + 63u) / 64u : (rows + 31u) / 32u, 1u, QH_THREADS, 1u, 0u, stream, ma, 11u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(qprep_id, rows, 1u, 1u, qprep_blk, 1u, 0u, stream, qa, 15u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else
	{
		if ( QwenProject(LM_FMT_BF16, layer->index_qk, 0, state->normed, state->index_qk, rows, c->hidden, QwenIndexWidth(c), exact, sms, stream, force_stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( c->index_dim <= 256u && (c->index_dim & 7u) == 0u && c->index_heads + 1u <= QH_THREADS / LM_WARP_LANES && c->rope_dim == 64u )
		{
			if ( QwenSkl2LaunchArgs((uint32_t)QWENSKL2_index_q_prep_256, rows, 1u, 1u, QH_THREADS, 1u, 0u, stream, qa, 15u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmSplit2RowsLaunch(state->index_qk, state->index_query, state->index_key, rows, q_dim, c->index_dim, stream) != SPARK_GPU_SUCCESS ||
			NormSkl2_head_rmsnorm_f32_pdl_bf16(c->index_heads, rows, 1u, 0u, 1u, stream, state->index_query, layer->index_q_norm, state->index_query, rows, c->index_heads, c->index_dim, QH_EPSILON, 1.0f) != SPARK_GPU_SUCCESS ||
			LmRopePerHeadLaunchC(LM_ROPE_HALF_SPLIT, LM_ROPE_FP32, state->index_query, step->positions, c->index_heads, c->index_dim, c->rope_dim, c->rope_theta, 0, 1.0f, 0u, rows, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->commit == 0u && SparkGpuMemcpyAsync(state->replay_index + (uint64_t)layer->kv_index * c->verify_rows * c->index_dim, state->index_key, (uint64_t)rows * c->index_dim * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const SparkGpuArg ba[17] = { SparkGpuArgP(state->index_key), SparkGpuArgP(tail), SparkGpuArgP(layer->index_k_norm),
		SparkGpuArgBuf(&state->index_views[layer->kv_index], 56u, 8u), SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->positions),
		SparkGpuArgP(state->row_lane), SparkGpuArgP(state->row_ordinal), SparkGpuArgP(step->sequence_row_begin), SparkGpuArgP(step->sequence_row_indices),
		SparkGpuArgP(step->recurrent_index), SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_ps),
		SparkGpuArgU32(c->rope_dim), SparkGpuArgF32(rope_step), SparkGpuArgF32(QH_EPSILON) };
	if ( QwenSkl2LaunchArgs(c->index_dim == 64u ? (uint32_t)QWENSKL2_index_block_store_64 : (uint32_t)QWENSKL2_index_block_store_128, rows, 1u, 1u, c->index_dim, 1u, 0u, stream, ba, 17u) != SPARK_GPU_SUCCESS ||
		QwenSkl2_index_tail_128(step->sequences, 1u, 1u, 0u, 1u, stream, state->index_key, tail, step->positions, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, step->commit, 0, c->index_dim, c->index_ratio) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenIndexSelect(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, bool prefill_unified, bool host_dense)
{
	if ( host_dense ) return SPARK_STATUS_OK;
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const uint32_t rows = step->rows, deg = base->tp_degree, idx_blocks = QwenIndexBlocks(c), idx_ps = QwenIndexPageSlots(c);
	const LmKvShardView *view = &state->index_views[layer->kv_index];
	const uint32_t total_blocks = (prefill_unified ? step->gather_context : 0u) / c->index_ratio;
	const uint32_t max_local = total_blocks > idx_blocks ? SparkKvShardGatherKeys(view->shard, total_blocks) : 0u;
	const uint64_t cand_cap = (uint64_t)base->max_rows * idx_blocks * sizeof(uint64_t), gath_cap = (uint64_t)deg * cand_cap;
	const uint64_t pack_b = (uint64_t)max_local * c->index_dim * 2u, keys_b = ((uint64_t)deg * pack_b + 63u) & ~(uint64_t)63u;
	const uint64_t score_f = gath_cap > keys_b ? (gath_cap - keys_b) / 4u : 0u;
	const float scale = 1.0f / sqrtf((float)c->index_dim);
	if ( prefill_unified && total_blocks > idx_blocks && max_local != 0u && max_local <= base->max_rows && pack_b <= cand_cap && score_f >= total_blocks && c->index_dim <= c->hidden && ((c->index_heads * c->index_dim) & 7u) == 0u )
	{
		uint16_t *pack_buf = (uint16_t *)state->index_candidates, *keys_buf = (uint16_t *)state->index_gathered;
		float *scores_buf = (float *)((uint8_t *)state->index_gathered + keys_b);
		const uint32_t chunk_rows = (uint32_t)(score_f / total_blocks) < rows ? (uint32_t)(score_f / total_blocks) : rows;
		if ( QwenSkl2_index_pack_local_keys_256(max_local, 1u, 1u, 0u, 1u, stream, view, step->sequence_of_row, total_blocks, max_local, deg > 1u ? pack_buf : keys_buf, c->index_dim, idx_ps) != SPARK_GPU_SUCCESS || CudaStageLaunched() != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( deg > 1u ) { const SparkStatus st = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, max_local, c->index_dim, pack_buf, keys_buf); if ( st != SPARK_STATUS_OK ) return st; }
		for ( uint32_t first = 0u; first < rows; first += chunk_rows )
		{
			const uint32_t cnt = rows - first < chunk_rows ? rows - first : chunk_rows;
			const SparkGpuArg ga[14] = { SparkGpuArgP(keys_buf), SparkGpuArgU32(max_local), SparkGpuArgU32(deg), SparkGpuArgP(state->index_query),
				SparkGpuArgP(step->positions), SparkGpuArgU32(first), SparkGpuArgU32(cnt), SparkGpuArgU32(total_blocks), SparkGpuArgP(scores_buf),
				SparkGpuArgF32(scale), SparkGpuArgU32(c->index_heads), SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks) };
			if ( QwenSkl2LaunchArgs(c->index_heads == 4u ? (uint32_t)QWENSKL2_index_gathered_score_h4_256 : (uint32_t)QWENSKL2_index_gathered_score_gen_256, (total_blocks + QH_THREADS - 1u) / QH_THREADS, cnt, 1u, QH_THREADS, 1u, 0u, stream, ga, 14u) != SPARK_GPU_SUCCESS ||
				QwenSkl2_index_local_mask_from_scores_256(cnt, 1u, 1u, 0u, 1u, stream, scores_buf, total_blocks, step->positions, first, cnt, state->index_mask, state->index_mask_words, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return CudaStageLaunched();
	}
	const SparkGpuArg sa[14] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->index_query), SparkGpuArgP(step->sequence_of_row),
		SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions), SparkGpuArgP(state->index_scores), SparkGpuArgP(state->index_candidates),
		SparkGpuArgU32(state->index_local_stride), SparkGpuArgF32(scale), SparkGpuArgU32(c->index_heads),
		SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks), SparkGpuArgU32(idx_ps) };
	if ( QwenSkl2LaunchArgs(c->index_heads == 4u ? (uint32_t)QWENSKL2_index_score_sharded_h4_256 : (uint32_t)QWENSKL2_index_score_sharded_gen_256, (state->index_local_stride + QH_THREADS - 1u) / QH_THREADS, rows, 1u, QH_THREADS, 1u, 0u, stream, sa, 14u) != SPARK_GPU_SUCCESS ||
		QwenSkl2_index_local_topk_pack_256(rows, 1u, 1u, 0u, 1u, stream, view->shard.degree, view->shard.rank, view->shard.grain, state->index_scores, state->index_local_stride, step->sequence_of_row, step->context_length, step->positions, state->index_local_selected, state->index_candidates, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS ||
		CudaStageLaunched() != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = CudaStageRoundNoWire(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, idx_blocks * 4u, state->index_candidates, state->index_gathered);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( QwenSkl2_index_gathered_select_mask_256(rows, 1u, 1u, 0u, 1u, stream, state->index_gathered, (uint32_t)((uint64_t)rows * idx_blocks), deg, step->sequence_of_row, step->context_length, step->positions, state->index_mask, state->index_mask_words, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

typedef struct QwenScanCtx { QwenPrefillSeqPlan *plan; uint32_t grain, degree, max_seq_rows, max_seq_prior, max_seq_peer, max_seq_total_ctx; } QwenScanCtx;

static inline void QwenScanRun(void *v, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	QwenScanCtx *x = (QwenScanCtx *)v;
	QwenPrefillSeqPlan *p = x->plan;
	const uint32_t total = old_ctx + len, b1 = (old_ctx + x->grain - 1u) / x->grain;
	const uint32_t peerk = old_ctx != 0u ? (((b1 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[s] = seq_id; p->row_begin[s] = r0; p->row_len[s] = len; p->old_ctx[s] = old_ctx;
	p->prior_off[s] = p->total_prior; p->peer_off[s] = p->total_peer; p->peer_keys[s] = peerk;
	p->total_prior += old_ctx; p->total_peer += peerk;
	if ( len > x->max_seq_rows ) x->max_seq_rows = len;
	if ( old_ctx > x->max_seq_prior ) x->max_seq_prior = old_ctx;
	if ( peerk > x->max_seq_peer ) x->max_seq_peer = peerk;
	if ( total > x->max_seq_total_ctx ) x->max_seq_total_ctx = total;
}

static inline SparkStatus QwenAttention(QwenHybridState *state, const QwenHybridFrame *frame, const QwenHybridLayer *layer)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, sms = step->multiprocessors, deg = base->tp_degree, exact = QwenExact(step), warps = QH_THREADS / LM_WARP_LANES;
	const uint32_t q_w = QwenQWidth(c), kv_w = QwenKvWidth(c), qkv_w = QwenQkvWidth(c);
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(c->heads, c->head_dim, deg) * 4u + c->hidden * 2u - 1u) / (c->hidden * 2u);
	const uint64_t stride = units * c->hidden * 2u / 4u;
	const LmKvShardView *view = &state->kv_views[layer->kv_index];
	const bool prefill = CudaStagePrefillWave(step), prefill_u = CudaStagePrefillUnified(step), indexer = QwenIsIndexer(c);
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > state->record_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, state->attn_local, rows, c->hidden, state->attn_rows, exact, sms, stream, prefill) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t group = c->heads / c->kv_heads, elem_first = base->tp_rank * state->attn_width;
	const uint32_t q_first = elem_first / c->head_dim, q_last = (elem_first + state->attn_width - 1u) / c->head_dim, rank_heads = q_last - q_first + 1u;
	const uint32_t kv_first = q_first / group, local_kvh = (q_last / group) - kv_first + 1u;
	bool uniform_kvh = true;
	for ( uint32_t p = 0u; p < deg; ++p )
		if ( ((p * state->attn_width + state->attn_width - 1u) / c->head_dim) / group - ((p * state->attn_width) / c->head_dim) / group + 1u != local_kvh ) uniform_kvh = false;
	QwenPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	QwenScanCtx sctx = { &plan, view->shard.grain, deg, 0u, 0u, 0u, 0u };
	const bool plan_ok = prefill && uniform_kvh && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u && CudaStageScanPrefillRunsC(step, QH_PREFILL_MAX_SEQS, &plan.count, QwenScanRun, &sctx);
	const uint32_t idx_blocks = QwenIndexBlocks(c);
	const bool host_dense = indexer && ((plan_ok && sctx.max_seq_total_ctx != 0u && (sctx.max_seq_total_ctx / c->index_ratio) <= idx_blocks) || (step->context != 0u && (step->context / c->index_ratio) <= idx_blocks));
	const uint64_t ubytes = (uint64_t)c->hidden * 2u, cap_b = (uint64_t)deg * state->record_stride * 4u;
	const uint32_t a2a_u = (deg > 1u && plan.total_prior != 0u) ? (uint32_t)(((uint64_t)plan.total_peer * local_kvh * (2u * c->head_dim) * 2u + ubytes - 1u) / ubytes) : 0u;
	const uint64_t a2a_st = (uint64_t)a2a_u * ubytes, kv_cur_b = (uint64_t)local_kvh * rows * (2u * c->head_dim) * 2u, prior_b = (uint64_t)local_kvh * plan.total_prior * (2u * c->head_dim) * 2u;
	const uint64_t q_used = (uint64_t)rows * rank_heads * c->head_dim;
	const bool direct_paged = c->tp_degree == 1u && (c->page_slots % 32u) == 0u;
	if ( plan_ok && (deg == 1u ? (kv_cur_b + prior_b) <= cap_b : (q_used + kv_cur_b / 2u <= (uint64_t)base->max_rows * q_w && (uint64_t)deg * a2a_st <= cap_b && prior_b <= cap_b)) )
	{
		const bool kv_only = c->rank_heads != 0u && deg > 1u && (2u * kv_w / deg) <= c->hidden;
		if ( deg > 1u )
		{
			if ( kv_only )
			{
				const uint32_t kvl = 2u * kv_w / deg;
				if ( QwenSkl2_qwen_pack_local_kv_256(LmGridBlocksC((uint64_t)rows * (kvl >> 3u), QH_THREADS), 1u, 1u, 0u, 1u, stream, state->attn_local, state->attn_query, rows, state->attn_rows, (2u * q_w / deg) >> 3u, kvl >> 3u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, kvl, state->attn_query, state->attn_gathered);
			}
			else { status = CudaStageAllGather(base, stream, rows, state->attn_rows, c->hidden, state->attn_local, state->attn_gathered); }
			if ( status != SPARK_STATUS_OK ) return status;
		}
		uint16_t *kv_cur = deg > 1u ? (state->attn_query + q_used) : (uint16_t *)state->send;
		uint16_t *kv_prior = deg > 1u ? (uint16_t *)state->send : (uint16_t *)((uint8_t *)state->send + kv_cur_b);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( QwenSkl2_qwen_attn_prep_local_gen((rank_heads + 2u * c->kv_heads + warps - 1u) / warps, rows, 1u, 0u, 1u, stream, state->attn_local, state->attn_gathered, layer->q_norm, layer->k_norm, step->positions, step->sequence_of_row, view, state->attn_query, state->merged_gate, kv_cur, rows, state->attn_rows, base->tp_rank, state->attn_width, q_first, rank_heads, kv_first, local_kvh, c->heads, c->kv_heads, deg, (c->rank_heads ? 1u : 0u) | (kv_only ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( indexer )
		{
			status = QwenIndexPrepare(state, layer, step, stream, prefill, host_dense);
			CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( status == SPARK_STATUS_OK ) status = QwenIndexSelect(state, layer, step, stream, prefill_u, host_dense);
			if ( status != SPARK_STATUS_OK ) return status;
		}
		else CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( CudaStageLaunched() != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( deg > 1u )
			{
				const uint32_t pb = (sctx.max_seq_peer + 7u) >> 3u;
				if ( QwenSkl2_qwen_prior_kv_pack_gen(pb, deg, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, state->attn_width, group, local_kvh, a2a_st, (uint8_t *)state->send, c->kv_heads) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_u, 0u, state->send, state->received);
				if ( status != SPARK_STATUS_OK ) return status;
				if ( QwenSkl2_qwen_prior_kv_unpack_gen(pb, deg, plan.count, 0u, 1u, stream, view->shard.degree, view->shard.grain, (const uint8_t *)state->received, a2a_st, &plan, local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( !direct_paged && QwenSkl2_qwen_prior_kv_direct_gen(sctx.max_seq_prior, local_kvh, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, kv_first, local_kvh, kv_prior, c->kv_heads) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const bool gl = deg == 1u || kv_only;
		const uint32_t qb = (sctx.max_seq_rows + 31u) / 32u, masked = (indexer && !host_dense) ? 1u : 0u;
		if ( QwenSkl2_qwen_local_prefill_attn_gen_256(direct_paged ? group * qb : rank_heads, direct_paged ? local_kvh : qb, plan.count, 41088u, 1u, stream, state->attn_query, kv_prior, kv_cur, view, step->sequence_of_row, gl ? state->attn_local : state->merged_gate, gl ? state->attn_rows : state->attn_width, step->positions, &plan, rows, rank_heads, q_first, group, kv_first, elem_first, state->attn_width, 1.0f / sqrtf((float)c->head_dim), masked ? state->index_mask : 0, masked ? state->index_mask_words : 0u, c->index_ratio, idx_blocks, state->merged, c->kv_heads, masked | (gl ? 2u : 0u) | (direct_paged ? 4u : 0u)) != SPARK_GPU_SUCCESS ||
			QwenLinear(state, layer->out_weight, layer->out_scale, state->merged, state->partial, rows, state->attn_width, c->hidden, exact, sms, stream, prefill) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const bool qkv_ng = c->rank_heads != 0u && deg > 1u && (q_w % (deg * c->head_dim)) == 0u && (kv_w % (deg * 8u)) == 0u && ((q_w + 2u * kv_w) / deg) <= c->hidden;
	if ( deg > 1u )
	{
		if ( qkv_ng )
		{
			const uint32_t ql = (q_w + 2u * kv_w) / deg;
			if ( QwenSkl2_qwen_pack_local_qkv_no_gate_256(LmGridBlocksC((uint64_t)rows * (ql >> 3u), QH_THREADS), 1u, 1u, 0u, 1u, stream, state->attn_local, state->attn_query, rows, state->attn_rows, (q_w / deg) >> 3u, (2u * kv_w / deg) >> 3u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, ql, state->attn_query, state->attn_gathered);
		}
		else { status = CudaStageAllGather(base, stream, rows, state->attn_rows, c->hidden, state->attn_local, state->attn_gathered); }
		if ( status != SPARK_STATUS_OK ) return status;
	}
	CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( QwenSkl2_qwen_hybrid_attn_prep_gen((c->heads + 2u * c->kv_heads + warps - 1u) / warps, rows, 1u, 0u, 1u, stream, state->attn_gathered, layer->q_norm, layer->k_norm, step->positions, step->tree ? step->slots : step->positions, step->sequence_of_row, view, state->attn_query, state->merged_gate, rows, state->attn_rows, base->tp_rank, state->attn_width, c->heads, c->kv_heads, deg, (c->rank_heads ? 1u : 0u) | (qkv_ng ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( indexer )
	{
		status = QwenIndexPrepare(state, layer, step, stream, prefill, host_dense);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( status == SPARK_STATUS_OK ) status = QwenIndexSelect(state, layer, step, stream, prefill_u, host_dense);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	else CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	bool split_done = false;
	if ( deg == 1u && !indexer && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u && !prefill )
	{
		const uint32_t gi = group <= 4u ? 0u : (group <= 6u ? 1u : 2u);
		static const uint32_t kBlk[3] = { 128u, 192u, 512u };
		static const uint32_t kSplit[3] = { QWENSKL2_qwen_gqa_split_decode_gen_128, QWENSKL2_qwen_gqa_split_decode_gen_192, QWENSKL2_qwen_gqa_split_decode_gen_512 };
		static const uint32_t kDir[3] = { QWENSKL2_qwen_gqa_direct_decode_gate_gen_128, QWENSKL2_qwen_gqa_direct_decode_gate_gen_192, QWENSKL2_qwen_gqa_direct_decode_gate_gen_512 };
		const uint32_t cr = (uint32_t)(state->split_gqa_floats / ((uint64_t)QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u)));
		if ( cr > 0u && (rows <= 16u || (step->commit == 0u && step->sequences < QH_VERIFY_INVARIANT_SEQS)) )
		{
			for ( uint32_t first = 0u; first < rows; first += cr )
			{
				const uint32_t cnt = rows - first < cr ? rows - first : cr;
				const SparkGpuArg sa[15] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->attn_query + (uint64_t)first * q_w),
					SparkGpuArgP(state->attn_local + (uint64_t)first * qkv_w), SparkGpuArgP(step->sequence_of_row + first),
					SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions + first),
					SparkGpuArgP(step->tree ? step->fork_positions + first : 0), SparkGpuArgP(step->tree ? step->slot_offsets + first : 0),
					SparkGpuArgF32(1.0f / sqrtf((float)c->head_dim)), SparkGpuArgP(state->send), SparkGpuArgP(state->merged + (uint64_t)first * q_w),
					SparkGpuArgU32(cnt), SparkGpuArgU32(c->heads), SparkGpuArgU32(c->kv_heads), SparkGpuArgU32(qkv_w >> 3u) };
				if ( QwenSkl2LaunchArgs(kSplit[gi], cnt, c->kv_heads, QH_GQA_MAX_SPLITS, kBlk[gi], 1u, 0u, stream, sa, 15u) != SPARK_GPU_SUCCESS ||
					QwenSkl2_qwen_gqa_split_reduce_gate_gen((c->heads + warps - 1u) / warps, cnt, 1u, 0u, 1u, stream, state->send, state->attn_local + (uint64_t)first * qkv_w, step->sequence_of_row + first, step->context_length, step->positions + first, state->merged + (uint64_t)first * q_w, cnt, c->heads, qkv_w >> 3u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			split_done = true;
		}
		else if ( step->tree == 0u && rows == step->sequences && rows > 16u )
		{
			const SparkGpuArg da[12] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->attn_query), SparkGpuArgP(state->attn_local),
				SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions),
				SparkGpuArgF32(1.0f / sqrtf((float)c->head_dim)), SparkGpuArgP(state->merged), SparkGpuArgU32(rows),
				SparkGpuArgU32(c->heads), SparkGpuArgU32(c->kv_heads), SparkGpuArgU32(qkv_w >> 3u) };
			if ( QwenSkl2LaunchArgs(kDir[gi], rows, c->kv_heads, 1u, kBlk[gi], 1u, 0u, stream, da, 12u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			split_done = true;
		}
	}
	if ( !split_done )
	{
		const uint32_t sb = QwenKvSlotBytes(c);
		if ( CudaStageLaunched() != SPARK_STATUS_OK ||
			LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * sb, sb, c->kv_heads, c->head_dim, c->head_dim, LmKvShardToAnyView(*view), state->attn_query, c->heads, step->sequence_of_row, step->context_length, step->positions, 1.0f / sqrtf((float)c->head_dim), state->send, stride, rows, stream, (indexer && !host_dense) ? state->index_mask : 0, state->index_mask_words, c->index_ratio, 0u, step->tree ? step->fork_positions : 0, step->tree ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( deg > 1u )
		{
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
			if ( status != SPARK_STATUS_OK ) return status;
			if ( QwenSkl2_qwen_hybrid_multi_merge_gate_gen(rows, 1u, 1u, 0u, 1u, stream, state->received, stride, deg, c->heads, base->tp_rank, qkv_ng ? state->attn_local : state->merged_gate, state->merged, rows, qkv_ng ? state->attn_rows : 0u, qkv_ng ? 1u : 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( QwenSkl2_qwen_hybrid_tp1_merge_gate_gen((c->heads + warps - 1u) / warps, rows, 1u, 0u, 1u, stream, state->send, state->attn_local, state->merged, rows, c->heads, qkv_w) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( CudaStageLaunched() != SPARK_STATUS_OK || QwenLinear(state, layer->out_weight, layer->out_scale, state->merged, state->partial, rows, state->attn_width, c->hidden, exact, sms, stream, prefill) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoe(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, uint32_t first, uint32_t rows, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const uint32_t sms = step->multiprocessors, routes = rows * c->top_k, exact = QwenExact(step);
	const bool prefill = CudaStagePrefillWave(step), multi_sh = !prefill && (rows < LM_SKINNY_ROWS_WIDE || exact != 0u);
	const uint16_t *normed = state->normed + (uint64_t)first * c->hidden;
	const LmWeightFormat efmt = LmWeightCodecFormatC(c->expert_codec);
	const LmLocalExpertRoutes er = { state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down, rows, routes, c->top_k, c->local_experts, sms };
	if ( multi_sh )
	{
		const LmSkinnyDenseTarget t[3] = {
			{ layer->moe_router, state->router_logits, 0, c->experts, c->experts, 0u, LmScaleTensorNone() },
			{ layer->moe_shared_gate_up, state->shared_gate_up, 0, 2u * c->shared_rows, 2u * c->shared_rows, 0u, LmScaleTensorNone() },
			{ layer->moe_shared_gate, state->shared_logit, 0, 1u, 1u, 0u, LmScaleTensorNone() }
		};
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, t, 3u, normed, rows, c->hidden, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenProject(LM_FMT_BF16, layer->moe_router, 0, normed, state->router_logits, rows, c->hidden, c->experts, exact, sms, stream, prefill) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, c->top_k, c->local_experts + 1u);
	const uint32_t n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N, n_dn = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES && routes <= 32u )
	{
		if ( QwenSkl2_moe_route_small_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, rows, c->experts, c->top_k, state->expert_first, c->local_experts, step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_expert, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_dn, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES )
		{
			if ( QwenSkl2_moe_softmax_topk_local_256(rows, 1u, 1u, 0u, 1u, stream, state->router_logits, c->experts, c->top_k, state->expert_first, c->local_experts, step->route_fault, state->route_expert, state->route_weight, state->route_global) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmRouterSoftmaxLaunchC(state->router_logits, state->router_probs, rows, c->experts, stream) != SPARK_GPU_SUCCESS ||
			LmTopkRouteLaunchC(rows, c->top_k, 1u, LM_TOPK_SCORE_IDENTITY, state->router_probs, c->experts, state->route_expert, state->route_weight, 0, 0, 1.0f, step->route_fault, stream) != SPARK_GPU_SUCCESS ||
			LmRouteLocalLaunch(state->route_expert, state->route_weight, state->route_global, routes, state->expert_first, c->local_experts, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( QwenSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, c->top_k, c->local_experts + 1u, state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_expert, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_dn, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t mean = (routes + c->experts - 1u) / c->experts;
	if ( c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && (c->hidden % 128u) == 0u && (c->moe_inter % 128u) == 0u )
	{
		const uint32_t ub = QwenLaneBucket(c->hidden >> 5u), db = QwenLaneBucket(c->moe_inter >> 5u);
		const uint32_t up_pb = QH_THREADS / (8u << ub), dn_spb = (QH_THREADS / (8u << db)) * 4u;
		if ( prefill || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE) )
		{
			static const uint32_t kU[3] = { QWENSKL2_moe_nvfp4_w1w3_m16, QWENSKL2_moe_nvfp4_w1w3_m32, QWENSKL2_moe_nvfp4_w1w3_m48 };
			static const uint32_t kD[3] = { QWENSKL2_moe_nvfp4_w2_m16, QWENSKL2_moe_nvfp4_w2_m32, QWENSKL2_moe_nvfp4_w2_m48 };
			const uint32_t mi = rows <= 128u ? 0u : (rows < 512u ? 1u : 2u);
			const SparkGpuArg ua[12] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter) };
			const SparkGpuArg da[12] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale), SparkGpuArgP(0), SparkGpuArgP(0), SparkGpuArgP(state->expert_act), SparkGpuArgP(0), SparkGpuArgP(state->expert_out), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(0), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden) };
			if ( QwenSkl2LaunchArgs(kU[mi], c->local_experts * ((c->moe_inter + 63u) / 64u), 1u, 1u, 256u, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(kD[mi], c->local_experts * ((c->hidden + 127u) / 128u), 1u, 1u, 256u, 1u, 0u, stream, da, 12u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			static const uint32_t kU[2][3] = {
				{ QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l8, QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l16, QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l32 },
				{ QWENSKL2_moe_nvfp4_skinny_w1w3_single_l8, QWENSKL2_moe_nvfp4_skinny_w1w3_single_l16, QWENSKL2_moe_nvfp4_skinny_w1w3_single_l32 }
			};
			static const uint32_t kD[2][3] = {
				{ QWENSKL2_moe_nvfp4_skinny_w2_batched_l8, QWENSKL2_moe_nvfp4_skinny_w2_batched_l16, QWENSKL2_moe_nvfp4_skinny_w2_batched_l32 },
				{ QWENSKL2_moe_nvfp4_skinny_w2_single_l8, QWENSKL2_moe_nvfp4_skinny_w2_single_l16, QWENSKL2_moe_nvfp4_skinny_w2_single_l32 }
			};
			const uint32_t sg = (rows == 1u) ? 1u : 0u, gy = sg ? routes : c->local_experts;
			const SparkGpuArg ua[12] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(sg ? state->packed_expert : state->route_source_token), SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->local_experts) };
			const SparkGpuArg da_s[9] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->packed_expert), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
			const SparkGpuArg da_b[8] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
			if ( QwenSkl2LaunchArgs(kU[sg][ub], (c->moe_inter + up_pb - 1u) / up_pb, gy, 1u, QH_THREADS, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(kD[sg][db], (c->hidden + dn_spb - 1u) / dn_spb, gy, 1u, QH_THREADS, 1u, 0u, stream, sg ? da_s : da_b, sg ? 9u : 8u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else if ( c->expert_codec == SPARK_WEIGHT_CODEC_BF16 && (c->hidden & 63u) == 0u && (c->moe_inter & 63u) == 0u && c->local_experts <= 256u )
	{
		const uint16_t *w1 = (const uint16_t *)layer->moe_w1, *w3 = (const uint16_t *)layer->moe_w3, *w2 = (const uint16_t *)layer->moe_w2;
		if ( prefill || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE) )
		{
			static const uint32_t kU[3] = { QWENSKL2_moe_bf16_mma_w1w3_16x64, QWENSKL2_moe_bf16_mma_w1w3_32x64, QWENSKL2_moe_bf16_mma_w1w3_64x64 };
			static const uint32_t kD[3] = { QWENSKL2_moe_bf16_mma_w2_16x64, QWENSKL2_moe_bf16_mma_w2_32x64, QWENSKL2_moe_bf16_mma_w2_64x128 };
			const uint32_t mi = mean <= 16u ? 0u : (mean <= 32u ? 1u : 2u), thr = mean <= 16u ? 128u : 256u;
			const SparkGpuArg ua[10] = { SparkGpuArgP(w1), SparkGpuArgP(w3), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter) };
			const SparkGpuArg da[7] = { SparkGpuArgP(w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden) };
			if ( QwenSkl2LaunchArgs(kU[mi], mean <= 16u ? sms * 4u : sms * 2u, 1u, 1u, thr, 1u, 0u, stream, ua, 10u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(kD[mi], mean <= 16u ? sms * 3u : sms * 2u, 1u, 1u, thr, 1u, 0u, stream, da, 7u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const uint32_t w1b = (c->moe_inter + 3u) / 4u, w2c = c->moe_inter >> 3u, lb = (w2c >= 32u && (w2c % 32u) == 0u) ? 2u : (w2c >= 16u ? 1u : 0u);
			const uint32_t w2b = (c->hidden + (128u / (8u << lb)) - 1u) / (128u / (8u << lb)), sg = (rows == 1u && c->local_experts > 64u) ? 1u : 0u;
			static const uint32_t kW2[2][3] = {
				{ QWENSKL2_moe_bf16_skinny_w2_batched_l8, QWENSKL2_moe_bf16_skinny_w2_batched_l16, QWENSKL2_moe_bf16_skinny_w2_batched_l32 },
				{ QWENSKL2_moe_bf16_skinny_w2_single_l8, QWENSKL2_moe_bf16_skinny_w2_single_l16, QWENSKL2_moe_bf16_skinny_w2_single_l32 }
			};
			const SparkGpuArg ds[8] = { SparkGpuArgP(w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->packed_expert), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
			const SparkGpuArg db[7] = { SparkGpuArgP(w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
			const SparkGpuError e1 = sg ? QwenSkl2_moe_bf16_skinny_w1w3_single(w1b, routes, 1u, 0u, 1u, stream, w1, w3, normed, state->packed_weight, state->group_row_offset, state->packed_expert, state->expert_act, c->hidden, c->moe_inter, c->local_experts)
				: QwenSkl2_moe_bf16_skinny_w1w3_batched(w1b, c->local_experts, 1u, 0u, 1u, stream, w1, w3, normed, state->packed_weight, state->group_row_offset, state->route_source_token, state->expert_act, c->hidden, c->moe_inter, c->local_experts);
			if ( e1 != SPARK_GPU_SUCCESS || QwenSkl2LaunchArgs(kW2[sg][lb], w2b, sg ? routes : c->local_experts, 1u, 128u, 1u, 0u, stream, sg ? ds : db, sg ? 8u : 7u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else
	{
		const bool us = prefill || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE);
		const LmScaleTensor w1s = LmWeightCodecScaleTensorC(c->expert_codec, layer->moe_w1_scale, c->local_experts, c->moe_inter, c->hidden);
		const LmScaleTensor w3s = LmWeightCodecScaleTensorC(c->expert_codec, layer->moe_w3_scale, c->local_experts, c->moe_inter, c->hidden);
		const LmScaleTensor w2s = LmWeightCodecScaleTensorC(c->expert_codec, layer->moe_w2_scale, c->local_experts, c->hidden, c->moe_inter);
		const int32_t s1 = us ? LmStreamGemmGroupedC(efmt, layer->moe_w1, w1s, normed, state->expert_gate, state->group_row_offset, state->route_source_token, c->local_experts, routes, c->hidden, c->moe_inter, sms, stream) : LmLocalExpertsUpC(efmt, &er, layer->moe_w1, w1s, normed, state->expert_gate, c->hidden, c->moe_inter, stream, exact);
		const int32_t s3 = s1 == LM_LAUNCH_OK ? (us ? LmStreamGemmGroupedC(efmt, layer->moe_w3, w3s, normed, state->expert_up, state->group_row_offset, state->route_source_token, c->local_experts, routes, c->hidden, c->moe_inter, sms, stream) : LmLocalExpertsUpC(efmt, &er, layer->moe_w3, w3s, normed, state->expert_up, c->hidden, c->moe_inter, stream, exact)) : s1;
		if ( s3 != LM_LAUNCH_OK || QwenSkl2_moe_swiglu_packed_256(LmGridBlocksC(c->moe_inter, QH_THREADS), routes, 1u, 0u, 1u, stream, state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, c->local_experts, state->expert_act, c->moe_inter) != SPARK_GPU_SUCCESS ||
			(us ? LmStreamGemmGroupedC(efmt, layer->moe_w2, w2s, state->expert_act, state->expert_out, state->group_row_offset, 0, c->local_experts, routes, c->moe_inter, c->hidden, sms, stream) : LmLocalExpertsDownC(efmt, &er, layer->moe_w2, w2s, state->expert_act, state->expert_out, c->moe_inter, c->hidden, stream, exact)) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	bool sh_act = false;
	if ( !multi_sh )
	{
		if ( c->shared_rows <= 256u && (c->hidden % 256u) == 0u )
		{
			const uint32_t tm = rows > 16u ? 32u : 16u;
			const SparkGpuArg a[6] = { SparkGpuArgP(layer->moe_shared_gate_up), SparkGpuArgP(normed), SparkGpuArgP(state->shared_act), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->shared_rows) };
			if ( QwenSkl2LaunchArgs(tm == 32u ? (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_32 : (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_16, ((rows + tm - 1u) / tm) * ((c->shared_rows + 15u) / 16u), 1u, 1u, 128u, 1u, 8u * (tm + 32u) * 128u, stream, a, 6u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			sh_act = true;
		}
		else if ( QwenProject(LM_FMT_BF16, layer->moe_shared_gate_up, 0, normed, state->shared_gate_up, rows, c->hidden, 2u * c->shared_rows, exact, sms, stream, prefill) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( QwenSkl2_stage_row_dot_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, normed, layer->moe_shared_gate, state->shared_logit, c->hidden) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( c->shared_rows <= 128u && (c->shared_rows & 7u) == 0u && c->top_k <= LM_MOE_LOCAL_MAX_TOPK && multi_sh )
	{
		LmWeightPrefetchNote(stream, layer->moe_shared_down, (uint64_t)c->hidden * c->shared_rows * sizeof(uint16_t));
		const uint32_t sl = (c->shared_rows >> 3u) >= 16u ? 16u : 8u;
		const SparkGpuArg fa[12] = { SparkGpuArgP(state->expert_out), SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert), SparkGpuArgP(state->shared_gate_up), SparkGpuArgP(layer->moe_shared_down), SparkGpuArgP(state->shared_logit), SparkGpuArgP(state->partial + (uint64_t)first * c->hidden), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->shared_rows), SparkGpuArgU32(c->top_k), SparkGpuArgU32(c->local_experts) };
		if ( QwenSkl2LaunchArgs(sl == 16u ? (uint32_t)QWENSKL2_moe_shared_down_finalize_l16 : (uint32_t)QWENSKL2_moe_shared_down_finalize_l8, (c->hidden + (128u / sl) - 1u) / (128u / sl), rows, 1u, 128u, 1u, 0u, stream, fa, 12u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( (!sh_act && QwenSkl2_swiglu_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->shared_gate_up, state->shared_act, c->shared_rows) != SPARK_GPU_SUCCESS) ||
		CudaStageLaunched() != SPARK_STATUS_OK ||
		QwenProject(LM_FMT_BF16, layer->moe_shared_down, 0, state->shared_act, state->shared_out, rows, c->shared_rows, c->hidden, exact, sms, stream, prefill) != LM_LAUNCH_OK ||
		QwenSkl2_moe_local_finalize_gated_256(LmVecBlocksC(c->hidden, QH_THREADS), rows, 1u, 0u, 1u, stream, state->expert_out, state->route_packed_row, state->route_expert, state->shared_out, state->shared_logit, state->partial + (uint64_t)first * c->hidden, c->top_k, c->local_experts, c->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenFfn(QwenHybridState *state, const QwenHybridFrame *frame, const QwenHybridLayer *layer)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	if ( c->moe != 0u ) return QwenMoe(state, layer, step, 0u, step->rows, stream);
	const uint32_t rows = step->rows, sms = step->multiprocessors, exact = QwenExact(step);
	const bool prefill = CudaStagePrefillWave(step);
	bool fused = false;
	if ( state->linear_bytes == 2u && c->hidden >= 256u && (c->hidden & 7u) == 0u && (state->ffn_rows & 1u) == 0u )
	{
		const bool use_mma = (prefill || (exact == 0u && rows >= LM_SKINNY_ROWS_WIDE)) && (c->hidden % 64u) == 0u;
		const SparkGpuArg a[6] = { SparkGpuArgP(layer->ffn_gate_up), SparkGpuArgP(state->normed), SparkGpuArgP(state->intermediate), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(state->ffn_rows) };
		if ( use_mma || (rows >= 2u && rows <= 32u) ) LmWeightPrefetchNote(stream, layer->ffn_gate_up, (uint64_t)2u * state->ffn_rows * c->hidden * sizeof(uint16_t));
		if ( use_mma )
		{
			static const uint32_t kIds[4] = { QWENSKL2_qwen_bf16_fused_swiglu_mma_16x64, QWENSKL2_qwen_bf16_fused_swiglu_mma_32x64, QWENSKL2_qwen_bf16_fused_swiglu_mma_64x32, QWENSKL2_qwen_bf16_fused_swiglu_mma_128x64 };
			const bool sm16 = rows <= 16u && state->ffn_rows < 1280u && (c->hidden % 256u) == 0u;
			const uint32_t idx = rows <= 16u ? 0u : (rows <= 32u ? 1u : (rows <= 64u ? 2u : 3u)), tm = 16u << idx, tn = sm16 ? 16u : (idx == 2u ? 32u : 64u);
			if ( QwenSkl2LaunchArgs(sm16 ? (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_16 : kIds[idx], ((rows + tm - 1u) / tm) * ((state->ffn_rows + tn - 1u) / tn), 1u, 1u, idx == 0u ? 128u : 256u, 1u, sm16 ? 49152u : (idx == 3u ? 3u * 256u * 128u : 0u), stream, a, 6u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			fused = true;
		}
		else if ( rows >= 2u && rows <= 32u )
		{
			static const uint32_t kIds[4] = { QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w1x4_r4_n4, QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w2x4_r4_n4, QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w4x2_r4_n4, QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w4x2_r8_n2 };
			const uint32_t tn = rows <= 8u ? 16u : (rows <= 16u ? 8u : 4u);
			if ( QwenSkl2LaunchArgs(kIds[rows <= 4u ? 0u : (rows <= 8u ? 1u : (rows <= 16u ? 2u : 3u))], (state->ffn_rows + tn - 1u) / tn, 1u, 1u, rows <= 4u ? 128u : 256u, 1u, 0u, stream, a, 6u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			fused = true;
		}
	}
	if ( (!fused && (QwenLinear(state, layer->ffn_gate_up, layer->ffn_gate_up_scale, state->normed, state->gate_up, rows, c->hidden, 2u * state->ffn_rows, exact, sms, stream, prefill) != LM_LAUNCH_OK ||
		QwenSkl2_swiglu_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->gate_up, state->intermediate, state->ffn_rows) != SPARK_GPU_SUCCESS)) ||
		CudaStageLaunched() != SPARK_STATUS_OK ||
		QwenLinear(state, layer->ffn_down, layer->ffn_down_scale, state->intermediate, state->partial, rows, state->ffn_rows, c->hidden, exact, sms, stream, prefill) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDumpLayer(QwenHybridState *state, uint32_t layer, const SparkStageRunnerStep *step, const uint16_t *hidden, const uint16_t *partial, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const bool hyper = QwenIsHyper(c);
	const uint32_t width = hyper && layer != 0xffffffffu ? QwenResidual(c) : c->hidden, header[4] = { hyper ? 0x484c5751u : 0x444c5751u, layer, step->rows, width };
	const uint64_t vals = (uint64_t)step->rows * width, parts = (uint64_t)step->rows * c->hidden;
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->dump_positions, step->positions, (size_t)step->rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->dump_rows, hidden, (size_t)vals * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
		(partial != 0 && SparkGpuMemcpy(state->dump_rows + vals, partial, (size_t)parts * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( !partial ) memset(state->dump_rows + vals, 0, (size_t)parts * sizeof(uint16_t));
	fwrite(header, sizeof(uint32_t), hyper ? 4u : 3u, state->dump);
	fwrite(state->dump_positions, sizeof(uint32_t), step->rows, state->dump);
	if ( hyper && layer == 0xffffffffu )
	{
		if ( !step->token_ids || SparkGpuMemcpy(state->dump_positions, step->token_ids, (size_t)step->rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fwrite(state->dump_positions, sizeof(uint32_t), step->rows, state->dump);
	}
	fwrite(state->dump_rows, sizeof(uint16_t), (size_t)(vals + parts), state->dump);
	fflush(state->dump);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenHcPre(QwenHybridState *state, const float *norm, const uint16_t *down, const uint16_t *up, const uint16_t *inject,
	uint16_t *mixed, uint32_t rows, uint32_t exact, uint32_t sms, SparkGpuStream stream, bool prefill_u)
{
	const QwenHybridConfig *c = QwenCfg(state);
	if ( !QwenIsHyper(c) ) return CudaStageLaunched();
	const uint32_t res_w = QwenResidual(c), hb = QwenHiddenBucket(c->hidden);
	const bool skinny = !prefill_u && (rows < LM_SKINNY_ROWS_WIDE || exact != 0u);
	if ( state->hc_pending_inject != 0u )
	{
		static const uint32_t kIn[3] = { QWENSKL2_hc_inject_norm_256_w2048, QWENSKL2_hc_inject_norm_256_w4096, QWENSKL2_hc_inject_norm_256_w8192 };
		state->hc_pending_inject = 0u;
		const SparkGpuArg ia[8] = { SparkGpuArgP(state->residual), SparkGpuArgP(state->partial), SparkGpuArgP(state->hc_inject), SparkGpuArgP(norm), SparkGpuArgP(state->hc_normed), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(kIn[hb], c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, ia, 8u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		static const uint32_t kGn[3] = { QWENSKL2_hc_group_rmsnorm_256_w2048, QWENSKL2_hc_group_rmsnorm_256_w4096, QWENSKL2_hc_group_rmsnorm_256_w8192 };
		const SparkGpuArg ga[6] = { SparkGpuArgP(state->residual), SparkGpuArgP(norm), SparkGpuArgP(state->hc_normed), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(kGn[hb], c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, ga, 6u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const SparkGpuArg da[9] = { SparkGpuArgP(down), SparkGpuArgP(inject), SparkGpuArgP(state->hc_normed), SparkGpuArgP(state->hc_low),
		SparkGpuArgP(inject ? state->hc_inject : 0), SparkGpuArgU32(rows), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->hc_low_rank) };
	const SparkGpuArg ua[8] = { SparkGpuArgP(up), SparkGpuArgP(state->hc_low), SparkGpuArgP(state->hc_normed), SparkGpuArgP(mixed),
		SparkGpuArgU32(rows), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->hc_low_rank) };
	if ( skinny )
	{
		static const uint32_t kDn[3][3] = {
			{ QWENSKL2_hc_down_gate_inject_skinny_t32_r1, QWENSKL2_hc_down_gate_inject_skinny_t32_r4, QWENSKL2_hc_down_gate_inject_skinny_t32_r8 },
			{ QWENSKL2_hc_down_gate_inject_skinny_t128_r1, QWENSKL2_hc_down_gate_inject_skinny_t128_r4, QWENSKL2_hc_down_gate_inject_skinny_t128_r8 },
			{ QWENSKL2_hc_down_gate_inject_skinny_t256_r1, QWENSKL2_hc_down_gate_inject_skinny_t256_r4, QWENSKL2_hc_down_gate_inject_skinny_t256_r8 }
		};
		static const uint32_t kUp[2][3] = {
			{ QWENSKL2_hc_up_mix_skinny_r4_l8, QWENSKL2_hc_up_mix_skinny_r4_l16, QWENSKL2_hc_up_mix_skinny_r4_l32 },
			{ QWENSKL2_hc_up_mix_skinny_r1_l8, QWENSKL2_hc_up_mix_skinny_r1_l16, QWENSKL2_hc_up_mix_skinny_r1_l32 }
		};
		const uint32_t ti = res_w >= 2048u ? 2u : (res_w >= 1024u ? 1u : 0u), ri = rows == 1u ? 0u : (rows <= 4u ? 1u : 2u);
		const uint32_t th = ti == 2u ? 256u : (ti == 1u ? 128u : 32u), rg = ri == 0u ? 1u : (ri == 1u ? 4u : 8u);
		const uint32_t lb = QwenLaneBucket(c->hc_low_rank >> 3u), cb = (c->hidden + (QH_THREADS / (8u << lb)) - 1u) / (QH_THREADS / (8u << lb));
		if ( QwenSkl2LaunchArgs(kDn[ti][ri], (c->hc_low_rank + (inject ? c->streams : 0u)) * ((rows + rg - 1u) / rg), 1u, 1u, th, 1u, 0u, stream, da, 9u) != SPARK_GPU_SUCCESS ||
			QwenSkl2LaunchArgs(kUp[rows == 1u ? 1u : 0u][lb], rows == 1u ? cb : cb * ((rows + 3u) / 4u), 1u, 1u, QH_THREADS, 1u, 0u, stream, ua, 8u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( (res_w % 64u) == 0u && (c->hc_low_rank % 64u) == 0u && (c->hidden % 64u) == 0u )
	{
		static const uint32_t kUp[4] = { QWENSKL2_qwen_hc_up_mix_mma_16, QWENSKL2_qwen_hc_up_mix_mma_32, QWENSKL2_qwen_hc_up_mix_mma_64, QWENSKL2_qwen_hc_up_mix_mma_128 };
		const bool u32 = ((res_w % 256u) == 0u) ? (rows <= 160u) : (rows <= 32u);
		const uint32_t tdn = u32 ? 32u : 64u, ui = rows >= 128u ? 3u : (rows > 32u ? 2u : ((rows > 16u || (res_w % 256u) != 0u) ? 1u : 0u)), utm = 16u << ui;
		const uint32_t dnid = u32 ? (inject ? (uint32_t)QWENSKL2_qwen_hc_down_gate_inject_mma_32x32 : (uint32_t)QWENSKL2_qwen_hc_down_gate_mma_32x32)
			: (inject ? (uint32_t)QWENSKL2_qwen_hc_down_gate_inject_mma_64x64 : (uint32_t)QWENSKL2_qwen_hc_down_gate_mma_64x64);
		if ( QwenSkl2LaunchArgs(dnid, ((rows + tdn - 1u) / tdn) * ((c->hc_low_rank + (inject ? c->streams : 0u) + tdn - 1u) / tdn), 1u, 1u, 128u, 1u, 0u, stream, da, 9u) != SPARK_GPU_SUCCESS ||
			QwenSkl2LaunchArgs(kUp[ui], ((rows + utm - 1u) / utm) * (c->hidden / 64u), 1u, 1u, ui == 3u ? 256u : 128u, 1u, 0u, stream, ua, 8u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenProject(LM_FMT_BF16, down, 0, state->hc_normed, state->hc_low, rows, res_w, c->hc_low_rank, exact, sms, stream, prefill_u) != LM_LAUNCH_OK ||
		QwenSkl2_hc_gate_256(LmVecBlocksC((uint64_t)rows * c->hc_low_rank, QH_THREADS), 1u, 1u, 0u, 1u, stream, state->hc_low, (uint64_t)rows * c->hc_low_rank, (float)c->streams) != SPARK_GPU_SUCCESS ||
		QwenProject(LM_FMT_BF16, up, 0, state->hc_low, state->hc_up, rows, c->hc_low_rank, res_w, exact, sms, stream, prefill_u) != LM_LAUNCH_OK ||
		QwenSkl2_hc_mix_vec_256(rows, 1u, 1u, 0u, 1u, stream, state->hc_up, state->hc_normed, mixed, c->streams, c->hidden) != SPARK_GPU_SUCCESS ||
		(inject != 0 && QwenSkl2_hc_inject_weights_vec_256(rows, 1u, 1u, 0u, 1u, stream, state->hc_normed, inject, state->hc_inject, c->streams, c->hidden) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenHcInject(QwenHybridState *s, uint32_t rows, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(s);
	if ( QwenSkl2_hc_inject_256(LmVecBlocksC(QwenResidual(c), QH_THREADS), rows, 1u, 0u, 1u, stream, s->residual, s->partial, s->hc_inject, c->streams, c->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenPleRecur(QwenHybridState *s, const SparkStageRunnerStep *step, const uint16_t *conv_in, const uint32_t *kept, uint32_t commit, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(s);
	if ( LmCausalConvLaunchC(c->ple_conv, LM_CONV_SWISH, 0u, c->ple_dilation, s->ple_window, step->recurrent_index, step->sequence_row_begin, kept, conv_in, s->ple_conv_weight, s->ple_conv_out, QwenResidual(c), step->sequences, commit, step->sequence_row_indices, step->rows, stream, 0) != SPARK_GPU_SUCCESS ||
		QwenSkl2_ngram_history_64((step->sequences + 63u) / 64u, 1u, 1u, 0u, 1u, stream, step->token_ids, 0, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, s->ple_history, QH_PLE_HISTORY, step->sequences, c->ple_orders, commit, kept) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenPle(QwenHybridState *state, const QwenHybridFrame *frame)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, sms = step->multiprocessors, exact = QwenExact(step), res_w = QwenResidual(c), ple_cols = QwenPleColumns(c), hb = QwenHiddenBucket(c->hidden);
	const uint64_t elems = (uint64_t)rows * res_w;
	SparkStatus status;
	if ( !step->token_ids ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( state->hc_pending_inject != 0u ) { state->hc_pending_inject = 0u; status = QwenHcInject(state, rows, stream); if ( status != SPARK_STATUS_OK ) return status; }
	CudaStageRowState(base, c->ple_layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( QwenSkl2_ngram_hash_64((rows + 63u) / 64u, 1u, 1u, 0u, 1u, stream, step->token_ids, 0, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, state->ple_history, QH_PLE_HISTORY, state->ple_multipliers, state->ple_vocab_sizes, state->ple_offsets, state->ple_ids, rows, c->ple_orders, c->ple_heads_per_order, c->ple_eos, c->ple_eos, 1u) != SPARK_GPU_SUCCESS ||
		(c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16
			? QwenSkl2_ngram_gather_bf16_256(rows, ple_cols, 1u, 0u, 1u, stream, state->ple_ids, state->ple_table, 0, state->ple_embed, state->ple_table_first, state->ple_table_rows, ple_cols, c->ple_head_dim)
			: QwenSkl2_ngram_gather_scaled_256(rows, ple_cols, 1u, 0u, 1u, stream, state->ple_ids, state->ple_table, (const uint8_t *)state->ple_table_scale, state->ple_embed, state->ple_table_first, state->ple_table_rows, ple_cols, c->ple_head_dim)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageLaunched();
	if ( status == SPARK_STATUS_OK ) status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, state->ple_embed, state->ple_embed);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( !CudaStagePrefillWave(step) && (rows < LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		const QwenBf16Part parts[2] = { { state->ple_key_weight, state->ple_key, res_w, 0u }, { state->ple_value_weight, state->ple_value, c->hidden, 0u } };
		if ( QwenLaunchBf16MultiOrSkinny(parts, 2u, state->ple_embed, rows, c->hidden, exact, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenProject(LM_FMT_BF16, state->ple_key_weight, 0, state->ple_embed, state->ple_key, rows, c->hidden, res_w, exact, sms, stream, CudaStagePrefillWave(step)) != LM_LAUNCH_OK ||
		QwenProject(LM_FMT_BF16, state->ple_value_weight, 0, state->ple_embed, state->ple_value, rows, c->hidden, c->hidden, exact, sms, stream, CudaStagePrefillWave(step)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (c->hidden & 7u) == 0u && c->hidden <= QH_THREADS * LM_RMS_NORM_STAGED )
	{
		static const uint32_t kP[3] = { QWENSKL2_ple_key_query_gate_norm_256_w2048, QWENSKL2_ple_key_query_gate_norm_256_w4096, QWENSKL2_ple_key_query_gate_norm_256_w8192 };
		const SparkGpuArg pa[11] = { SparkGpuArgP(state->ple_key), SparkGpuArgP(state->residual), SparkGpuArgP(state->ple_value), SparkGpuArgP(state->ple_norm_key), SparkGpuArgP(state->ple_norm_query), SparkGpuArgP(state->ple_norm_conv), SparkGpuArgP(state->ple_gated), SparkGpuArgP(state->ple_conv_in), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(kP[hb], c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, pa, 11u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		static const uint32_t kGn[3] = { QWENSKL2_hc_group_rmsnorm_256_w2048, QWENSKL2_hc_group_rmsnorm_256_w4096, QWENSKL2_hc_group_rmsnorm_256_w8192 };
		const SparkGpuArg a0[6] = { SparkGpuArgP(state->ple_key), SparkGpuArgP(state->ple_norm_key), SparkGpuArgP(state->ple_key), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		const SparkGpuArg a1[6] = { SparkGpuArgP(state->residual), SparkGpuArgP(state->ple_norm_query), SparkGpuArgP(state->ple_query), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		const SparkGpuArg a2[6] = { SparkGpuArgP(state->ple_gated), SparkGpuArgP(state->ple_norm_conv), SparkGpuArgP(state->ple_conv_in), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(kGn[hb], c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, a0, 6u) != SPARK_GPU_SUCCESS ||
			QwenSkl2LaunchArgs(kGn[hb], c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, a1, 6u) != SPARK_GPU_SUCCESS ||
			QwenSkl2_hc_key_gate_256(c->streams, rows, 1u, 0u, 1u, stream, state->ple_key, state->ple_query, state->ple_value, state->ple_gated, c->streams, c->hidden) != SPARK_GPU_SUCCESS ||
			QwenSkl2LaunchArgs(kGn[hb], c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, a2, 6u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->commit == 0u && SparkGpuMemcpyAsync(state->replay_ple, state->ple_conv_in, elems * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	status = QwenPleRecur(state, step, state->ple_conv_in, 0, step->commit, stream);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( QwenSkl2_hc_add_256(LmVecBlocksC(elems, QH_THREADS), 1u, 1u, 0u, 1u, stream, state->residual, state->ple_gated, state->ple_conv_out, elems) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, c->ple_layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return CudaStageLaunched();
}

static inline SparkStatus QwenRmsNorm(QwenHybridState *s, const QwenHybridFrame *f, const float *w, bool add)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint16_t *h = f->step->hidden_bf16;
	const SparkGpuError err = c->hidden == 5120u
		? (add ? QwenSkl2_fused_residual_rmsnorm_pdl_exact_5120_bf16x8(f->step->rows, 1u, 1u, 0u, 1u, f->stream, h, s->partial, w, s->normed, QH_EPSILON)
			: QwenSkl2_rmsnorm_pdl_exact_5120_bf16x8(f->step->rows, 1u, 1u, 0u, 1u, f->stream, h, 0, w, s->normed, QH_EPSILON))
		: QwenSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(f->step->rows, 1u, 1u, 0u, 1u, f->stream, h, add ? s->partial : 0, w, add ? h : 0, s->normed, c->hidden, c->hidden, QH_EPSILON);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus QwenStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	QwenHybridState *s = (QwenHybridState *)model;
	QwenHybridFrame *f = (QwenHybridFrame *)frame_void;
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences > base->slots || (step->commit == 0u && step->rows > c->verify_rows) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( (step->commit == 0u && ((QwenGdnLayers(c) && (!s->replay_qkv || !s->replay_ba)) || (QwenIsPle(c) && !s->replay_ple) || (QwenIsIndexer(c) && !s->replay_index))) ||
		(step->tree != 0u && (!QwenTreeVerify(c) || step->commit != 0u || step->sequences != 1u || !s->gdn_snapshots || !step->slots || !step->fork_positions || !step->slot_offsets || !step->parent_rows || !step->state_loads || !step->state_saves)) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	s->hc_pending_inject = 0u; f->step = step; f->stream = stream;
	if ( s->dump != 0 )
	{
		SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
		if ( SparkGpuStreamIsCapturing(stream, &cap) != SPARK_GPU_SUCCESS || cap != SPARK_GPU_CAPTURE_STATUS_NONE ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		const SparkStatus st = QwenDumpLayer(s, 0xffffffffu, step, step->hidden_bf16, 0, stream);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	if ( QwenIsHyper(c) )
	{
		if ( QwenSkl2_hc_expand_streams_256(LmVecBlocksC(c->hidden, QH_THREADS), step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, s->residual, c->streams, c->hidden, step->rows) != SPARK_GPU_SUCCESS ||
			((QwenIsPle(c) || QwenIsIndexer(c)) && QwenSkl2_ngram_row_lanes_256(step->sequences, 1u, 1u, 0u, 1u, stream, step->sequence_row_begin, step->sequence_row_indices, s->row_lane, s->row_ordinal) != SPARK_GPU_SUCCESS) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridFrame *f = (const QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(s);
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridLayer *l = &s->layers[index];
	SparkStatus st = SPARK_STATUS_OK;
	(void)queue;
	if ( QwenIsHyper(c) && QwenIsPle(c) && index == c->ple_layer ) st = QwenPle(s, f);
	for ( uint32_t part = 0u; part < 2u && st == SPARK_STATUS_OK; ++part )
	{
		st = QwenIsHyper(c)
			? QwenHcPre(s, l->hc_norm[part], l->hc_down[part], l->hc_up[part], l->hc_inject[part], s->normed, f->step->rows, QwenExact(f->step), f->step->multiprocessors, f->stream, CudaStagePrefillWave(f->step))
			: QwenRmsNorm(s, f, part == 0u ? l->input_norm : l->post_norm, part != 0u || index != 0u);
		if ( st == SPARK_STATUS_OK ) st = part == 1u ? QwenFfn(s, f, l) : (QwenIsAttn(c, index) ? QwenAttention(s, f, l) : QwenGdn(s, f, l));
		if ( st == SPARK_STATUS_OK && c->tp_degree > 1u ) st = CudaStageAllReduceSum(base, f->stream, s->partial, f->step->rows);
		if ( st == SPARK_STATUS_OK && QwenIsHyper(c) ) { if ( !s->dump ) s->hc_pending_inject = 1u; else st = QwenHcInject(s, f->step->rows, f->stream); }
	}
	if ( st == SPARK_STATUS_OK && s->dump != 0 ) st = QwenDumpLayer(s, index, f->step, QwenIsHyper(c) ? s->residual : f->step->hidden_bf16, s->partial, f->stream);
	if ( st == SPARK_STATUS_OK && s->tap_slab != 0 && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[index] * c->hidden;
		if ( QwenIsHyper(c) )
		{
			if ( s->hc_pending_inject != 0u ) { s->hc_pending_inject = 0u; st = QwenHcInject(s, f->step->rows, f->stream); }
			if ( st == SPARK_STATUS_OK && NormSkl2_lm_stream_mean_rows_pdl(LmGridBlocksC(c->hidden, QH_THREADS), f->step->rows, 1u, 0u, 1u, f->stream, s->residual, dst, f->step->rows, c->streams, c->hidden, s->tap_stride) != SPARK_GPU_SUCCESS )
				st = SPARK_STATUS_INTERNAL_ERROR;
		}
		else if ( NormSkl2_lm_add_rows_strided_pdl_bf16x8(LmGridBlocksC(c->hidden, QH_THREADS), f->step->rows, 1u, 0u, 1u, f->stream, f->step->hidden_bf16, s->partial, dst, f->step->rows, c->hidden, s->tap_stride) != SPARK_GPU_SUCCESS )
			st = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( st == SPARK_STATUS_OK ) CudaStageLayerDone(base, index);
	return st;
}

static inline SparkStatus QwenStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridFrame *f = (const QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(s);
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( QwenIsHyper(c) ) return QwenHcPre(s, s->final_hc_norm, s->final_hc_down, s->final_hc_up, 0, f->step->hidden_bf16, f->step->rows, QwenExact(f->step), f->step->multiprocessors, f->stream, CudaStagePrefillWave(f->step));
	const uint64_t width = (uint64_t)f->step->rows * c->hidden;
	if ( NormSkl2_add_elements_pdl_exact_bf16x8(LmVecBlocksC(width, QH_THREADS), 1u, 1u, 0u, 1u, f->stream, f->step->hidden_bf16, s->partial, width) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(QwenStep, QwenStepBegin, QwenStepLayer, QwenStepEnd, QwenHybridFrame, QwenCfg((const QwenHybridState *)model)->layers)

static inline uint64_t QwenPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	const uint64_t rows = base->max_rows, slots = lane == 0u ? base->slots : 0u, routes = rows * (c->moe ? c->top_k : 0u), width = rows * c->hidden * 2u, replay = lane == 0u ? c->verify_rows : 0u;
	const bool hyper = QwenIsHyper(c), ple = QwenIsPle(c), idx = QwenIsIndexer(c);
	const uint64_t rw = QwenResidual(c), qw = QwenQWidth(c), qkvw = QwenQkvWidth(c), iw = QwenIndexWidth(c), ib = QwenIndexBlocks(c), gl = QwenGdnLayers(c), al = QwenAttnLayers(c);
	const uint64_t sf = (uint64_t)base->tp_degree * s->record_stride > s->split_gqa_floats ? (uint64_t)base->tp_degree * s->record_stride : s->split_gqa_floats;
	const CudaStageSlice pers[] = {
		{ (void **)&s->normed, width }, { (void **)&s->partial, width }, { (void **)&s->residual, hyper ? rows * rw * 2u : 0u }, { (void **)&s->hc_inject, hyper ? rows * c->streams * 4u : 0u },
		{ (void **)&s->row_lane, ple || idx ? rows * 4u : 0u }, { (void **)&s->row_ordinal, ple || idx ? rows * 4u : 0u },
		{ (void **)&s->gdn_state, gl * slots * s->gdn_state_bytes }, { (void **)&s->gdn_window, gl * slots * s->gdn_window_bytes },
		{ (void **)&s->gdn_snapshots, replay && QwenTreeVerify(c) ? LmDeltaRuleSnapshotBytes(s->gdn_heads, QH_KEY_DIM, QH_VALUE_DIM) : 0u },
		{ (void **)&s->replay_qkv, gl * replay * s->gdn_channels * 2u }, { (void **)&s->replay_ba, gl * replay * 2u * s->gdn_heads * 2u },
		{ (void **)&s->replay_ple, ple ? replay * rw * 2u : 0u }, { (void **)&s->replay_index, al * replay * c->index_dim * 2u },
		{ (void **)&s->ple_window, slots * s->ple_window_bytes }, { (void **)&s->ple_history, ple ? slots * QH_PLE_HISTORY * 4u : 0u },
		{ (void **)&s->index_tail, al * slots * QwenIndexTail(c) * c->index_dim * 2u },
	};
	const uint64_t fixed = (CUDA_STAGE_PLACE(pers, base_ptr) + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
	uint8_t *sb = base_ptr ? base_ptr + fixed : 0;
	uint64_t scr = 0u, b;
	if ( c->moe != 0u )
	{
		const bool fnv = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && (c->hidden % 128u) == 0u && (c->moe_inter % 128u) == 0u, wt = c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES;
		const CudaStageSlice fm[] = {
			{ (void **)&s->router_logits, rows * c->experts * 2u }, { (void **)&s->router_probs, rows * (!wt ? c->experts : 0u) * 4u },
			{ (void **)&s->route_expert, routes * 4u }, { (void **)&s->route_global, routes * 4u }, { (void **)&s->route_weight, routes * 4u },
			{ (void **)&s->group_row_offset, (c->local_experts + 2u) * 4u }, { (void **)&s->route_packed_row, routes * 4u }, { (void **)&s->route_source_token, routes * 4u },
			{ (void **)&s->packed_expert, routes * 4u }, { (void **)&s->tile_prefix_up, (c->local_experts + 2u) * 4u }, { (void **)&s->tile_prefix_down, (c->local_experts + 2u) * 4u },
			{ (void **)&s->packed_weight, routes * 4u }, { (void **)&s->expert_gate, routes * (!fnv ? c->moe_inter : 0u) * 2u }, { (void **)&s->expert_up, routes * (!fnv ? c->moe_inter : 0u) * 2u },
			{ (void **)&s->expert_act, routes * c->moe_inter * 2u }, { (void **)&s->expert_out, routes * c->hidden * 2u },
			{ (void **)&s->shared_gate_up, rows * 2u * c->shared_rows * 2u }, { (void **)&s->shared_act, rows * c->shared_rows * 2u }, { (void **)&s->shared_out, width }, { (void **)&s->shared_logit, rows * 2u },
		};
		b = CUDA_STAGE_PLACE(fm, sb); if ( b > scr ) scr = b;
	}
	else { const CudaStageSlice fd[] = { { (void **)&s->gate_up, rows * 2u * s->ffn_rows * 2u }, { (void **)&s->intermediate, rows * s->ffn_rows * 2u } }; b = CUDA_STAGE_PLACE(fd, sb); if ( b > scr ) scr = b; }
	const CudaStageSlice gq[] = { { (void **)&s->qkv, rows * s->gdn_channels * 2u }, { (void **)&s->z, rows * s->gdn_v * 2u } };
	const CudaStageSlice gqz[] = { { (void **)&s->gdn_qkvz, rows * (s->gdn_channels + s->gdn_v) * 2u } };
	const uint64_t ga = CUDA_STAGE_PLACE(gq, sb), gq_al = (ga + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
	const bool sep_qz = s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	const uint64_t gb = CUDA_STAGE_PLACE(gqz, sep_qz ? (sb ? sb + gq_al : 0) : sb);
	const uint64_t gh = ((sep_qz ? gq_al + gb : (ga > gb ? ga : gb)) + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
	const CudaStageSlice gr[] = {
		{ (void **)&s->ba, rows * 2u * s->gdn_heads * 2u }, { (void **)&s->value, rows * s->gdn_v * 2u },
		{ (void **)&s->query_heads, rows * s->gdn_heads * QH_KEY_DIM * 2u }, { (void **)&s->key_heads, rows * s->gdn_heads * QH_KEY_DIM * 2u },
		{ (void **)&s->retention, rows * s->gdn_heads * QH_KEY_DIM * 4u }, { (void **)&s->write_gate, rows * s->gdn_heads * 4u }, { (void **)&s->mixed, rows * s->gdn_v * 2u },
	};
	b = gh + CUDA_STAGE_PLACE(gr, sb ? sb + gh : 0); if ( b > scr ) scr = b;
	const CudaStageSlice ag[] = {
		{ (void **)&s->attn_local, rows * s->attn_rows * 2u }, { (void **)&s->attn_gathered, c->tp_degree > 1u ? rows * qkvw * 2u : 0u },
		{ (void **)&s->attn_query, rows * qw * 2u }, { (void **)&s->send, sf * 4u }, { (void **)&s->received, c->tp_degree > 1u ? (uint64_t)base->tp_degree * s->record_stride * 4u : 0u },
		{ (void **)&s->merged, rows * s->attn_width * 2u }, { (void **)&s->merged_gate, c->tp_degree > 1u ? rows * s->attn_width * 2u : 0u },
		{ (void **)&s->index_qk, idx ? rows * iw * 2u : 0u }, { (void **)&s->index_query, idx ? rows * c->index_heads * c->index_dim * 2u : 0u },
		{ (void **)&s->index_key, idx ? rows * c->index_dim * 2u : 0u }, { (void **)&s->index_scores, idx ? rows * s->index_local_stride * 4u : 0u },
		{ (void **)&s->index_local_selected, idx ? rows * ib * 4u : 0u }, { (void **)&s->index_candidates, idx ? rows * ib * 8u : 0u },
		{ (void **)&s->index_gathered, idx ? (uint64_t)base->tp_degree * rows * ib * 8u : 0u }, { (void **)&s->index_mask, idx ? rows * s->index_mask_words * 4u : 0u },
	};
	b = CUDA_STAGE_PLACE(ag, sb); if ( b > scr ) scr = b;
	const bool fple = ple && (c->hidden & 7u) == 0u && c->hidden <= QH_THREADS * LM_RMS_NORM_STAGED;
	const CudaStageSlice hp[] = {
		{ (void **)&s->hc_normed, hyper ? rows * rw * 2u : 0u }, { (void **)&s->hc_low, hyper ? rows * c->hc_low_rank * 2u : 0u }, { (void **)&s->hc_up, hyper ? rows * rw * 2u : 0u },
		{ (void **)&s->ple_ids, ple ? rows * QwenPleColumns(c) * 8u : 0u }, { (void **)&s->ple_embed, ple ? width : 0u }, { (void **)&s->ple_key, ple ? rows * rw * 2u : 0u },
		{ (void **)&s->ple_query, ple && !fple ? rows * rw * 2u : 0u }, { (void **)&s->ple_value, ple ? width : 0u }, { (void **)&s->ple_gated, ple ? rows * rw * 2u : 0u },
		{ (void **)&s->ple_conv_in, ple ? rows * rw * 2u : 0u }, { (void **)&s->ple_conv_out, ple ? rows * rw * 2u : 0u },
	};
	b = CUDA_STAGE_PLACE(hp, sb); if ( b > scr ) scr = b;
	if ( base_ptr && c->tp_degree == 1u ) { s->attn_gathered = s->attn_local; s->received = s->send; s->merged_gate = 0; }
	return fixed + scr;
}

static inline void QwenReleaseFn(void *m) { QwenHybridState *s = (QwenHybridState *)m; if ( s->dump ) fclose(s->dump); free(s->dump_rows); free(s->dump_positions); }

static inline SparkStatus QwenConfigFn(void *model, const SparkStageRunnerConfiguration *cf)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(s);
	if ( !s || !cf || cf->tp_degree == 0u || cf->tp_rank >= cf->tp_degree || (c->vocab % cf->tp_degree) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const CudaStagePackCheck base[] = { { "tp_degree", cf->tp_degree }, { "tp_rank", cf->tp_rank }, { "hidden", c->hidden }, { "layers", c->layers }, { "vocab_rows", c->vocab / cf->tp_degree } };
	SparkStatus st = CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, base);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( c->moe )
	{
		const uint32_t ef = cf->tp_rank * c->local_experts;
		const CudaStagePackCheck moe[] = { { "experts", c->experts }, { "local_experts", c->local_experts }, { "expert_first", ef }, { "top_k", c->top_k } };
		if ( (st = CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, moe)) != SPARK_STATUS_OK ) return st;
		s->expert_first = ef;
	}
	else if ( SparkNamedPackConfigU32(&s->pack.pack, "ffn_rows", &s->ffn_rows) != SPARK_STATUS_OK || !s->ffn_rows || s->ffn_rows % QH_SCALE_K != 0u ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( QwenIsHyper(c) )
	{
		const CudaStagePackCheck hc[] = { { "hc_streams", c->streams }, { "hc_lowrank", c->hc_low_rank }, { "shared_rows", c->shared_rows } };
		if ( (st = CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, hc)) != SPARK_STATUS_OK ) return st;
	}
	if ( QwenIsPle(c) )
	{
		const CudaStagePackCheck ple[] = { { "ple_layer", c->ple_layer }, { "ple_eos", c->ple_eos } };
		const CudaStagePackValue tbl[] = { { "ple_table_first", &s->ple_table_first }, { "ple_table_rows", &s->ple_table_rows } };
		if ( (st = CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, ple)) != SPARK_STATUS_OK ) return st;
		if ( CUDA_STAGE_PACK_VALUES(&s->pack.pack, tbl) != SPARK_STATUS_OK || !s->ple_table_rows ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenShapeFn(void *model)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const CudaStageState *b = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	s->gdn_heads = c->gdn_value_heads / b->tp_degree; s->gdn_qk = c->gdn_key_heads / b->tp_degree * QH_KEY_DIM;
	s->gdn_v = s->gdn_heads * QH_VALUE_DIM; s->gdn_channels = 2u * s->gdn_qk + s->gdn_v;
	s->attn_rows = QwenQkvWidth(c) / b->tp_degree; s->attn_width = QwenQWidth(c) / b->tp_degree;
	s->gdn_state_bytes = (uint64_t)s->gdn_heads * QH_KEY_DIM * QH_VALUE_DIM * 4u; s->gdn_window_bytes = (uint64_t)s->gdn_channels * QH_CONV * 2u;
	s->ple_window_bytes = QwenIsPle(c) ? (uint64_t)QwenResidual(c) * QwenPleSpan(c) * 2u : 0u;
	if ( QwenIsIndexer(c) )
	{
		SparkKvShard sh = { b->tp_degree, b->tp_rank, 1u };
		const uint32_t blks = s->max_positions / c->index_ratio, ib = QwenIndexBlocks(c);
		const uint32_t loc = ((SparkKvShardGatherKeys(sh, blks) + 63u) / 64u) * 64u, glob = ((blks + 63u) / 64u) * 64u;
		s->index_local_stride = loc > ib ? loc : ib; s->index_global_stride = glob > ib ? glob : ib; s->index_mask_words = s->index_global_stride / 32u;
	}
	s->record_stride = CudaStageRecordStride(b->max_rows, LmGqaShardRecordFloats(c->heads, c->head_dim, b->tp_degree), c->hidden);
	s->split_gqa_floats = (c->tp_degree == 1u && !QwenIsIndexer(c) && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u)
		? (uint64_t)(b->max_rows < 64u ? b->max_rows : 64u) * QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u) : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrepareFn(void *model, const SparkStageRunnerConfiguration *cf)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(s);
	for ( uint32_t i = 0u; i < c->layers; ++i ) s->tap_output[i] = -1;
#ifdef DEBUG
	if ( c->dump_env && getenv(c->dump_env) )
	{
		const uint64_t mr = QwenBaseC(s)->max_rows, row_el = (uint64_t)QwenResidual(c) + c->hidden;
		if ( mr > SIZE_MAX / sizeof(uint32_t) || row_el > (SIZE_MAX / sizeof(uint16_t)) / (mr != 0u ? mr : 1u) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		s->dump = fopen(getenv(c->dump_env), "wb");
		s->dump_rows = (uint16_t *)malloc((size_t)(mr * row_el) * sizeof(uint16_t));
		s->dump_positions = (uint32_t *)malloc((size_t)mr * sizeof(uint32_t));
		if ( !s->dump || !s->dump_rows || !s->dump_positions ) {
			if ( s->dump ) { fclose(s->dump); s->dump = 0; }
			free(s->dump_rows); s->dump_rows = 0; free(s->dump_positions); s->dump_positions = 0;
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		fprintf(stderr, "%s: this rank dumps every layer's residual and sublayer output to %s (debug; graphs off)\n", c->tag, getenv(c->dump_env));
	}
#endif
	s->linear_codec = cf->linear_weight_codec;
	if ( cf->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && !c->moe ) { s->linear_bytes = 1u; s->linear_kind = "fp8_e4m3"; }
	else if ( cf->linear_weight_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && !c->moe ) { s->linear_bytes = 0u; s->linear_kind = "nvfp4_e2m1"; }
	else if ( cf->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ) { s->linear_bytes = 2u; s->linear_kind = "bf16"; }
	else { fprintf(stderr, "%s: linear weight codec %u is not supported by this model\n", c->tag, cf->linear_weight_codec); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	s->max_positions = cf->kv_pages_per_sequence * c->page_slots;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenHeadFn(void *m, SparkStageRunnerModelGeometry *g)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	g->tree_verify = QwenTreeVerify(c) ? 1u : 0u; g->graph_ignores_gather = 0u; g->head_prenormed = QwenIsHyper(c) ? 1u : 0u; g->sparse_context_threshold = QwenIsIndexer(c) ? c->index_budget : 0u;
	return CudaStageHeadRangesC(c->tag, &s->pack.pack, g, c->tied_head != 0u, QwenIsHyper(c));
}

static inline void QwenLinearTensors(const QwenHybridState *s, CudaStageTensors *t, const char *nm, const uint8_t **f, const void **sf, uint64_t r, uint64_t col)
{
	const uint32_t c = s->linear_codec;
	CudaStageTensorsAdd(t, nm, s->linear_kind, SparkWeightCodecPayloadBytes(c, r, col), (const void **)f, 0u);
	*sf = 0;
	if ( c != SPARK_WEIGHT_CODEC_BF16 ) CudaStageTensorsAddScaled(t, nm, ".scale", c == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "ue4m3_f32_global" : "f32", SparkWeightCodecScaleBytes(c, 1u, r, col), sf, 0u);
}

static inline void QwenExpertTensors(const QwenHybridConfig *c, CudaStageTensors *t, const char *nm, const uint8_t **f, const uint8_t **sf, uint64_t r, uint64_t col)
{
	const bool sc = LmWeightCodecScaleEncodingC(c->expert_codec) != LM_SCALE_ENCODING_NONE;
	CudaStageTensorsAdd(t, nm, sc ? "nvfp4_e2m1" : "bf16", SparkWeightCodecPayloadBytes(c->expert_codec, c->local_experts * r, col), (const void **)f, 0u);
	*sf = 0;
	if ( sc ) CudaStageTensorsAddScaled(t, nm, ".scale", "ue4m3_f32_global", SparkWeightCodecScaleBytes(c->expert_codec, c->local_experts, r, col), (const void **)sf, 0u);
}

static inline SparkStatus QwenGlobalTensorsFn(void *m, CudaStageTensors *t)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	if ( QwenIsHyper(c) )
	{
		const uint64_t rw = QwenResidual(c);
		CudaStageTensorsAdd(t, "final_hc_norm", "f32", rw * 4u, (const void **)&s->final_hc_norm, 0u);
		CudaStageTensorsAdd(t, "final_hc_down", "bf16", (uint64_t)c->hc_low_rank * rw * 2u, (const void **)&s->final_hc_down, 0u);
		CudaStageTensorsAdd(t, "final_hc_up", "bf16", rw * c->hc_low_rank * 2u, (const void **)&s->final_hc_up, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenLayerTensorsFn(void *m, uint32_t index, CudaStageTensors *t)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	QwenHybridLayer *l = &s->layers[index];
	const bool attn = QwenIsAttn(c, index), hyper = QwenIsHyper(c);
	const uint64_t rw = QwenResidual(c);
	if ( c->moe )
	{
		CudaStageTensorsAdd(t, "moe_router", "bf16", (uint64_t)c->experts * c->hidden * 2u, (const void **)&l->moe_router, 0u);
		QwenExpertTensors(c, t, "moe_w1", &l->moe_w1, &l->moe_w1_scale, c->moe_inter, c->hidden);
		QwenExpertTensors(c, t, "moe_w3", &l->moe_w3, &l->moe_w3_scale, c->moe_inter, c->hidden);
		QwenExpertTensors(c, t, "moe_w2", &l->moe_w2, &l->moe_w2_scale, c->hidden, c->moe_inter);
		CudaStageTensorsAdd(t, "moe_shared_gate_up", "bf16", (uint64_t)2u * c->shared_rows * c->hidden * 2u, (const void **)&l->moe_shared_gate_up, 0u);
		CudaStageTensorsAdd(t, "moe_shared_down", "bf16", (uint64_t)c->hidden * c->shared_rows * 2u, (const void **)&l->moe_shared_down, 0u);
		CudaStageTensorsAdd(t, "moe_shared_gate", "bf16", (uint64_t)c->hidden * 2u, (const void **)&l->moe_shared_gate, 0u);
	}
	else { QwenLinearTensors(s, t, "ffn_gate_up", &l->ffn_gate_up, &l->ffn_gate_up_scale, 2u * s->ffn_rows, c->hidden); QwenLinearTensors(s, t, "ffn_down", &l->ffn_down, &l->ffn_down_scale, c->hidden, s->ffn_rows); }
	if ( attn ) { QwenLinearTensors(s, t, "attn_qkv", &l->mix_weight, &l->mix_scale, QwenQkvWidth(c) / c->tp_degree, c->hidden); QwenLinearTensors(s, t, "attn_out", &l->out_weight, &l->out_scale, c->hidden, QwenQWidth(c) / c->tp_degree); }
	else { QwenLinearTensors(s, t, "gdn_qkvz", &l->mix_weight, &l->mix_scale, 2u * s->gdn_qk + 2u * s->gdn_v, c->hidden); QwenLinearTensors(s, t, "gdn_out", &l->out_weight, &l->out_scale, c->hidden, s->gdn_v); }
	if ( !hyper ) { CudaStageTensorsAdd(t, "input_norm", "f32", (uint64_t)c->hidden * 4u, (const void **)&l->input_norm, 0u); CudaStageTensorsAdd(t, "post_norm", "f32", (uint64_t)c->hidden * 4u, (const void **)&l->post_norm, 0u); }
	for ( uint32_t p = 0u; p < 2u && hyper; ++p )
	{
		const char *px = p == 0u ? "attn_hc_" : "mlp_hc_";
		char nm[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		snprintf(nm, sizeof(nm), "%snorm", px); CudaStageTensorsAdd(t, nm, "f32", rw * 4u, (const void **)&l->hc_norm[p], 0u);
		snprintf(nm, sizeof(nm), "%sdown", px); CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)c->hc_low_rank * rw * 2u, (const void **)&l->hc_down[p], 0u);
		snprintf(nm, sizeof(nm), "%sup", px); CudaStageTensorsAdd(t, nm, "bf16", rw * c->hc_low_rank * 2u, (const void **)&l->hc_up[p], 0u);
		snprintf(nm, sizeof(nm), "%sinject", px); CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)c->streams * rw * 2u, (const void **)&l->hc_inject[p], 0u);
	}
	if ( QwenIsPle(c) && index == c->ple_layer )
	{
		const uint64_t pc = QwenPleColumns(c);
		CudaStageTensorsAdd(t, "ple_key", "bf16", rw * c->hidden * 2u, (const void **)&s->ple_key_weight, 0u);
		CudaStageTensorsAdd(t, "ple_value", "bf16", (uint64_t)c->hidden * c->hidden * 2u, (const void **)&s->ple_value_weight, 0u);
		CudaStageTensorsAdd(t, "ple_norm_key", "f32", rw * 4u, (const void **)&s->ple_norm_key, 0u);
		CudaStageTensorsAdd(t, "ple_norm_query", "f32", rw * 4u, (const void **)&s->ple_norm_query, 0u);
		CudaStageTensorsAdd(t, "ple_norm_conv", "f32", rw * 4u, (const void **)&s->ple_norm_conv, 0u);
		CudaStageTensorsAdd(t, "ple_conv", "bf16", rw * c->ple_conv * 2u, (const void **)&s->ple_conv_weight, 0u);
		s->ple_table_scale = 0;
		CudaStageTensorsAdd(t, "ple_table", c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16 ? "bf16" : "fp8_e4m3", (uint64_t)s->ple_table_rows * c->ple_head_dim * (c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16 ? 2u : 1u), (const void **)&s->ple_table, 0u);
		if ( c->ple_table_codec != SPARK_WEIGHT_CODEC_BF16 ) CudaStageTensorsAdd(t, "ple_table_scale", "f32", 4u, (const void **)&s->ple_table_scale, 0u);
		CudaStageTensorsAdd(t, "ple_multipliers", "i64", (uint64_t)(c->ple_orders + 1u) * 8u, (const void **)&s->ple_multipliers, 0u);
		CudaStageTensorsAdd(t, "ple_vocab_sizes", "i64", pc * 8u, (const void **)&s->ple_vocab_sizes, 0u);
		CudaStageTensorsAdd(t, "ple_offsets", "i64", pc * 8u, (const void **)&s->ple_offsets, 0u);
	}
	if ( attn )
	{
		CudaStageTensorsAdd(t, "attn_q_norm", "f32", (uint64_t)c->head_dim * 4u, (const void **)&l->q_norm, 0u);
		CudaStageTensorsAdd(t, "attn_k_norm", "f32", (uint64_t)c->head_dim * 4u, (const void **)&l->k_norm, 0u);
		if ( QwenIsIndexer(c) )
		{
			CudaStageTensorsAdd(t, "attn_index_qk", "bf16", (uint64_t)QwenIndexWidth(c) * c->hidden * 2u, (const void **)&l->index_qk, 0u);
			CudaStageTensorsAdd(t, "attn_index_q_norm", "f32", (uint64_t)c->index_dim * 4u, (const void **)&l->index_q_norm, 0u);
			CudaStageTensorsAdd(t, "attn_index_k_norm", "f32", (uint64_t)c->index_dim * 4u, (const void **)&l->index_k_norm, 0u);
		}
	}
	else
	{
		CudaStageTensorsAdd(t, "gdn_ba", "bf16", (uint64_t)2u * s->gdn_heads * c->hidden * 2u, (const void **)&l->gdn_ba, 0u);
		CudaStageTensorsAdd(t, "gdn_conv", "bf16", (uint64_t)s->gdn_channels * QH_CONV * 2u, (const void **)&l->gdn_conv, 0u);
		CudaStageTensorsAdd(t, "gdn_norm", "bf16", (uint64_t)QH_VALUE_DIM * 2u, (const void **)&l->gdn_norm, 0u);
		CudaStageTensorsAdd(t, "gdn_a_log", "f32", (uint64_t)s->gdn_heads * 4u, (const void **)&l->gdn_a_log, 0u);
		CudaStageTensorsAdd(t, "gdn_dt_bias", "f32", (uint64_t)s->gdn_heads * 4u, (const void **)&l->gdn_dt_bias, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenArrangeFn(void *m)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	for ( uint32_t i = 0u, rec = 0u, att = 0u; i < c->layers; ++i )
		if ( QwenIsAttn(c, i) ) s->layers[i].kv_index = att++;
		else s->layers[i].recurrent_index = rec++;
	return SPARK_STATUS_OK;
}

static inline uint32_t QwenLaneReadyFn(const void *m) { const QwenHybridState *s = (const QwenHybridState *)m; return QwenBaseC(s)->lane_arena != 0 && s->dump == 0 ? 1u : 0u; }

static inline uint32_t QwenRecurrentPartsFn(const void *m, CudaStageRecurrent *p)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t n = 0u;
	p[n++] = (CudaStageRecurrent){ s->gdn_state, s->gdn_state_bytes, QwenGdnLayers(c) };
	p[n++] = (CudaStageRecurrent){ (uint8_t *)s->gdn_window, s->gdn_window_bytes, QwenGdnLayers(c) };
	if ( QwenIsPle(c) ) { p[n++] = (CudaStageRecurrent){ (uint8_t *)s->ple_window, s->ple_window_bytes, 1u }; p[n++] = (CudaStageRecurrent){ (uint8_t *)s->ple_history, QH_PLE_HISTORY * 4u, 1u }; }
	if ( QwenIsIndexer(c) ) p[n++] = (CudaStageRecurrent){ (uint8_t *)s->index_tail, (uint64_t)QwenIndexTail(c) * c->index_dim * 2u, QwenAttnLayers(c) };
	return n;
}

static inline uint32_t QwenReportFieldsFn(const void *m, CudaStageReportField *f)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	return CudaStageStandardReport(QwenBaseC(s), f, s->ffn_rows, s->expert_first);
}

static inline void QwenLaneSharedCopy(void *to, const void *from)
{
	QwenHybridState *d = (QwenHybridState *)to;
	const QwenHybridState *s = (const QwenHybridState *)from;
	d->gdn_state = s->gdn_state; d->gdn_window = s->gdn_window; d->ple_window = s->ple_window;
	d->ple_history = s->ple_history; d->index_tail = s->index_tail; d->pack.base.kv_error = s->pack.base.kv_error;
}

static inline SparkStatus QwenTapPlan(void *m, const SparkStageRunnerTapPlan *p)
{
	QwenHybridState *s = (QwenHybridState *)m;
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const QwenHybridConfig *c = QwenCfg(s);
	return CudaStageTapPlanApplyC(c->tag, QwenIsHyper(c) ? "layer outputs are the mean of the hyper-connection streams" : "a layer output is its residual after the feed-forward add", p, s->tap_output, c->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t QwenGraphKey(void *m, const SparkStageRunnerStep *step)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	if ( s->dump ) return 0u;
	if ( step->commit == 0u && step->last_rows_only == 0u && step->sequences == 1u && step->rows > 1u && step->rows <= c->verify_rows )
		return step->tree != 0u && !QwenTreeVerify(c) ? 0u : 2u;
	return 1u;
}

static inline SparkStatus QwenKeepRows(void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	SparkStatus st = SPARK_STATUS_OK;
	if ( !c->verify_rows || !kept || step->commit != 0u || !step->rows || step->rows > c->verify_rows || !step->sequences || step->sequences > base->slots || (QwenIsPle(c) && !step->token_ids) ||
		(step->tree && (!QwenTreeVerify(c) || step->sequences != 1u || !step->slots || !step->sequence_row_indices)) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t sb = QwenKvSlotBytes(c), kvw = QwenKvWidth(c), it = QwenIndexTail(c);
	for ( uint32_t i = 0u; i < c->layers && st == SPARK_STATUS_OK; ++i )
	{
		const QwenHybridLayer *l = &s->layers[i];
		const uint64_t rep = (uint64_t)l->recurrent_index * c->verify_rows;
		if ( QwenIsAttn(c, i) )
		{
			if ( QwenIsIndexer(c) )
			{
				if ( QwenSkl2_index_tail_128(step->sequences, 1u, 1u, 0u, 1u, stream, s->replay_index + (uint64_t)l->kv_index * c->verify_rows * c->index_dim, s->index_tail + (uint64_t)l->kv_index * base->slots * it * c->index_dim, step->positions, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, 1u, kept, c->index_dim, c->index_ratio) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				st = CudaStageLaunched();
			}
			else if ( step->tree )
			{
				CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
				if ( LmKvShardPathMoveLaunchC(s->kv_views[l->kv_index], step->sequence_of_row, step->sequence_row_indices, kept, step->slots, c->verify_rows, 2u * kvw, c->page_slots, c->page_slots * sb, sb, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
				st = CudaStageLaunched();
			}
		}
		else st = QwenGdnRecur(s, l, step, s->replay_qkv + rep * s->gdn_channels, s->replay_ba + rep * 2u * s->gdn_heads, kept, 1u, stream, 0u, 0);
	}
	if ( QwenIsPle(c) && st == SPARK_STATUS_OK ) st = QwenPleRecur(s, step, s->replay_ple, kept, 1u, stream);
	return st;
}

static inline void QwenInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const QwenHybridConfig *c)
{
	const uint32_t attn = QwenAttnLayers(c), sb = QwenKvSlotBytes(c), isb = QwenIndexSlotBytes(c), ips = QwenIndexPageSlots(c);
	memset(kv, 0, 2u * sizeof(kv[0]));
	kv[0].pool = 0u; kv[0].layers = attn; kv[0].page_slots = c->page_slots; kv[0].page_bytes = c->page_slots * sb; kv[0].slot_bytes = sb; kv[0].views_offset = offsetof(QwenHybridState, kv_views);
	kv[1].pool = 1u; kv[1].layers = attn; kv[1].page_slots = ips; kv[1].page_bytes = ips * isb; kv[1].slot_bytes = isb; kv[1].views_offset = offsetof(QwenHybridState, index_views);
	memset(spec, 0, sizeof(*spec));
	spec->tag = c->tag; spec->report_tag = c->report_tag; spec->cfg = c; spec->tp_degree = c->tp_degree; spec->hidden = c->hidden; spec->vocab = c->vocab;
	spec->layers = c->layers; spec->epsilon = QH_EPSILON; spec->pack_alignment = QH_PACK_ALIGNMENT;
	spec->has_lanes = c->tp_degree > 1u ? 1u : 0u; spec->has_pack = 1u; spec->state_bytes = (uint32_t)sizeof(QwenHybridState);
	spec->kv = kv; spec->kv_count = QwenIsIndexer(c) ? 2u : 1u;
	spec->prepare = QwenPrepareFn; spec->config = QwenConfigFn; spec->shape = QwenShapeFn; spec->plan = QwenPlan; spec->head = QwenHeadFn;
	spec->global_tensors = QwenGlobalTensorsFn; spec->layer_tensors = QwenLayerTensorsFn; spec->arrange = QwenArrangeFn; spec->release = QwenReleaseFn;
	spec->recurrent_parts = QwenRecurrentPartsFn; spec->report_fields = QwenReportFieldsFn;
	spec->lane_ready = QwenLaneReadyFn; spec->lane_shared_copy = QwenLaneSharedCopy;
}

#define QWEN_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN, CHUNK_ROWS_VAL, HAS_LANES_VAL, HAS_KEEP_VAL) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, PREFIX##Open, 2u, QwenInitSpec, CFG) \
	SPARK_GPU_STAGE_DEFINE_INTERFACE(INTERFACE_FN, TAG_STR, NAME_STR, "official", PREFIX##Open, QwenStep, QwenStepBegin, QwenStepLayer, \
		QwenStepEnd, QwenHybridFrame, .graph_key = QwenGraphKey, .lane = (HAS_LANES_VAL) ? SparkGpuStageLane : 0, \
		.keep_rows = (HAS_KEEP_VAL) ? QwenKeepRows : 0, .tap_plan = QwenTapPlan, .chunk_rows = (CHUNK_ROWS_VAL))
