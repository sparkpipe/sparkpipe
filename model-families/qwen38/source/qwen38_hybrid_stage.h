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
#include "inference/kernels/linear_attn.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/weight_codec.cuh"
#include "runtime/gemm.cuh"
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
	uint32_t streams, hc_low_rank, ple_layer, ple_orders, ple_heads_per_order, ple_head_dim;
	uint32_t ple_conv, ple_dilation, ple_eos;
	uint32_t index_heads, index_dim, index_budget, index_ratio;
	uint32_t expert_codec, ple_table_codec;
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
static inline uint32_t QwenKvSlotBytes(const QwenHybridConfig *c) { return 2u * QwenKvWidth(c) * (uint32_t)sizeof(uint16_t); }
static inline uint32_t QwenIndexPageSlots(const QwenHybridConfig *c) { return c->page_slots / c->index_ratio; }
static inline uint32_t QwenIndexSlotBytes(const QwenHybridConfig *c) { return QwenIsIndexer(c) ? c->index_dim * 2u : 16u; }

static inline uint32_t QwenHybridGatherParts(uint32_t ranks, uint32_t width, uint32_t limit)
{
	uint32_t parts = ranks == 1u ? 1u : (width + limit - 1u) / limit;
	while ( width % parts != 0u ) ++parts;
	return parts;
}

typedef struct QwenHybridLayer
{
	const uint8_t *mix_weight, *out_weight, *ffn_gate_up, *ffn_down;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	const float *mix_scale, *out_scale, *ffn_gate_up_scale, *ffn_down_scale;
	const float *gdn_a_log, *gdn_dt_bias, *q_norm, *k_norm, *input_norm, *post_norm;
	const float *hc_norm[2], *index_q_norm, *index_k_norm;
	const uint16_t *gdn_ba, *gdn_conv, *gdn_norm, *moe_router, *moe_shared_gate_up, *moe_shared_down, *moe_shared_gate;
	const uint16_t *hc_down[2], *hc_up[2], *hc_inject[2], *index_qk;
	uint32_t recurrent_index, kv_index;
} QwenHybridLayer;

typedef struct QwenHybridState
{
	CudaStagePackStateC pack;
	const char *linear_kind;
	uint32_t linear_bytes, ffn_rows, expert_first, gdn_heads, gdn_qk, gdn_v, gdn_channels, attn_rows, attn_width;
	uint64_t gdn_state_bytes, gdn_window_bytes, record_stride, tap_stride, ple_window_bytes;
	QwenHybridLayer layers[QH_MAX_LAYERS];
	FILE *dump;
	int16_t tap_output[QH_MAX_LAYERS];
	uint16_t *dump_rows, *tap_slab, *normed, *partial, *gate_up, *intermediate;
	uint16_t *qkv, *z, *ba, *gdn_qkvz, *value, *query_heads, *key_heads, *mixed;
	uint16_t *attn_local, *attn_gathered, *attn_query, *merged, *merged_gate;
	uint16_t *router_logits, *expert_gate, *expert_up, *expert_act, *expert_out, *shared_gate_up, *shared_act, *shared_out, *shared_logit;
	uint16_t *gdn_window, *replay_qkv, *replay_ba, *replay_ple, *replay_index, *residual, *hc_normed, *hc_low, *hc_up;
	uint16_t *ple_embed, *ple_key, *ple_query, *ple_value, *ple_gated, *ple_conv_in, *ple_conv_out, *ple_window;
	uint16_t *index_qk, *index_query, *index_key, *index_tail;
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
	uint64_t split_gqa_floats;
	uint64_t *index_candidates, *index_gathered;
	LmKvShardView index_views[QH_MAX_ATTN_LAYERS], kv_views[QH_MAX_ATTN_LAYERS];
} QwenHybridState;

typedef struct QwenPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[QH_PREFILL_MAX_SEQS], row_begin[QH_PREFILL_MAX_SEQS], row_len[QH_PREFILL_MAX_SEQS], old_ctx[QH_PREFILL_MAX_SEQS];
	uint32_t prior_off[QH_PREFILL_MAX_SEQS], peer_off[QH_PREFILL_MAX_SEQS], peer_keys[QH_PREFILL_MAX_SEQS];
} QwenPrefillSeqPlan;

typedef struct QwenBf16Part { const uint16_t *weight; uint16_t *output; uint32_t out_dim, first_block; } QwenBf16Part;

typedef struct QwenBf16MultiArgs
{
	QwenBf16Part part[3];
	uint32_t count, total_blocks;
	const uint16_t *activation;
	uint32_t rows, input_dim;
} QwenBf16MultiArgs;

#ifdef __cplusplus
#define QH_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QH_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
QH_STATIC_ASSERT(sizeof(QwenPrefillSeqPlan) == 1804u, "QwenPrefillSeqPlan matches skl2 blob[1804, 4]");
QH_STATIC_ASSERT(sizeof(QwenBf16MultiArgs) == 96u, "QwenBf16MultiArgs matches skl2 blob[96, 8]");
QH_STATIC_ASSERT(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");

typedef struct QwenHybridFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; } QwenHybridFrame;

static inline CudaStageState *QwenBase(QwenHybridState *s) { return &s->pack.base; }
static inline const CudaStageState *QwenBaseC(const QwenHybridState *s) { return &s->pack.base; }
static inline const QwenHybridConfig *QwenCfg(const QwenHybridState *s) { return (const QwenHybridConfig *)s->pack.base.spec->cfg; }

static inline SparkGpuError QwenGdnScalarChunkLaunch(uint32_t value_dim, uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count, const uint32_t *positions, const uint16_t *query_qk, const uint16_t *key_qk,
	const uint16_t *value_bf16, const uint16_t *ba_bf16, const float *a_log, const float *dt_bias, uint16_t *output_bf16,
	uint32_t qk_heads, uint32_t heads, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, SparkGpuStream stream)
{
	if ( sequences == 0u || heads == 0u ) return SPARK_GPU_ERROR_INVALID_VALUE;
	SparkGpuError err = SPARK_GPU_SUCCESS;
	if ( positions != 0 )
		err = QwenSkl2_qwen_gdn_exact_edge_pre_128_128_pdl(sequences, heads, value_dim / LM_WARP_LANES, 0u, 1u, stream,
			state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, positions, query_qk, key_qk,
			value_bf16, ba_bf16, a_log, dt_bias, output_bf16, qk_heads, heads, sequences, commit, sequence_row_indices);
	if ( err == SPARK_GPU_SUCCESS )
		err = QwenSkl2_qwen_gdn_scalar_chunk_128_128_128_pdl(sequences, heads, 1u, 62464u, 1u, stream,
			state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, positions, query_qk, key_qk, value_bf16,
			ba_bf16, a_log, dt_bias, output_bf16, qk_heads, heads, sequences, commit, sequence_row_indices);
	if ( err == SPARK_GPU_SUCCESS && positions != 0 )
		err = QwenSkl2_qwen_gdn_exact_edge_post_128_128_pdl(sequences, heads, value_dim / LM_WARP_LANES, 0u, 1u, stream,
			state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, positions, query_qk, key_qk,
			value_bf16, ba_bf16, a_log, dt_bias, output_bf16, qk_heads, heads, sequences, commit, sequence_row_indices);
	return err;
}

static inline int32_t QwenLaunchExactBf16Multi(QwenBf16MultiArgs args, SparkGpuStream stream)
{
	const uint32_t rows = args.rows, tile_n = rows <= 8u ? 16u : (rows <= 16u ? 8u : 4u);
	uint32_t blk = 0u;
	for ( uint32_t i = 0u; i < args.count; ++i )
	{
		args.part[i].first_block = blk;
		blk += (args.part[i].out_dim + tile_n - 1u) / tile_n;
	}
	args.total_blocks = blk;
	const uint32_t kid = rows <= 4u ? (uint32_t)QWENSKL2_qwen_exact_bf16_multi_w1x4_r4_n4 :
		rows <= 8u ? (uint32_t)QWENSKL2_qwen_exact_bf16_multi_w2x4_r4_n4 :
		rows <= 16u ? (uint32_t)QWENSKL2_qwen_exact_bf16_multi_w4x2_r4_n4 : (uint32_t)QWENSKL2_qwen_exact_bf16_multi_w4x2_r8_n2;
	const SparkGpuArg a[1] = { SparkGpuArgBuf(&args, 96u, 8u) };
	return QwenSkl2LaunchArgs(kid, blk, rows <= 16u ? 1u : (rows + 31u) / 32u, 1u, rows <= 4u ? 128u : 256u, 1u, 0u, stream, a, 1u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenLaunchBf16MultiOrSkinny(const QwenBf16Part *parts, uint32_t count, const uint16_t *activation,
	uint32_t rows, uint32_t input_dim, uint32_t exact, SparkGpuStream stream)
{
	if ( rows >= 2u && rows <= 32u && input_dim >= 256u && (input_dim & 7u) == 0u )
	{
		QwenBf16MultiArgs args;
		memset(&args, 0, sizeof(args));
		for ( uint32_t i = 0u; i < count; ++i ) args.part[i] = parts[i];
		args.count = count; args.activation = activation; args.rows = rows; args.input_dim = input_dim;
		return QwenLaunchExactBf16Multi(args, stream);
	}
	LmSkinnyDenseTarget targets[4];
	for ( uint32_t i = 0u; i < count; ++i )
		targets[i] = (LmSkinnyDenseTarget){ parts[i].weight, parts[i].output, (float *)0, parts[i].out_dim, parts[i].out_dim, 0u, LmScaleTensorNone() };
	return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, activation, rows, input_dim, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

static inline int32_t QwenLaunchBf16Mma(const uint16_t *weight, const uint16_t *source, uint16_t *destination,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	const SparkGpuArg a[6] = { SparkGpuArgP(weight), SparkGpuArgP(source), SparkGpuArgP(destination),
		SparkGpuArgU32(rows), SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension) };
	if ( output_dimension < 512u && (input_dimension % 256u) == 0u )
	{
		const bool wide = rows > 16u && (output_dimension >= 16u || rows >= 1024u);
		const uint32_t kid = wide ? (uint32_t)QWENSKL2_qwen_bf16_smalln_mma_wide_32 : (uint32_t)QWENSKL2_qwen_bf16_smalln_mma_16;
		const uint32_t tm = wide ? 32u : 16u, blocks = ((rows + tm - 1u) / tm) * ((output_dimension + 15u) / 16u);
		return QwenSkl2LaunchArgs(kid, blocks, 1u, 1u, 128u, 1u, wide ? 49152u : 0u, stream, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( output_dimension < 512u || rows > 128u || (rows > 16u && (output_dimension >= 8192u || rows >= 32u)) ) return LM_LAUNCH_ERR_SHAPE;
	const uint32_t tm = rows <= 16u ? 16u : (rows <= 32u ? 32u : (rows <= 64u ? 64u : 128u));
	const uint32_t kid = rows <= 16u ? (uint32_t)QWENSKL2_qwen_bf16_dense_mma_16x64 :
		rows <= 32u ? (uint32_t)QWENSKL2_qwen_bf16_dense_mma_32x64 :
		rows <= 64u ? (uint32_t)QWENSKL2_qwen_bf16_dense_mma_64x64 : (uint32_t)QWENSKL2_qwen_bf16_dense_mma_128x64;
	const uint32_t blocks = ((rows + tm - 1u) / tm) * ((output_dimension + 63u) / 64u);
	return QwenSkl2LaunchArgs(kid, blocks, 1u, 1u, rows <= 16u ? 128u : 256u, 1u, 0u, stream, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenLaunchSharedGateUpSwigluTile(uint32_t tile_m, const uint16_t *weight, const uint16_t *source, uint16_t *destination,
	uint32_t rows, uint32_t input_dimension, uint32_t shared_rows, SparkGpuStream stream)
{
	const uint32_t smem = 4u * 2u * (tile_m + 32u) * 128u, blocks = ((rows + tile_m - 1u) / tile_m) * ((shared_rows + 15u) / 16u);
	const uint32_t kid = tile_m == 32u ? (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_32 : (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_16;
	const SparkGpuArg a[6] = { SparkGpuArgP(weight), SparkGpuArgP(source), SparkGpuArgP(destination),
		SparkGpuArgU32(rows), SparkGpuArgU32(input_dimension), SparkGpuArgU32(shared_rows) };
	return QwenSkl2LaunchArgs(kid, blocks, 1u, 1u, 128u, 1u, smem, stream, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenLaunchFusedGateUpSwiglu(const uint16_t *weight, const uint16_t *source, uint16_t *destination,
	uint32_t rows, uint32_t input_dimension, uint32_t ffn_rows, uint32_t exact, bool force_stream, SparkGpuStream stream)
{
	const bool use_mma = (force_stream || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE)) && (input_dimension % 64u) == 0u;
	const SparkGpuArg a[6] = { SparkGpuArgP(weight), SparkGpuArgP(source), SparkGpuArgP(destination),
		SparkGpuArgU32(rows), SparkGpuArgU32(input_dimension), SparkGpuArgU32(ffn_rows) };
	if ( use_mma )
	{
		const uint32_t tm = rows <= 16u ? 16u : (rows <= 32u ? 32u : (rows <= 64u ? 64u : 128u));
		const uint32_t tn = rows > 32u && rows <= 64u ? 32u : 64u;
		const uint32_t kid = rows <= 16u ? (uint32_t)QWENSKL2_qwen_bf16_fused_swiglu_mma_16x64 :
			rows <= 32u ? (uint32_t)QWENSKL2_qwen_bf16_fused_swiglu_mma_32x64 :
			rows <= 64u ? (uint32_t)QWENSKL2_qwen_bf16_fused_swiglu_mma_64x32 : (uint32_t)QWENSKL2_qwen_bf16_fused_swiglu_mma_128x64;
		return QwenSkl2LaunchArgs(kid, ((rows + tm - 1u) / tm) * ((ffn_rows + tn - 1u) / tn), 1u, 1u, rows <= 16u ? 128u : 256u, 1u,
			rows > 64u ? 3u * (128u + 128u) * 128u : 0u, stream, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( rows == 1u || rows > 32u ) return LM_LAUNCH_ERR_SHAPE;
	const uint32_t tn = rows <= 8u ? 16u : (rows <= 16u ? 8u : 4u);
	const uint32_t kid = rows <= 4u ? (uint32_t)QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w1x4_r4_n4 :
		rows <= 8u ? (uint32_t)QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w2x4_r4_n4 :
		rows <= 16u ? (uint32_t)QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w4x2_r4_n4 : (uint32_t)QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w4x2_r8_n2;
	return QwenSkl2LaunchArgs(kid, (ffn_rows + tn - 1u) / tn, 1u, 1u, rows <= 4u ? 128u : 256u, 1u, 0u, stream, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenProject(LmWeightFormat fmt, const void *weight, const float *scale_rows, const uint16_t *source, uint16_t *destination,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, uint32_t multiprocessors, SparkGpuStream stream, bool force_stream)
{
	if ( fmt == LM_FMT_BF16 )
	{
		const bool use_mma = force_stream || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE);
		if ( use_mma && (input_dimension % 64u) == 0u && (output_dimension & 1u) == 0u )
		{
			const int32_t status = QwenLaunchBf16Mma((const uint16_t *)weight, source, destination, rows, input_dimension, output_dimension, stream);
			if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
		}
		else if ( !use_mma && rows >= 2u && rows <= 32u && input_dimension >= 256u && (input_dimension & 7u) == 0u && output_dimension > 384u )
		{
			QwenBf16MultiArgs args;
			memset(&args, 0, sizeof(args));
			args.part[0] = (QwenBf16Part){ (const uint16_t *)weight, destination, output_dimension, 0u };
			args.count = 1u; args.activation = source; args.rows = rows; args.input_dim = input_dimension;
			return QwenLaunchExactBf16Multi(args, stream);
		}
	}
	const LmScaleTensor scale = scale_rows != 0 ?
		LmScaleTensorBuild(scale_rows, LM_SCALE_ENCODING_F32, 1u, output_dimension, input_dimension, 1u, QH_SCALE_K) : LmScaleTensorNone();
	if ( force_stream )
	{
		const int32_t status = LmStreamGemmDenseC(fmt, weight, scale, source, destination, (float *)0, rows, input_dimension, output_dimension, 0u, 0u, multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
	}
	return LmDenseRowsC(fmt, weight, scale, source, destination, (float *)0, rows, input_dimension, output_dimension, exact, multiprocessors, stream);
}

static inline int32_t QwenLinear(const QwenHybridState *state, const uint8_t *weight, const float *scale_rows, const uint16_t *source,
	uint16_t *destination, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t exact, uint32_t multiprocessors,
	SparkGpuStream stream, bool force_stream)
{
	return state->linear_bytes == 1u ?
		QwenProject(LM_FMT_FP8, weight, scale_rows, source, destination, rows, input_dimension, output_dimension, exact, multiprocessors, stream, force_stream) :
		QwenProject(LM_FMT_BF16, weight, (const float *)0, source, destination, rows, input_dimension, output_dimension, exact, multiprocessors, stream, force_stream);
}

static inline uint32_t QwenExact(const SparkStageRunnerStep *step) { return step->commit == 0u && step->sequences < QH_VERIFY_INVARIANT_SEQS ? 1u : 0u; }

static inline SparkStatus QwenGdnRecur(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, const uint16_t *qkv,
	const uint16_t *ba, const uint32_t *kept, uint32_t commit, SparkGpuStream stream, uint32_t qkv_stride, uint16_t *replay_qkv_out)
{
	const CudaStageState *base = QwenBaseC(state);
	const uint32_t rows = step->rows, sequences = step->sequences, heads = state->gdn_heads;
	const uint32_t tree = step->tree != 0u && commit == 0u ? 1u : 0u;
	uint8_t *state_pool = state->gdn_state + (uint64_t)layer->recurrent_index * base->slots * state->gdn_state_bytes;
	uint16_t *window = state->gdn_window + (uint64_t)layer->recurrent_index * base->slots * (state->gdn_window_bytes / sizeof(uint16_t));
	if ( tree == 0u && commit != 0u && kept == 0 && CudaStagePrefillWave(step) )
	{
		const uint32_t input_stride = qkv_stride != 0u ? qkv_stride : state->gdn_channels;
		const uint32_t max_row_tiles = (rows + LM_CAUSAL_CONV_TILE_ROWS - 1u) / LM_CAUSAL_CONV_TILE_ROWS;
		const uint32_t ch_tiles = (state->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
		if ( QwenSkl2_qwen_gdn_conv_prefill_2d_4_128_pdl(sequences, ch_tiles, max_row_tiles, 0u, 1u, stream,
			window, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, state->query_heads, state->key_heads,
			state->value, state->gdn_qk, state->gdn_v, input_stride, sequences, max_row_tiles == 1u ? 1u : 0u, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( max_row_tiles > 1u && QwenSkl2_qwen_gdn_conv_window_commit_4_pdl(sequences, (state->gdn_channels + QH_THREADS - 1u) / QH_THREADS, 1u, 0u, 1u, stream,
			window, step->recurrent_index, step->sequence_row_begin, kept, qkv, state->gdn_channels, input_stride, sequences, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ||
			QwenGdnScalarChunkLaunch(QH_VALUE_DIM, state_pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept,
				step->positions, state->query_heads, state->key_heads, state->value, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->mixed,
				state->gdn_qk / QH_KEY_DIM, heads, sequences, commit, step->sequence_row_indices, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	if ( tree == 0u )
	{
		const uint32_t input_stride = qkv_stride != 0u ? qkv_stride : state->gdn_channels;
		const uint32_t gate_blocks = (heads + (QH_THREADS / LM_WARP_LANES) - 1u) / (QH_THREADS / LM_WARP_LANES);
		if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * sequences )
		{
			const uint32_t conv_blocks = (state->gdn_channels + QH_THREADS - 1u) / QH_THREADS;
			if ( QwenSkl2_qwen_gdn_conv_split_serial_4_128_pdl(sequences, conv_blocks + gate_blocks, 1u, 0u, 1u, stream,
				window, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, ba, layer->gdn_a_log, layer->gdn_dt_bias,
				state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, replay_qkv_out,
				state->gdn_qk, state->gdn_v, heads, input_stride, conv_blocks, sequences, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( QwenSkl2_gdn_conv_split_tiled_4_128_pdl(sequences, (state->gdn_channels + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS, 1u, 0u, 1u, stream,
				window, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv, state->query_heads, state->key_heads, state->value,
				replay_qkv_out, state->gdn_qk, state->gdn_v, heads, input_stride, sequences, commit, step->sequence_row_indices) != SPARK_GPU_SUCCESS ||
			QwenSkl2_qwen_gdn_gate_only_128_pdl(gate_blocks, rows, 1u, 0u, 1u, stream,
				ba, layer->gdn_a_log, layer->gdn_dt_bias, state->retention, state->write_gate, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( LmCausalConvLaunchC(QH_CONV, LM_CONV_SWISH, 0u, 1u, window, step->recurrent_index, step->sequence_row_begin, kept, qkv, layer->gdn_conv,
			state->qkv, state->gdn_channels, sequences, commit, step->sequence_row_indices, rows, stream, step->parent_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( QwenSkl2_qwen_gdn_split_expand_gate_256_128_pdl(rows, 1u, 1u, 0u, 1u, stream,
			state->qkv, ba, layer->gdn_a_log, layer->gdn_dt_bias, state->query_heads, state->key_heads, state->value,
			state->retention, state->write_gate, state->gdn_qk, state->gdn_v, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( commit != 0u && kept == 0 && CudaStagePrefillWave(step) )
	{
		if ( LmDeltaRuleChunkLaunchC(QH_VALUE_DIM, state_pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept,
			state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, state->mixed,
			heads, 1u, sequences, commit, step->sequence_row_indices, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( LmDeltaRuleLaunchC(QH_VALUE_DIM, rows, state_pool, (uint32_t)state->gdn_state_bytes, step->recurrent_index, step->sequence_row_begin, kept,
			state->query_heads, state->key_heads, state->value, state->retention, state->write_gate, state->mixed,
			heads, 1u, sequences, commit, step->sequence_row_indices, stream,
			tree != 0u ? step->state_loads : (const uint32_t *)0, tree != 0u ? step->state_saves : (const uint32_t *)0,
			tree != 0u ? state->gdn_snapshots : (float *)0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenGdn(QwenHybridState *state, const QwenHybridFrame *frame, const QwenHybridLayer *layer)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, heads = state->gdn_heads, exact = QwenExact(step), sms = step->multiprocessors;
	const uint64_t replay = (uint64_t)layer->recurrent_index * c->verify_rows;
	const uint32_t qkvz_width = state->gdn_channels + state->gdn_v;
	const bool prefill_wave = CudaStagePrefillWave(step);
	const bool fused_qkvz = (prefill_wave || rows > LM_SKINNY_ROWS_WIDE) && exact == 0u && step->tree == 0u;
	SparkStatus status;
	if ( !prefill_wave && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		if ( state->linear_bytes == 2u )
		{
			const QwenBf16Part parts[3] = {
				{ (const uint16_t *)layer->mix_weight, state->qkv, state->gdn_channels, 0u },
				{ (const uint16_t *)(layer->mix_weight + (uint64_t)state->gdn_channels * c->hidden * 2u), state->z, state->gdn_v, 0u },
				{ layer->gdn_ba, state->ba, 2u * heads, 0u }
			};
			if ( QwenLaunchBf16MultiOrSkinny(parts, 3u, state->normed, rows, c->hidden, exact, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const LmScaleTensor s0 = LmScaleTensorBuild(layer->mix_scale, LM_SCALE_ENCODING_F32, 1u, state->gdn_channels, c->hidden, 1u, QH_SCALE_K);
			const LmScaleTensor s1 = LmScaleTensorBuild(layer->mix_scale + (uint64_t)state->gdn_channels * (c->hidden / QH_SCALE_K),
				LM_SCALE_ENCODING_F32, 1u, state->gdn_v, c->hidden, 1u, QH_SCALE_K);
			const LmSkinnyDenseTarget targets[2] = {
				{ layer->mix_weight, state->qkv, (float *)0, state->gdn_channels, state->gdn_channels, 0u, s0 },
				{ layer->mix_weight + (uint64_t)state->gdn_channels * c->hidden, state->z, (float *)0, state->gdn_v, state->gdn_v, 0u, s1 }
			};
			if ( LmSkinnyDenseMultiC(LM_FMT_FP8, targets, 2u, state->normed, rows, c->hidden, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK ||
				QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, state->ba, rows, c->hidden, 2u * heads, exact, sms, stream, false) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else if ( fused_qkvz )
	{
		if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, state->gdn_qkvz, rows, c->hidden, qkvz_width, 0u, sms, stream, prefill_wave) != LM_LAUNCH_OK ||
			QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, state->ba, rows, c->hidden, 2u * heads, 0u, sms, stream, prefill_wave) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, state->qkv, rows, c->hidden, state->gdn_channels, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK ||
			QwenLinear(state, layer->mix_weight + (uint64_t)state->gdn_channels * c->hidden * state->linear_bytes,
				layer->mix_scale == 0 ? (const float *)0 : layer->mix_scale + (uint64_t)state->gdn_channels * (c->hidden / QH_SCALE_K),
				state->normed, state->z, rows, c->hidden, state->gdn_v, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK ||
			QwenProject(LM_FMT_BF16, layer->gdn_ba, 0, state->normed, state->ba, rows, c->hidden, 2u * heads, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->commit == 0u )
	{
		const uint64_t ba_width = (uint64_t)heads + heads;
		if ( !fused_qkvz && SparkGpuMemcpyAsync(state->replay_qkv + replay * state->gdn_channels, state->qkv, (uint64_t)rows * state->gdn_channels * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if ( SparkGpuMemcpyAsync(state->replay_ba + replay * ba_width, state->ba, (uint64_t)rows * ba_width * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	status = QwenGdnRecur(state, layer, step, fused_qkvz ? state->gdn_qkvz : (step->tree != 0u ? state->replay_qkv + replay * state->gdn_channels : state->qkv),
		state->ba, (const uint32_t *)0, step->commit, stream, fused_qkvz ? qkvz_width : 0u,
		fused_qkvz && step->commit == 0u ? state->replay_qkv + replay * state->gdn_channels : (uint16_t *)0);
	CudaStageRowState(base, layer->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t g_id = c->gdn_sigmoid_gate != 0u ? (uint32_t)QWENSKL2_head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16 : (uint32_t)QWENSKL2_head_rmsnorm_silu_gate_pdl_exact_128_bf16;
	const SparkGpuArg ga[8] = { SparkGpuArgP(state->mixed), SparkGpuArgP(fused_qkvz ? state->gdn_qkvz : state->z), SparkGpuArgP(layer->gdn_norm),
		SparkGpuArgP(state->mixed), SparkGpuArgU32(rows), SparkGpuArgU32(heads), SparkGpuArgU32(fused_qkvz ? qkvz_width : state->gdn_v), SparkGpuArgU32(fused_qkvz ? state->gdn_channels : 0u) };
	if ( QwenSkl2LaunchArgs(g_id, (heads + 7u) >> 3u, rows, 1u, QH_THREADS, 1u, 0u, stream, ga, 8u) != SPARK_GPU_SUCCESS ||
		QwenLinear(state, layer->out_weight, layer->out_scale, state->mixed, state->partial, rows, state->gdn_v, c->hidden, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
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
	const bool fast_skip = c->index_dim <= 256u && (c->index_dim & 7u) == 0u && c->index_heads + 1u <= QH_THREADS / LM_WARP_LANES &&
		c->rope_dim == 64u && (c->hidden % 64u) == 0u && (q_dim % 64u) == 0u;
	const float index_rope_step = -2.0f * log2f(c->rope_theta) / (float)c->rope_dim;
	const uint32_t qprep_id = c->index_heads <= 4u ? (uint32_t)QWENSKL2_index_q_prep_qonly_128 : (uint32_t)QWENSKL2_index_q_prep_qonly_256;
	const uint32_t qprep_blk = c->index_heads <= 4u ? 128u : QH_THREADS;
	const SparkGpuArg qa[15] = { SparkGpuArgP(state->index_qk), SparkGpuArgP(layer->index_q_norm), SparkGpuArgP(step->positions),
		SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length), SparkGpuArgP(state->index_query), SparkGpuArgP(state->index_key),
		SparkGpuArgU32(rows), SparkGpuArgU32(c->index_heads), SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->rope_dim),
		SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks), SparkGpuArgF32(index_rope_step), SparkGpuArgF32(QH_EPSILON) };
	if ( fast_skip )
	{
		if ( host_dense )
		{
			if ( QwenProject(LM_FMT_BF16, layer->index_qk + (uint64_t)q_dim * c->hidden, 0, state->normed, state->index_key, rows, c->hidden, c->index_dim, exact, sms, stream, force_stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( !force_stream && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
		{
			if ( QwenSkl2_index_qk_exact_skip_128((QwenIndexWidth(c) + 7u) >> 3u, (rows + 7u) >> 3u, 1u, 0u, 1u, stream,
					layer->index_qk, state->normed, state->index_qk, state->index_key, step->sequence_of_row, step->context_length, step->positions,
					rows, c->hidden, q_dim, c->index_dim, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(qprep_id, rows, 1u, 1u, qprep_blk, 1u, 0u, stream, qa, 15u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( QwenProject(LM_FMT_BF16, layer->index_qk + (uint64_t)q_dim * c->hidden, 0, state->normed, state->index_key, rows, c->hidden, c->index_dim, exact, sms, stream, force_stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			const uint32_t mma_id = rows > 32u ? (uint32_t)QWENSKL2_index_q_mma_skip_64x64 : (uint32_t)QWENSKL2_index_q_mma_skip_32x64;
			const uint32_t gy = rows > 32u ? (rows + 63u) / 64u : (rows + 31u) / 32u;
			const SparkGpuArg ma[11] = { SparkGpuArgP(layer->index_qk), SparkGpuArgP(state->normed), SparkGpuArgP(state->index_qk),
				SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions),
				SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden), SparkGpuArgU32(q_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks) };
			if ( QwenSkl2LaunchArgs(mma_id, q_dim / 64u, gy, 1u, QH_THREADS, 1u, 0u, stream, ma, 11u) != SPARK_GPU_SUCCESS ||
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
			if ( QwenSkl2LaunchArgs((uint32_t)QWENSKL2_index_q_prep_256, rows, 1u, 1u, QH_THREADS, 1u, 0u, stream, qa, 15u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			(void)LmSplit2RowsLaunch(state->index_qk, state->index_query, state->index_key, rows, q_dim, c->index_dim, stream);
			(void)NormSkl2_head_rmsnorm_f32_pdl_bf16(c->index_heads, rows, 1u, 0u, 1u, stream,
				state->index_query, layer->index_q_norm, state->index_query, rows, c->index_heads, c->index_dim, QH_EPSILON, 1.0f);
			(void)LmRopePerHeadLaunchC(LM_ROPE_HALF_SPLIT, LM_ROPE_FP32, state->index_query, step->positions, c->index_heads, c->index_dim, c->rope_dim, c->rope_theta, (const float *)0, 1.0f, 0u, rows, stream);
		}
	}
	if ( step->commit == 0u && SparkGpuMemcpyAsync(state->replay_index + (uint64_t)layer->kv_index * c->verify_rows * c->index_dim, state->index_key,
		(uint64_t)rows * c->index_dim * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	const uint32_t bstore_id = c->index_dim == 64u ? (uint32_t)QWENSKL2_index_block_store_64 : (uint32_t)QWENSKL2_index_block_store_128;
	const SparkGpuArg ba[17] = { SparkGpuArgP(state->index_key), SparkGpuArgP(tail), SparkGpuArgP(layer->index_k_norm),
		SparkGpuArgBuf(&state->index_views[layer->kv_index], 56u, 8u), SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->positions),
		SparkGpuArgP(state->row_lane), SparkGpuArgP(state->row_ordinal), SparkGpuArgP(step->sequence_row_begin), SparkGpuArgP(step->sequence_row_indices),
		SparkGpuArgP(step->recurrent_index), SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_ps),
		SparkGpuArgU32(c->rope_dim), SparkGpuArgF32(index_rope_step), SparkGpuArgF32(QH_EPSILON) };
	if ( QwenSkl2LaunchArgs(bstore_id, rows, 1u, 1u, c->index_dim, 1u, 0u, stream, ba, 17u) != SPARK_GPU_SUCCESS ||
		QwenSkl2_index_tail_128(step->sequences, 1u, 1u, 0u, 1u, stream, state->index_key, tail, step->positions,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, step->commit, (const uint32_t *)0, c->index_dim, c->index_ratio) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenIndexSelect(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, bool prefill_unified, bool host_dense)
{
	if ( host_dense ) return SPARK_STATUS_OK;
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const uint32_t rows = step->rows, degree = base->tp_degree, idx_blocks = QwenIndexBlocks(c), idx_ps = QwenIndexPageSlots(c);
	const LmKvShardView *view = &state->index_views[layer->kv_index];
	SparkStatus status;
	const uint32_t total_ctx = prefill_unified ? step->gather_context : 0u, total_blocks = total_ctx / c->index_ratio;
	const uint32_t max_local = total_blocks > idx_blocks ? SparkKvShardGatherKeys(view->shard, total_blocks) : 0u;
	const uint64_t cand_cap_bytes = (uint64_t)base->max_rows * idx_blocks * sizeof(uint64_t);
	const uint64_t gath_cap_bytes = (uint64_t)degree * cand_cap_bytes;
	const uint64_t pack_bytes = (uint64_t)max_local * c->index_dim * sizeof(uint16_t);
	const uint64_t keys_bytes = ((uint64_t)degree * pack_bytes + 63u) & ~(uint64_t)63u;
	const uint64_t score_floats = gath_cap_bytes > keys_bytes ? (gath_cap_bytes - keys_bytes) / sizeof(float) : 0u;
	if ( prefill_unified && total_blocks > idx_blocks && max_local != 0u && max_local <= base->max_rows &&
		pack_bytes <= cand_cap_bytes && score_floats >= total_blocks && c->index_dim <= c->hidden && ((c->index_heads * c->index_dim) & 7u) == 0u )
	{
		uint16_t *pack_buf = (uint16_t *)state->index_candidates, *keys_buf = (uint16_t *)state->index_gathered;
		float *scores_buf = (float *)((uint8_t *)state->index_gathered + keys_bytes);
		const uint32_t chunk_cap = (uint32_t)(score_floats / total_blocks), chunk_rows = chunk_cap < rows ? chunk_cap : rows;
		const float scale = 1.0f / sqrtf((float)c->index_dim);
		const uint32_t gscore_id = c->index_heads == 4u ? (uint32_t)QWENSKL2_index_gathered_score_h4_256 : (uint32_t)QWENSKL2_index_gathered_score_gen_256;
		if ( QwenSkl2_index_pack_local_keys_256(max_local, 1u, 1u, 0u, 1u, stream, view, step->sequence_of_row, total_blocks, max_local,
				degree > 1u ? pack_buf : keys_buf, c->index_dim, idx_ps) != SPARK_GPU_SUCCESS || CudaStageLaunched() != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( degree > 1u )
		{
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, max_local, c->index_dim, pack_buf, keys_buf);
			if ( status != SPARK_STATUS_OK ) return status;
		}
		for ( uint32_t first = 0u; first < rows; first += chunk_rows )
		{
			const uint32_t count = rows - first < chunk_rows ? rows - first : chunk_rows;
			const SparkGpuArg ga[14] = { SparkGpuArgP(keys_buf), SparkGpuArgU32(max_local), SparkGpuArgU32(degree), SparkGpuArgP(state->index_query),
				SparkGpuArgP(step->positions), SparkGpuArgU32(first), SparkGpuArgU32(count), SparkGpuArgU32(total_blocks), SparkGpuArgP(scores_buf),
				SparkGpuArgF32(scale), SparkGpuArgU32(c->index_heads), SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks) };
			if ( QwenSkl2LaunchArgs(gscore_id, (total_blocks + QH_THREADS - 1u) / QH_THREADS, count, 1u, QH_THREADS, 1u, 0u, stream, ga, 14u) != SPARK_GPU_SUCCESS ||
				QwenSkl2_index_local_mask_from_scores_256(count, 1u, 1u, 0u, 1u, stream, scores_buf, total_blocks, step->positions, first, count,
					state->index_mask, state->index_mask_words, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return CudaStageLaunched();
	}
	const uint32_t score_id = c->index_heads == 4u ? (uint32_t)QWENSKL2_index_score_sharded_h4_256 : (uint32_t)QWENSKL2_index_score_sharded_gen_256;
	const SparkGpuArg sa[15] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->index_query), SparkGpuArgP(step->sequence_of_row),
		SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions), SparkGpuArgP(state->index_scores), SparkGpuArgP(state->index_candidates),
		SparkGpuArgU32(state->index_local_stride), SparkGpuArgF32(1.0f / sqrtf((float)c->index_dim)), SparkGpuArgU32(c->index_heads),
		SparkGpuArgU32(c->index_dim), SparkGpuArgU32(c->index_ratio), SparkGpuArgU32(idx_blocks), SparkGpuArgU32(idx_ps), SparkGpuArgU32(0u) };
	if ( QwenSkl2LaunchArgs(score_id, (state->index_local_stride + QH_THREADS - 1u) / QH_THREADS, rows, 1u, QH_THREADS, 1u, 0u, stream, sa, 14u) != SPARK_GPU_SUCCESS ||
		QwenSkl2_index_local_topk_pack_256(rows, 1u, 1u, 0u, 1u, stream, view->shard.degree, view->shard.rank, view->shard.grain,
			state->index_scores, state->index_local_stride, step->sequence_of_row, step->context_length, step->positions,
			state->index_local_selected, state->index_candidates, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS || CudaStageLaunched() != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, idx_blocks * (uint32_t)(sizeof(uint64_t) / sizeof(uint16_t)), state->index_candidates, state->index_gathered);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( QwenSkl2_index_gathered_select_mask_256(rows, 1u, 1u, 0u, 1u, stream, state->index_gathered, (uint32_t)((uint64_t)rows * idx_blocks),
		base->tp_degree, step->sequence_of_row, step->context_length, step->positions, state->index_mask, state->index_mask_words, c->index_ratio, idx_blocks) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

typedef struct QwenScanCtx
{
	QwenPrefillSeqPlan *plan;
	uint32_t grain, degree, max_seq_rows, max_seq_prior, max_seq_peer, max_seq_total_ctx;
} QwenScanCtx;

static inline void QwenScanRun(void *ctx_void, uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
{
	QwenScanCtx *ctx = (QwenScanCtx *)ctx_void;
	QwenPrefillSeqPlan *p = ctx->plan;
	const uint32_t total_ctx = old_ctx + len, b1 = (old_ctx + ctx->grain - 1u) / ctx->grain;
	const uint32_t peer_keys = old_ctx != 0u ? (((b1 + ctx->degree - 1u) / ctx->degree) * ctx->grain) : 0u;
	p->seq_id[s] = seq_id; p->row_begin[s] = r0; p->row_len[s] = len; p->old_ctx[s] = old_ctx;
	p->prior_off[s] = p->total_prior; p->peer_off[s] = p->total_peer; p->peer_keys[s] = peer_keys;
	p->total_prior += old_ctx; p->total_peer += peer_keys;
	if ( len > ctx->max_seq_rows ) ctx->max_seq_rows = len;
	if ( old_ctx > ctx->max_seq_prior ) ctx->max_seq_prior = old_ctx;
	if ( peer_keys > ctx->max_seq_peer ) ctx->max_seq_peer = peer_keys;
	if ( total_ctx > ctx->max_seq_total_ctx ) ctx->max_seq_total_ctx = total_ctx;
}

static inline SparkStatus QwenAttention(QwenHybridState *state, const QwenHybridFrame *frame, const QwenHybridLayer *layer)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, sms = step->multiprocessors, degree = base->tp_degree;
	const uint32_t q_w = QwenQWidth(c), kv_w = QwenKvWidth(c), qkv_w = QwenQkvWidth(c), gather_parts = QwenHybridGatherParts(c->tp_degree, qkv_w / c->tp_degree, c->hidden);
	const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(c->heads, c->head_dim, degree) * sizeof(float) + c->hidden * sizeof(uint16_t) - 1u) / (c->hidden * sizeof(uint16_t));
	const uint64_t stride = units * c->hidden * sizeof(uint16_t) / sizeof(float);
	const LmKvShardView *view = &state->kv_views[layer->kv_index];
	const uint32_t exact = QwenExact(step);
	const bool prefill_wave = CudaStagePrefillWave(step), prefill_unified = CudaStagePrefillUnified(step), indexer = QwenIsIndexer(c);
	SparkStatus status;
	if ( base->kv_attached == 0u || stride > state->record_stride ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( QwenLinear(state, layer->mix_weight, layer->mix_scale, state->normed, state->attn_local, rows, c->hidden, state->attn_rows, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t group = c->heads / c->kv_heads, elem_first = base->tp_rank * state->attn_width;
	const uint32_t q_first = elem_first / c->head_dim, q_last = (elem_first + state->attn_width - 1u) / c->head_dim, rank_heads = q_last - q_first + 1u;
	const uint32_t kv_first = q_first / group, kv_last = q_last / group, local_kvh = kv_last - kv_first + 1u;
	bool uniform_kvh = true;
	for ( uint32_t peer = 0u; peer < degree; ++peer )
	{
		const uint32_t pf = (peer * state->attn_width) / c->head_dim, pl = (peer * state->attn_width + state->attn_width - 1u) / c->head_dim;
		if ( (pl / group) - (pf / group) + 1u != local_kvh ) uniform_kvh = false;
	}
	QwenPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	QwenScanCtx sctx = { &plan, view->shard.grain, degree, 0u, 0u, 0u, 0u };
	const bool plan_ok = prefill_wave && uniform_kvh && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u &&
		CudaStageScanPrefillRunsC(step, QH_PREFILL_MAX_SEQS, &plan.count, QwenScanRun, &sctx);
	const uint32_t idx_blocks = QwenIndexBlocks(c);
	const bool host_dense = indexer && plan_ok && sctx.max_seq_total_ctx != 0u && (sctx.max_seq_total_ctx / c->index_ratio) <= idx_blocks;
	const uint64_t unit_bytes = (uint64_t)c->hidden * sizeof(uint16_t);
	const uint64_t peer_bytes = (uint64_t)plan.total_peer * local_kvh * (2u * c->head_dim) * sizeof(uint16_t);
	const uint32_t a2a_units = (degree > 1u && plan.total_prior != 0u) ? (uint32_t)((peer_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
	const uint64_t kv_cur_bytes = (uint64_t)local_kvh * rows * (2u * c->head_dim) * sizeof(uint16_t);
	const uint64_t prior_bytes = (uint64_t)local_kvh * plan.total_prior * (2u * c->head_dim) * sizeof(uint16_t);
	const uint64_t buf_cap_bytes = (uint64_t)degree * state->record_stride * sizeof(float);
	const uint64_t query_cap_elems = (uint64_t)base->max_rows * q_w, query_used_elems = (uint64_t)rows * rank_heads * c->head_dim;
	const bool direct_paged = c->tp_degree == 1u && (c->page_slots % 32u) == 0u;
	const bool use_local_prefill = plan_ok && (degree == 1u ? (kv_cur_bytes + prior_bytes) <= buf_cap_bytes :
		(query_used_elems + (kv_cur_bytes / sizeof(uint16_t)) <= query_cap_elems && (uint64_t)degree * a2a_stride_bytes <= buf_cap_bytes && prior_bytes <= buf_cap_bytes));
	if ( use_local_prefill )
	{
		const bool kv_only_gather = c->rank_heads != 0u && c->tp_degree > 1u && (2u * kv_w / c->tp_degree) <= c->hidden;
		if ( c->tp_degree > 1u )
		{
			if ( kv_only_gather )
			{
				const uint32_t kv_local = 2u * kv_w / c->tp_degree, q2_v = (2u * q_w / c->tp_degree) >> 3u, kv_v = kv_local >> 3u;
				if ( QwenSkl2_qwen_pack_local_kv_256(LmGridBlocksC(QH_THREADS, (uint64_t)rows * kv_v), 1u, 1u, 0u, 1u, stream,
					state->attn_local, state->attn_query, rows, state->attn_rows, q2_v, kv_v) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, kv_local, state->attn_query, state->attn_gathered);
			}
			else
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows * gather_parts, state->attn_rows / gather_parts, state->attn_local, state->attn_gathered);
			if ( status != SPARK_STATUS_OK ) return status;
		}
		uint16_t *kv_cur = degree > 1u ? (state->attn_query + query_used_elems) : (uint16_t *)state->send;
		uint16_t *kv_prior = degree > 1u ? (uint16_t *)state->send : (uint16_t *)((uint8_t *)state->send + kv_cur_bytes);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		const uint32_t warps = QH_THREADS / LM_WARP_LANES, prep_flags = (c->rank_heads != 0u ? 1u : 0u) | (kv_only_gather ? 2u : 0u) | (c->rope_rounded_terms != 0u ? 4u : 0u);
		if ( QwenSkl2_qwen_attn_prep_local_gen((rank_heads + 2u * c->kv_heads + warps - 1u) / warps, rows, 1u, 0u, 1u, stream,
			state->attn_local, state->attn_gathered, layer->q_norm, layer->k_norm, step->positions, step->sequence_of_row, view,
			state->attn_query, state->merged_gate, kv_cur, rows, state->attn_rows, base->tp_rank, state->attn_width,
			q_first, rank_heads, kv_first, local_kvh, c->heads, c->kv_heads, c->tp_degree, prep_flags) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( indexer )
		{
			status = QwenIndexPrepare(state, layer, step, stream, prefill_wave, host_dense);
			CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( status == SPARK_STATUS_OK ) status = QwenIndexSelect(state, layer, step, stream, prefill_unified, host_dense);
			if ( status != SPARK_STATUS_OK ) return status;
		}
		else CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( CudaStageLaunched() != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( plan.total_prior != 0u )
		{
			if ( degree > 1u )
			{
				const uint32_t peer_blocks = (sctx.max_seq_peer + 7u) >> 3u;
				if ( QwenSkl2_qwen_prior_kv_pack_gen(peer_blocks, degree, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan,
					state->attn_width, group, local_kvh, (uint64_t)a2a_stride_bytes, (uint8_t *)state->send, c->kv_heads) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->send, state->received);
				if ( status != SPARK_STATUS_OK ) return status;
				if ( QwenSkl2_qwen_prior_kv_unpack_gen(peer_blocks, degree, plan.count, 0u, 1u, stream, view->shard.degree, view->shard.grain,
					(const uint8_t *)state->received, (uint64_t)a2a_stride_bytes, &plan, local_kvh, kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( !direct_paged )
			{
				if ( QwenSkl2_qwen_prior_kv_direct_gen(sctx.max_seq_prior, local_kvh, plan.count, 0u, 1u, stream, view, step->sequence_of_row, &plan, kv_first, local_kvh, kv_prior, c->kv_heads) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		const bool gate_from_local = c->tp_degree == 1u || kv_only_gather;
		const uint32_t q_blocks = (sctx.max_seq_rows + 31u) / 32u, masked = (indexer && !host_dense) ? 1u : 0u;
		const uint32_t pflags = masked | (gate_from_local ? 2u : 0u) | (direct_paged ? 4u : 0u);
		if ( QwenSkl2_qwen_local_prefill_attn_gen_256(direct_paged ? group * q_blocks : rank_heads, direct_paged ? local_kvh : q_blocks, plan.count, 41088u, 1u, stream,
			state->attn_query, kv_prior, kv_cur, view, step->sequence_of_row, gate_from_local ? state->attn_local : state->merged_gate,
			gate_from_local ? state->attn_rows : state->attn_width, step->positions, &plan, rows, rank_heads, q_first, group, kv_first, elem_first,
			state->attn_width, 1.0f / sqrtf((float)c->head_dim), masked != 0u ? state->index_mask : (const uint32_t *)0, masked != 0u ? state->index_mask_words : 0u,
			c->index_ratio, idx_blocks, state->merged, c->kv_heads, pflags) != SPARK_GPU_SUCCESS ||
			QwenLinear(state, layer->out_weight, layer->out_scale, state->merged, state->partial, rows, state->attn_width, c->hidden, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	const bool qkv_no_gate = c->rank_heads != 0u && c->tp_degree > 1u && (q_w % (c->tp_degree * c->head_dim)) == 0u &&
		(kv_w % (c->tp_degree * 8u)) == 0u && ((q_w + 2u * kv_w) / c->tp_degree) <= c->hidden;
	if ( c->tp_degree > 1u )
	{
		if ( qkv_no_gate )
		{
			const uint32_t qkv_local = (q_w + 2u * kv_w) / c->tp_degree, ql_v = (q_w / c->tp_degree) >> 3u, kvl_v = (2u * kv_w / c->tp_degree) >> 3u;
			if ( QwenSkl2_qwen_pack_local_qkv_no_gate_256(LmGridBlocksC(QH_THREADS, (uint64_t)rows * (qkv_local >> 3u)), 1u, 1u, 0u, 1u, stream,
				state->attn_local, state->attn_query, rows, state->attn_rows, ql_v, kvl_v) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, qkv_local, state->attn_query, state->attn_gathered);
		}
		else
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows * gather_parts, state->attn_rows / gather_parts, state->attn_local, state->attn_gathered);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const uint32_t warps = QH_THREADS / LM_WARP_LANES, prep_flags = (c->rank_heads != 0u ? 1u : 0u) | (qkv_no_gate ? 2u : 0u) | (c->rope_rounded_terms != 0u ? 4u : 0u);
	if ( QwenSkl2_qwen_hybrid_attn_prep_gen((c->heads + 2u * c->kv_heads + warps - 1u) / warps, rows, 1u, 0u, 1u, stream,
		state->attn_gathered, layer->q_norm, layer->k_norm, step->positions, step->tree != 0u ? step->slots : step->positions,
		step->sequence_of_row, view, state->attn_query, state->merged_gate, rows, state->attn_rows, base->tp_rank, state->attn_width,
		c->heads, c->kv_heads, c->tp_degree, prep_flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( indexer )
	{
		status = QwenIndexPrepare(state, layer, step, stream, prefill_wave, host_dense);
		CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( status == SPARK_STATUS_OK ) status = QwenIndexSelect(state, layer, step, stream, prefill_unified, host_dense);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	else CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	bool split_done = false;
	if ( c->tp_degree == 1u && !indexer && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u )
	{
		const uint32_t gqa_blk = group <= 4u ? 128u : (group <= 6u ? 192u : 512u);
		const uint32_t split_id = group <= 4u ? (uint32_t)QWENSKL2_qwen_gqa_split_decode_gen_128 :
			(group <= 6u ? (uint32_t)QWENSKL2_qwen_gqa_split_decode_gen_192 : (uint32_t)QWENSKL2_qwen_gqa_split_decode_gen_512);
		const uint32_t direct_id = group <= 4u ? (uint32_t)QWENSKL2_qwen_gqa_direct_decode_gate_gen_128 :
			(group <= 6u ? (uint32_t)QWENSKL2_qwen_gqa_direct_decode_gate_gen_192 : (uint32_t)QWENSKL2_qwen_gqa_direct_decode_gate_gen_512);
		const uint32_t chunk_rows = (uint32_t)(state->split_gqa_floats / ((uint64_t)QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u)));
		if ( !prefill_wave && chunk_rows > 0u && (rows <= 16u || (step->commit == 0u && step->sequences < QH_VERIFY_INVARIANT_SEQS)) )
		{
			for ( uint32_t first = 0u; first < rows; first += chunk_rows )
			{
				const uint32_t count = rows - first < chunk_rows ? rows - first : chunk_rows;
				const SparkGpuArg sa[15] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->attn_query + (uint64_t)first * q_w),
					SparkGpuArgP(state->attn_local + (uint64_t)first * qkv_w), SparkGpuArgP(step->sequence_of_row + first),
					SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions + first),
					SparkGpuArgP(step->tree != 0u ? step->fork_positions + first : (const uint32_t *)0),
					SparkGpuArgP(step->tree != 0u ? step->slot_offsets + first : (const uint32_t *)0),
					SparkGpuArgF32(1.0f / sqrtf((float)c->head_dim)), SparkGpuArgP(state->send), SparkGpuArgP(state->merged + (uint64_t)first * q_w),
					SparkGpuArgU32(count), SparkGpuArgU32(c->heads), SparkGpuArgU32(c->kv_heads), SparkGpuArgU32(qkv_w >> 3u) };
				if ( QwenSkl2LaunchArgs(split_id, count, c->kv_heads, QH_GQA_MAX_SPLITS, gqa_blk, 1u, 0u, stream, sa, 15u) != SPARK_GPU_SUCCESS ||
					QwenSkl2_qwen_gqa_split_reduce_gate_gen((c->heads + warps - 1u) / warps, count, 1u, 0u, 1u, stream,
						state->send, state->attn_local + (uint64_t)first * qkv_w, step->sequence_of_row + first, step->context_length, step->positions + first,
						state->merged + (uint64_t)first * q_w, count, c->heads, qkv_w >> 3u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			split_done = true;
		}
		else if ( !prefill_wave && step->tree == 0u && rows == step->sequences && rows > 16u )
		{
			const SparkGpuArg da[12] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->attn_query), SparkGpuArgP(state->attn_local),
				SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length), SparkGpuArgP(step->positions),
				SparkGpuArgF32(1.0f / sqrtf((float)c->head_dim)), SparkGpuArgP(state->merged), SparkGpuArgU32(rows),
				SparkGpuArgU32(c->heads), SparkGpuArgU32(c->kv_heads), SparkGpuArgU32(qkv_w >> 3u) };
			if ( QwenSkl2LaunchArgs(direct_id, rows, c->kv_heads, 1u, gqa_blk, 1u, 0u, stream, da, 12u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			split_done = true;
		}
	}
	if ( !split_done )
	{
		const uint32_t slot_bytes = QwenKvSlotBytes(c);
		if ( CudaStageLaunched() != SPARK_STATUS_OK ||
			LmGqaShardPartialLaunchC(c->page_slots, c->page_slots * slot_bytes, slot_bytes, c->kv_heads, c->head_dim, c->head_dim,
				LmKvShardToAnyView(*view), state->attn_query, c->heads, step->sequence_of_row, step->context_length, step->positions,
				1.0f / sqrtf((float)c->head_dim), state->send, stride, rows, stream, (indexer && !host_dense) ? state->index_mask : (const uint32_t *)0,
				state->index_mask_words, c->index_ratio, 0u, step->tree != 0u ? step->fork_positions : (const uint32_t *)0,
				step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( c->tp_degree > 1u )
		{
			status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
			if ( status != SPARK_STATUS_OK ) return status;
			if ( QwenSkl2_qwen_hybrid_multi_merge_gate_gen(rows, 1u, 1u, 0u, 1u, stream, state->received, (uint64_t)stride, degree, c->heads,
				base->tp_rank, qkv_no_gate ? state->attn_local : state->merged_gate, state->merged, rows, qkv_no_gate ? state->attn_rows : 0u, qkv_no_gate ? 1u : 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( QwenSkl2_qwen_hybrid_tp1_merge_gate_gen((c->heads + warps - 1u) / warps, rows, 1u, 0u, 1u, stream,
			state->send, state->attn_local, state->merged, rows, c->heads, qkv_w) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( CudaStageLaunched() != SPARK_STATUS_OK ||
		QwenLinear(state, layer->out_weight, layer->out_scale, state->merged, state->partial, rows, state->attn_width, c->hidden, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoe(QwenHybridState *state, const QwenHybridLayer *layer, const SparkStageRunnerStep *step, uint32_t first, uint32_t rows, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const uint32_t sms = step->multiprocessors, routes = rows * c->top_k, exact = QwenExact(step);
	const bool prefill_wave = CudaStagePrefillWave(step), multi_shared_done = !prefill_wave && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u);
	const uint16_t *normed = state->normed + (uint64_t)first * c->hidden;
	const LmWeightFormat efmt = LmWeightCodecFormatC(c->expert_codec);
	const LmScaleTensor w2_scale = LmWeightCodecScaleTensorC(c->expert_codec, layer->moe_w2_scale, c->local_experts, c->hidden, c->moe_inter);
	const LmLocalExpertRoutes eroutes = { state->group_row_offset, state->route_source_token, state->tile_prefix_up, state->tile_prefix_down, rows, routes, c->top_k, c->local_experts, sms };
	int32_t launch;
	if ( multi_shared_done )
	{
		const LmSkinnyDenseTarget targets[3] = {
			{ layer->moe_router, state->router_logits, (float *)0, c->experts, c->experts, 0u, LmScaleTensorNone() },
			{ layer->moe_shared_gate_up, state->shared_gate_up, (float *)0, 2u * c->shared_rows, 2u * c->shared_rows, 0u, LmScaleTensorNone() },
			{ layer->moe_shared_gate, state->shared_logit, (float *)0, 1u, 1u, 0u, LmScaleTensorNone() }
		};
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, targets, 3u, normed, rows, c->hidden, stream, exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenProject(LM_FMT_BF16, layer->moe_router, 0, normed, state->router_logits, rows, c->hidden, c->experts, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, c->top_k, c->local_experts + 1u);
	const uint32_t n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N, n_down = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES )
	{
		if ( routes <= 32u )
		{
			if ( QwenSkl2_moe_route_small_256(1u, 1u, 1u, 0u, 1u, stream, state->router_logits, rows, c->experts, c->top_k, state->expert_first, c->local_experts,
				step->route_fault, state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row,
				state->route_source_token, state->packed_expert, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( QwenSkl2_moe_softmax_topk_local_256(rows, 1u, 1u, 0u, 1u, stream, state->router_logits, c->experts, c->top_k, state->expert_first, c->local_experts,
				step->route_fault, state->route_expert, state->route_weight, state->route_global) != SPARK_GPU_SUCCESS ||
			QwenSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, c->top_k, c->local_experts + 1u,
				state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_expert, state->packed_weight,
				tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		(void)LmRouterSoftmaxLaunchC(state->router_logits, state->router_probs, rows, c->experts, stream);
		if ( LmTopkRouteLaunchC(rows, c->top_k, 1u, LM_TOPK_SCORE_IDENTITY, state->router_probs, c->experts, state->route_expert, state->route_weight,
			(const float *)0, (const uint16_t *)0, 1.0f, step->route_fault, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)LmRouteLocalLaunch(state->route_expert, state->route_weight, state->route_global, routes, state->expert_first, c->local_experts, stream);
		if ( QwenSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream, state->route_expert, state->route_weight, routes, c->top_k, c->local_experts + 1u,
			state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_expert, state->packed_weight,
			tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && (c->hidden % 128u) == 0u && (c->moe_inter % 128u) == 0u )
	{
		const uint32_t up_lanes = (c->hidden >> 5u) >= 32u ? 32u : ((c->hidden >> 5u) >= 16u ? 16u : 8u), up_pb = QH_THREADS / up_lanes;
		const uint32_t dn_lanes = (c->moe_inter >> 5u) >= 32u ? 32u : ((c->moe_inter >> 5u) >= 16u ? 16u : 8u), dn_spb = (QH_THREADS / dn_lanes) * 4u;
		const uint32_t local_mean = (routes + c->experts - 1u) / c->experts;
		if ( prefill_wave || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE && (c->hidden >= 4096u || local_mean > 2u)) )
		{
			const uint32_t up_id = rows <= 128u ? (uint32_t)QWENSKL2_moe_nvfp4_w1w3_m16 : (rows < 512u ? (uint32_t)QWENSKL2_moe_nvfp4_w1w3_m32 : (uint32_t)QWENSKL2_moe_nvfp4_w1w3_m48);
			const uint32_t dn_id = rows <= 128u ? (uint32_t)QWENSKL2_moe_nvfp4_w2_m16 : (rows < 512u ? (uint32_t)QWENSKL2_moe_nvfp4_w2_m32 : (uint32_t)QWENSKL2_moe_nvfp4_w2_m48);
			const SparkGpuArg ua[12] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale),
				SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
				SparkGpuArgP(state->route_source_token), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter) };
			const SparkGpuArg da[12] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale), SparkGpuArgP(0), SparkGpuArgP(0),
				SparkGpuArgP(state->expert_act), SparkGpuArgP(0), SparkGpuArgP(state->expert_out), SparkGpuArgP(state->group_row_offset),
				SparkGpuArgP(0), SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden) };
			if ( QwenSkl2LaunchArgs(up_id, c->local_experts * ((c->moe_inter + 63u) / 64u), 1u, 1u, 256u, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(dn_id, c->local_experts * ((c->hidden + 127u) / 128u), 1u, 1u, 256u, 1u, 0u, stream, da, 12u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( rows == 1u )
		{
			const uint32_t up_id = up_lanes == 32u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w1w3_single_l32 : (up_lanes == 16u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w1w3_single_l16 : (uint32_t)QWENSKL2_moe_nvfp4_skinny_w1w3_single_l8);
			const uint32_t dn_id = dn_lanes == 32u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w2_single_l32 : (dn_lanes == 16u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w2_single_l16 : (uint32_t)QWENSKL2_moe_nvfp4_skinny_w2_single_l8);
			const SparkGpuArg ua[12] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale),
				SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->packed_expert),
				SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->local_experts) };
			const SparkGpuArg da[9] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale), SparkGpuArgP(state->expert_act),
				SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->packed_expert), SparkGpuArgP(state->expert_out),
				SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
			if ( QwenSkl2LaunchArgs(up_id, (c->moe_inter + up_pb - 1u) / up_pb, routes, 1u, QH_THREADS, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(dn_id, (c->hidden + dn_spb - 1u) / dn_spb, routes, 1u, QH_THREADS, 1u, 0u, stream, da, 9u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const uint32_t up_id = up_lanes == 32u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l32 : (up_lanes == 16u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l16 : (uint32_t)QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l8);
			const uint32_t dn_id = dn_lanes == 32u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w2_batched_l32 : (dn_lanes == 16u ? (uint32_t)QWENSKL2_moe_nvfp4_skinny_w2_batched_l16 : (uint32_t)QWENSKL2_moe_nvfp4_skinny_w2_batched_l8);
			const SparkGpuArg ua[12] = { SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale), SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale),
				SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token),
				SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->local_experts) };
			const SparkGpuArg da[8] = { SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale), SparkGpuArgP(state->expert_act),
				SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
			if ( QwenSkl2LaunchArgs(up_id, (c->moe_inter + up_pb - 1u) / up_pb, c->local_experts, 1u, QH_THREADS, 1u, 0u, stream, ua, 12u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(dn_id, (c->hidden + dn_spb - 1u) / dn_spb, c->local_experts, 1u, QH_THREADS, 1u, 0u, stream, da, 8u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else if ( c->expert_codec == SPARK_WEIGHT_CODEC_BF16 && (c->hidden & 63u) == 0u && (c->moe_inter & 63u) == 0u && c->local_experts <= 256u )
	{
		const uint32_t local_mean = (routes + c->experts - 1u) / c->experts;
		const uint16_t *w1 = (const uint16_t *)layer->moe_w1, *w3 = (const uint16_t *)layer->moe_w3, *w2 = (const uint16_t *)layer->moe_w2;
		if ( prefill_wave || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE) )
		{
			const uint32_t up_id = local_mean <= 16u ? (uint32_t)QWENSKL2_moe_bf16_mma_w1w3_16x64 : (local_mean <= 32u ? (uint32_t)QWENSKL2_moe_bf16_mma_w1w3_32x64 : (uint32_t)QWENSKL2_moe_bf16_mma_w1w3_64x64);
			const uint32_t dn_id = local_mean <= 16u ? (uint32_t)QWENSKL2_moe_bf16_mma_w2_16x64 : (local_mean <= 32u ? (uint32_t)QWENSKL2_moe_bf16_mma_w2_32x64 : (uint32_t)QWENSKL2_moe_bf16_mma_w2_64x128);
			const uint32_t thr = local_mean <= 16u ? 128u : 256u;
			const SparkGpuArg ua[10] = { SparkGpuArgP(w1), SparkGpuArgP(w3), SparkGpuArgP(normed), SparkGpuArgP(state->packed_weight),
				SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token), SparkGpuArgP(state->expert_act),
				SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter) };
			const SparkGpuArg da[7] = { SparkGpuArgP(w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out),
				SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden) };
			if ( QwenSkl2LaunchArgs(up_id, local_mean <= 16u ? sms * 4u : sms * 2u, 1u, 1u, thr, 1u, 0u, stream, ua, 10u) != SPARK_GPU_SUCCESS ||
				QwenSkl2LaunchArgs(dn_id, local_mean <= 16u ? sms * 3u : sms * 2u, 1u, 1u, thr, 1u, 0u, stream, da, 7u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			const uint32_t w1_blk = (c->moe_inter + 3u) / 4u, w2_ch = c->moe_inter >> 3u;
			const uint32_t w2_lanes = (w2_ch >= 32u && (w2_ch % 32u) == 0u) ? 32u : (w2_ch >= 16u ? 16u : 8u);
			const uint32_t w2_blk = (c->hidden + (128u / w2_lanes) - 1u) / (128u / w2_lanes);
			if ( rows == 1u )
			{
				const uint32_t w2_id = w2_lanes == 32u ? (uint32_t)QWENSKL2_moe_bf16_skinny_w2_single_l32 : (w2_lanes == 16u ? (uint32_t)QWENSKL2_moe_bf16_skinny_w2_single_l16 : (uint32_t)QWENSKL2_moe_bf16_skinny_w2_single_l8);
				const SparkGpuArg da[8] = { SparkGpuArgP(w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
					SparkGpuArgP(state->packed_expert), SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
				if ( QwenSkl2_moe_bf16_skinny_w1w3_single(w1_blk, routes, 1u, 0u, 1u, stream, w1, w3, normed, state->packed_weight,
						state->group_row_offset, state->packed_expert, state->expert_act, c->hidden, c->moe_inter, c->local_experts) != SPARK_GPU_SUCCESS ||
					QwenSkl2LaunchArgs(w2_id, w2_blk, routes, 1u, 128u, 1u, 0u, stream, da, 8u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
			{
				const uint32_t w2_id = w2_lanes == 32u ? (uint32_t)QWENSKL2_moe_bf16_skinny_w2_batched_l32 : (w2_lanes == 16u ? (uint32_t)QWENSKL2_moe_bf16_skinny_w2_batched_l16 : (uint32_t)QWENSKL2_moe_bf16_skinny_w2_batched_l8);
				const SparkGpuArg da[7] = { SparkGpuArgP(w2), SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
					SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts) };
				if ( QwenSkl2_moe_bf16_skinny_w1w3_batched(w1_blk, c->local_experts, 1u, 0u, 1u, stream, w1, w3, normed, state->packed_weight,
						state->group_row_offset, state->route_source_token, state->expert_act, c->hidden, c->moe_inter, c->local_experts) != SPARK_GPU_SUCCESS ||
					QwenSkl2LaunchArgs(w2_id, w2_blk, c->local_experts, 1u, 128u, 1u, 0u, stream, da, 7u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
	}
	else
	{
		const bool use_stream = prefill_wave || (exact == 0u && rows > LM_SKINNY_ROWS_WIDE);
		const LmScaleTensor w1_sc = LmWeightCodecScaleTensorC(c->expert_codec, layer->moe_w1_scale, c->local_experts, c->moe_inter, c->hidden);
		const LmScaleTensor w3_sc = LmWeightCodecScaleTensorC(c->expert_codec, layer->moe_w3_scale, c->local_experts, c->moe_inter, c->hidden);
		if ( use_stream )
		{
			launch = LmStreamGemmGroupedC(efmt, layer->moe_w1, w1_sc, normed, state->expert_gate, state->group_row_offset, state->route_source_token, c->local_experts, routes, c->hidden, c->moe_inter, sms, stream);
			if ( launch == LM_LAUNCH_OK )
				launch = LmStreamGemmGroupedC(efmt, layer->moe_w3, w3_sc, normed, state->expert_up, state->group_row_offset, state->route_source_token, c->local_experts, routes, c->hidden, c->moe_inter, sms, stream);
		}
		else
		{
			launch = LmLocalExpertsUpC(efmt, &eroutes, layer->moe_w1, w1_sc, normed, state->expert_gate, c->hidden, c->moe_inter, stream, exact);
			if ( launch == LM_LAUNCH_OK ) launch = LmLocalExpertsUpC(efmt, &eroutes, layer->moe_w3, w3_sc, normed, state->expert_up, c->hidden, c->moe_inter, stream, exact);
		}
		if ( launch != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( QwenSkl2_moe_swiglu_packed_256(LmGridBlocksC(QH_THREADS, c->moe_inter), routes, 1u, 0u, 1u, stream,
			state->expert_gate, state->expert_up, state->packed_weight, state->group_row_offset, c->local_experts, state->expert_act, c->moe_inter) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( use_stream )
		{
			if ( LmStreamGemmGroupedC(efmt, layer->moe_w2, w2_scale, state->expert_act, state->expert_out, state->group_row_offset, (const uint32_t *)0, c->local_experts, routes, c->moe_inter, c->hidden, sms, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmLocalExpertsDownC(efmt, &eroutes, layer->moe_w2, w2_scale, state->expert_act, state->expert_out, c->moe_inter, c->hidden, stream, exact) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	bool shared_act_ready = false;
	if ( !multi_shared_done )
	{
		if ( c->shared_rows <= 256u && (c->hidden % 256u) == 0u )
		{
			if ( QwenLaunchSharedGateUpSwigluTile(rows > 16u ? 32u : 16u, layer->moe_shared_gate_up, normed, state->shared_act, rows, c->hidden, c->shared_rows, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			shared_act_ready = true;
		}
		else if ( QwenProject(LM_FMT_BF16, layer->moe_shared_gate_up, 0, normed, state->shared_gate_up, rows, c->hidden, 2u * c->shared_rows, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( QwenSkl2_stage_row_dot_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, normed, layer->moe_shared_gate, state->shared_logit, c->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( c->shared_rows <= 128u && (c->shared_rows & 7u) == 0u && c->top_k <= LM_MOE_LOCAL_MAX_TOPK && multi_shared_done )
	{
		const uint32_t s_lanes = (c->shared_rows >> 3u) >= 16u ? 16u : 8u, s_blk = (c->hidden + (128u / s_lanes) - 1u) / (128u / s_lanes);
		const uint32_t sh_id = s_lanes == 16u ? (uint32_t)QWENSKL2_moe_shared_down_finalize_l16 : (uint32_t)QWENSKL2_moe_shared_down_finalize_l8;
		const SparkGpuArg fa[12] = { SparkGpuArgP(state->expert_out), SparkGpuArgP(state->route_packed_row), SparkGpuArgP(state->route_expert),
			SparkGpuArgP(state->shared_gate_up), SparkGpuArgP(layer->moe_shared_down), SparkGpuArgP(state->shared_logit),
			SparkGpuArgP(state->partial + (uint64_t)first * c->hidden), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden),
			SparkGpuArgU32(c->shared_rows), SparkGpuArgU32(c->top_k), SparkGpuArgU32(c->local_experts) };
		if ( QwenSkl2LaunchArgs(sh_id, s_blk, rows, 1u, 128u, 1u, 0u, stream, fa, 12u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( !shared_act_ready && QwenSkl2_swiglu_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->shared_gate_up, state->shared_act, c->shared_rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( CudaStageLaunched() != SPARK_STATUS_OK ||
		QwenProject(LM_FMT_BF16, layer->moe_shared_down, 0, state->shared_act, state->shared_out, rows, c->shared_rows, c->hidden, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK ||
		QwenSkl2_moe_local_finalize_gated_256(LmVecBlocksC(c->hidden, QH_THREADS), rows, 1u, 0u, 1u, stream,
			state->expert_out, state->route_packed_row, state->route_expert, state->shared_out, state->shared_logit,
			state->partial + (uint64_t)first * c->hidden, c->top_k, c->local_experts, c->hidden) != SPARK_GPU_SUCCESS )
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
	const bool prefill_wave = CudaStagePrefillWave(step);
	bool fused_done = false;
	if ( state->linear_bytes == 2u && c->hidden >= 256u && (c->hidden & 7u) == 0u && (state->ffn_rows & 1u) == 0u )
	{
		const int32_t st = QwenLaunchFusedGateUpSwiglu((const uint16_t *)layer->ffn_gate_up, state->normed, state->intermediate, rows, c->hidden, state->ffn_rows, exact, prefill_wave, stream);
		if ( st == LM_LAUNCH_OK ) fused_done = true;
		else if ( st != LM_LAUNCH_ERR_SHAPE ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !fused_done && (QwenLinear(state, layer->ffn_gate_up, layer->ffn_gate_up_scale, state->normed, state->gate_up, rows, c->hidden, 2u * state->ffn_rows, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK ||
		QwenSkl2_swiglu_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, state->gate_up, state->intermediate, state->ffn_rows) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( CudaStageLaunched() != SPARK_STATUS_OK ||
		QwenLinear(state, layer->ffn_down, layer->ffn_down_scale, state->intermediate, state->partial, rows, state->ffn_rows, c->hidden, exact, sms, stream, prefill_wave) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenDumpLayer(QwenHybridState *state, uint32_t layer, const SparkStageRunnerStep *step, const uint16_t *hidden, const uint16_t *partial, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const bool hyper = QwenIsHyper(c);
	const uint32_t width = hyper && layer != 0xffffffffu ? QwenResidual(c) : c->hidden;
	const uint32_t header[4] = { hyper ? 0x484c5751u : 0x444c5751u, layer, step->rows, width };
	const uint64_t values = (uint64_t)step->rows * width, partials = (uint64_t)step->rows * c->hidden;
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->dump_positions, step->positions, (size_t)step->rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->dump_rows, hidden, (size_t)values * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
		(partial != 0 && SparkGpuMemcpy(state->dump_rows + values, partial, (size_t)partials * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( partial == 0 ) memset(state->dump_rows + values, 0, (size_t)partials * sizeof(uint16_t));
	fwrite(header, sizeof(uint32_t), hyper ? 4u : 3u, state->dump);
	fwrite(state->dump_positions, sizeof(uint32_t), step->rows, state->dump);
	if ( hyper && layer == 0xffffffffu )
	{
		if ( step->token_ids == 0 || SparkGpuMemcpy(state->dump_positions, step->token_ids, (size_t)step->rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fwrite(state->dump_positions, sizeof(uint32_t), step->rows, state->dump);
	}
	fwrite(state->dump_rows, sizeof(uint16_t), (size_t)(values + partials), state->dump);
	fflush(state->dump);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenHcPre(QwenHybridState *state, const float *norm, const uint16_t *down, const uint16_t *up, const uint16_t *inject,
	uint16_t *mixed, uint32_t rows, uint32_t exact, uint32_t sms, SparkGpuStream stream, bool prefill_unified)
{
	const QwenHybridConfig *c = QwenCfg(state);
	if ( !QwenIsHyper(c) ) return CudaStageLaunched();
	const uint32_t res_w = QwenResidual(c);
	const bool skinny = !prefill_unified && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u);
	if ( state->hc_pending_inject != 0u )
	{
		state->hc_pending_inject = 0u;
		const uint32_t in_id = c->hidden <= 2048u ? (uint32_t)QWENSKL2_hc_inject_norm_256_w2048 : (c->hidden <= 4096u ? (uint32_t)QWENSKL2_hc_inject_norm_256_w4096 : (uint32_t)QWENSKL2_hc_inject_norm_256_w8192);
		const SparkGpuArg ia[8] = { SparkGpuArgP(state->residual), SparkGpuArgP(state->partial), SparkGpuArgP(state->hc_inject), SparkGpuArgP(norm),
			SparkGpuArgP(state->hc_normed), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(in_id, c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, ia, 8u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t gn_id = c->hidden <= 2048u ? (uint32_t)QWENSKL2_hc_group_rmsnorm_256_w2048 : (c->hidden <= 4096u ? (uint32_t)QWENSKL2_hc_group_rmsnorm_256_w4096 : (uint32_t)QWENSKL2_hc_group_rmsnorm_256_w8192);
		const SparkGpuArg ga[6] = { SparkGpuArgP(state->residual), SparkGpuArgP(norm), SparkGpuArgP(state->hc_normed), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(gn_id, c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, ga, 6u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( skinny )
	{
		const uint32_t hc_th = res_w >= 2048u ? 256u : (res_w >= 1024u ? 128u : 32u), rg_dn = rows == 1u ? 1u : (rows <= 4u ? 4u : 8u);
		const uint32_t dn_id = hc_th == 256u ? (rg_dn == 1u ? (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t256_r1 : (rg_dn == 4u ? (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t256_r4 : (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t256_r8)) :
			(hc_th == 128u ? (rg_dn == 1u ? (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t128_r1 : (rg_dn == 4u ? (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t128_r4 : (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t128_r8)) :
			(rg_dn == 1u ? (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t32_r1 : (rg_dn == 4u ? (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t32_r4 : (uint32_t)QWENSKL2_hc_down_gate_inject_skinny_t32_r8)));
		const SparkGpuArg da[9] = { SparkGpuArgP(down), SparkGpuArgP(inject), SparkGpuArgP(state->hc_normed), SparkGpuArgP(state->hc_low),
			SparkGpuArgP(inject != 0 ? state->hc_inject : (float *)0), SparkGpuArgU32(rows), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->hc_low_rank) };
		if ( QwenSkl2LaunchArgs(dn_id, (c->hc_low_rank + (inject != 0 ? c->streams : 0u)) * ((rows + rg_dn - 1u) / rg_dn), 1u, 1u, hc_th, 1u, 0u, stream, da, 9u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t lanes = (c->hc_low_rank >> 3u) >= 32u ? 32u : ((c->hc_low_rank >> 3u) >= 16u ? 16u : 8u);
		const uint32_t col_blks = (c->hidden + (QH_THREADS / lanes) - 1u) / (QH_THREADS / lanes);
		const uint32_t up_id = rows == 1u ? (lanes == 32u ? (uint32_t)QWENSKL2_hc_up_mix_skinny_r1_l32 : (lanes == 16u ? (uint32_t)QWENSKL2_hc_up_mix_skinny_r1_l16 : (uint32_t)QWENSKL2_hc_up_mix_skinny_r1_l8)) :
			(lanes == 32u ? (uint32_t)QWENSKL2_hc_up_mix_skinny_r4_l32 : (lanes == 16u ? (uint32_t)QWENSKL2_hc_up_mix_skinny_r4_l16 : (uint32_t)QWENSKL2_hc_up_mix_skinny_r4_l8));
		const SparkGpuArg ua[8] = { SparkGpuArgP(up), SparkGpuArgP(state->hc_low), SparkGpuArgP(state->hc_normed), SparkGpuArgP(mixed),
			SparkGpuArgU32(rows), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->hc_low_rank) };
		if ( QwenSkl2LaunchArgs(up_id, rows == 1u ? col_blks : col_blks * ((rows + 3u) / 4u), 1u, 1u, QH_THREADS, 1u, 0u, stream, ua, 8u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( (res_w % 64u) == 0u && (c->hc_low_rank % 64u) == 0u && (c->hidden % 64u) == 0u )
	{
		const bool use_32 = ((res_w % 256u) == 0u) ? (rows <= 160u) : (rows <= 32u);
		const uint32_t tile_dn = use_32 ? 32u : 64u;
		const uint32_t dn_id = use_32 ? (inject != 0 ? (uint32_t)QWENSKL2_qwen_hc_down_gate_inject_mma_32x32 : (uint32_t)QWENSKL2_qwen_hc_down_gate_mma_32x32) :
			(inject != 0 ? (uint32_t)QWENSKL2_qwen_hc_down_gate_inject_mma_64x64 : (uint32_t)QWENSKL2_qwen_hc_down_gate_mma_64x64);
		const SparkGpuArg da[9] = { SparkGpuArgP(down), SparkGpuArgP(inject), SparkGpuArgP(state->hc_normed), SparkGpuArgP(state->hc_low),
			SparkGpuArgP(inject != 0 ? state->hc_inject : (float *)0), SparkGpuArgU32(rows), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->hc_low_rank) };
		if ( QwenSkl2LaunchArgs(dn_id, ((rows + tile_dn - 1u) / tile_dn) * ((c->hc_low_rank + (inject != 0 ? c->streams : 0u) + tile_dn - 1u) / tile_dn), 1u, 1u, 128u, 1u, 0u, stream, da, 9u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const uint32_t up_tm = rows >= 128u ? 128u : (rows > 32u ? 64u : (rows > 16u || (res_w % 256u) != 0u ? 32u : 16u));
		const uint32_t up_id = up_tm == 128u ? (uint32_t)QWENSKL2_qwen_hc_up_mix_mma_128 : (up_tm == 64u ? (uint32_t)QWENSKL2_qwen_hc_up_mix_mma_64 : (up_tm == 32u ? (uint32_t)QWENSKL2_qwen_hc_up_mix_mma_32 : (uint32_t)QWENSKL2_qwen_hc_up_mix_mma_16));
		const SparkGpuArg ua[8] = { SparkGpuArgP(up), SparkGpuArgP(state->hc_low), SparkGpuArgP(state->hc_normed), SparkGpuArgP(mixed),
			SparkGpuArgU32(rows), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->hc_low_rank) };
		if ( QwenSkl2LaunchArgs(up_id, ((rows + up_tm - 1u) / up_tm) * (c->hidden / 64u), 1u, 1u, up_tm == 128u ? 256u : 128u, 1u, 0u, stream, ua, 8u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenProject(LM_FMT_BF16, down, 0, state->hc_normed, state->hc_low, rows, res_w, c->hc_low_rank, exact, sms, stream, prefill_unified) != LM_LAUNCH_OK ||
		QwenSkl2_hc_gate_256(LmVecBlocksC((uint64_t)rows * c->hc_low_rank, QH_THREADS), 1u, 1u, 0u, 1u, stream, state->hc_low, (uint64_t)rows * c->hc_low_rank, (float)c->streams) != SPARK_GPU_SUCCESS ||
		QwenProject(LM_FMT_BF16, up, 0, state->hc_low, state->hc_up, rows, c->hc_low_rank, res_w, exact, sms, stream, prefill_unified) != LM_LAUNCH_OK ||
		QwenSkl2_hc_mix_vec_256(rows, 1u, 1u, 0u, 1u, stream, state->hc_up, state->hc_normed, mixed, c->streams, c->hidden) != SPARK_GPU_SUCCESS ||
		(inject != 0 && QwenSkl2_hc_inject_weights_vec_256(rows, 1u, 1u, 0u, 1u, stream, state->hc_normed, inject, state->hc_inject, c->streams, c->hidden) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenHcInject(QwenHybridState *state, uint32_t rows, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(state);
	if ( QwenSkl2_hc_inject_256(LmVecBlocksC(QwenResidual(c), QH_THREADS), rows, 1u, 0u, 1u, stream, state->residual, state->partial, state->hc_inject, c->streams, c->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenPleRecur(QwenHybridState *state, const SparkStageRunnerStep *step, const uint16_t *conv_in, const uint32_t *kept, uint32_t commit, SparkGpuStream stream)
{
	const QwenHybridConfig *c = QwenCfg(state);
	if ( LmCausalConvLaunchC(c->ple_conv, LM_CONV_SWISH, 0u, c->ple_dilation, state->ple_window, step->recurrent_index, step->sequence_row_begin, kept, conv_in, state->ple_conv_weight,
			state->ple_conv_out, QwenResidual(c), step->sequences, commit, step->sequence_row_indices, step->rows, stream, (const uint32_t *)0) != SPARK_GPU_SUCCESS ||
		QwenSkl2_ngram_history_64((step->sequences + 63u) / 64u, 1u, 1u, 0u, 1u, stream, step->token_ids, (const int32_t *)0, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, state->ple_history, QH_PLE_HISTORY, step->sequences, c->ple_orders, commit, kept) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenPle(QwenHybridState *state, const QwenHybridFrame *frame)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows, sms = step->multiprocessors, exact = QwenExact(step), res_w = QwenResidual(c), ple_cols = QwenPleColumns(c);
	const uint64_t elements = (uint64_t)rows * res_w;
	SparkStatus status;
	if ( step->token_ids == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( state->hc_pending_inject != 0u ) { state->hc_pending_inject = 0u; status = QwenHcInject(state, rows, stream); if ( status != SPARK_STATUS_OK ) return status; }
	CudaStageRowState(base, c->ple_layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	if ( QwenSkl2_ngram_hash_64((rows + 63u) / 64u, 1u, 1u, 0u, 1u, stream, step->token_ids, (const int32_t *)0, step->positions, state->row_lane, state->row_ordinal,
		step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, state->ple_history, QH_PLE_HISTORY, state->ple_multipliers,
		state->ple_vocab_sizes, state->ple_offsets, state->ple_ids, rows, c->ple_orders, c->ple_heads_per_order, c->ple_eos, c->ple_eos, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16 )
	{
		if ( QwenSkl2_ngram_gather_bf16_256(rows, ple_cols, 1u, 0u, 1u, stream, state->ple_ids, state->ple_table, (const uint8_t *)0, state->ple_embed, (uint64_t)state->ple_table_first, (uint64_t)state->ple_table_rows, ple_cols, c->ple_head_dim) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenSkl2_ngram_gather_scaled_256(rows, ple_cols, 1u, 0u, 1u, stream, state->ple_ids, state->ple_table, (const uint8_t *)state->ple_table_scale, state->ple_embed, (uint64_t)state->ple_table_first, (uint64_t)state->ple_table_rows, ple_cols, c->ple_head_dim) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageLaunched();
	if ( status == SPARK_STATUS_OK ) status = CudaStageRound(base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, state->ple_embed, state->ple_embed);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( !CudaStagePrefillWave(step) && (rows <= LM_SKINNY_ROWS_WIDE || exact != 0u) )
	{
		const QwenBf16Part parts[2] = { { state->ple_key_weight, state->ple_key, res_w, 0u }, { state->ple_value_weight, state->ple_value, c->hidden, 0u } };
		if ( QwenLaunchBf16MultiOrSkinny(parts, 2u, state->ple_embed, rows, c->hidden, exact, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( QwenProject(LM_FMT_BF16, state->ple_key_weight, 0, state->ple_embed, state->ple_key, rows, c->hidden, res_w, exact, sms, stream, CudaStagePrefillWave(step)) != LM_LAUNCH_OK ||
		QwenProject(LM_FMT_BF16, state->ple_value_weight, 0, state->ple_embed, state->ple_value, rows, c->hidden, c->hidden, exact, sms, stream, CudaStagePrefillWave(step)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (c->hidden & 7u) == 0u && c->hidden <= QH_THREADS * LM_RMS_NORM_STAGED )
	{
		const uint32_t pid = c->hidden <= 2048u ? (uint32_t)QWENSKL2_ple_key_query_gate_norm_256_w2048 : (c->hidden <= 4096u ? (uint32_t)QWENSKL2_ple_key_query_gate_norm_256_w4096 : (uint32_t)QWENSKL2_ple_key_query_gate_norm_256_w8192);
		const SparkGpuArg pa[11] = { SparkGpuArgP(state->ple_key), SparkGpuArgP(state->residual), SparkGpuArgP(state->ple_value), SparkGpuArgP(state->ple_norm_key),
			SparkGpuArgP(state->ple_norm_query), SparkGpuArgP(state->ple_norm_conv), SparkGpuArgP(state->ple_gated), SparkGpuArgP(state->ple_conv_in),
			SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(pid, c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, pa, 11u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t gn_id = c->hidden <= 2048u ? (uint32_t)QWENSKL2_hc_group_rmsnorm_256_w2048 : (c->hidden <= 4096u ? (uint32_t)QWENSKL2_hc_group_rmsnorm_256_w4096 : (uint32_t)QWENSKL2_hc_group_rmsnorm_256_w8192);
		const SparkGpuArg a0[6] = { SparkGpuArgP(state->ple_key), SparkGpuArgP(state->ple_norm_key), SparkGpuArgP(state->ple_key), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		const SparkGpuArg a1[6] = { SparkGpuArgP(state->residual), SparkGpuArgP(state->ple_norm_query), SparkGpuArgP(state->ple_query), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		const SparkGpuArg a2[6] = { SparkGpuArgP(state->ple_gated), SparkGpuArgP(state->ple_norm_conv), SparkGpuArgP(state->ple_conv_in), SparkGpuArgU32(c->streams), SparkGpuArgU32(c->hidden), SparkGpuArgF32(QH_EPSILON) };
		if ( QwenSkl2LaunchArgs(gn_id, c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, a0, 6u) != SPARK_GPU_SUCCESS ||
			QwenSkl2LaunchArgs(gn_id, c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, a1, 6u) != SPARK_GPU_SUCCESS ||
			QwenSkl2_hc_key_gate_256(c->streams, rows, 1u, 0u, 1u, stream, state->ple_key, state->ple_query, state->ple_value, state->ple_gated, c->streams, c->hidden) != SPARK_GPU_SUCCESS ||
			QwenSkl2LaunchArgs(gn_id, c->streams, rows, 1u, QH_THREADS, 1u, 0u, stream, a2, 6u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->commit == 0u && SparkGpuMemcpyAsync(state->replay_ple, state->ple_conv_in, elements * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	status = QwenPleRecur(state, step, state->ple_conv_in, (const uint32_t *)0, step->commit, stream);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( QwenSkl2_hc_add_256(LmVecBlocksC(elements, QH_THREADS), 1u, 1u, 0u, 1u, stream, state->residual, state->ple_gated, state->ple_conv_out, elements) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	CudaStageRowState(base, c->ple_layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return CudaStageLaunched();
}

static inline SparkStatus QwenRmsNorm(QwenHybridState *state, const QwenHybridFrame *frame, const float *weight, bool add_partial)
{
	const QwenHybridConfig *c = QwenCfg(state);
	uint16_t *hidden = frame->step->hidden_bf16;
	SparkGpuError err;
	if ( c->hidden == 5120u )
		err = add_partial ? QwenSkl2_fused_residual_rmsnorm_pdl_exact_5120_bf16x8(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, hidden, state->partial, weight, state->normed, QH_EPSILON) :
			QwenSkl2_rmsnorm_pdl_exact_5120_bf16x8(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, hidden, (const uint16_t *)0, weight, state->normed, QH_EPSILON);
	else
		err = QwenSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(frame->step->rows, 1u, 1u, 0u, 1u, frame->stream, hidden, add_partial ? state->partial : (const uint16_t *)0,
			weight, add_partial ? hidden : (uint16_t *)0, state->normed, c->hidden, c->hidden, QH_EPSILON);
	return err == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus QwenLayerDone(QwenHybridState *state, const QwenHybridFrame *frame, uint32_t index)
{
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->dump != 0 ) status = QwenDumpLayer(state, index, frame->step, QwenIsHyper(c) ? state->residual : frame->step->hidden_bf16, state->partial, frame->stream);
	if ( status == SPARK_STATUS_OK && state->tap_slab != 0 && state->tap_output[index] >= 0 )
		status = NormSkl2_lm_add_rows_strided_pdl_bf16x8(LmGridBlocksC(QH_THREADS, c->hidden), frame->step->rows, 1u, 0u, 1u, frame->stream,
			frame->step->hidden_bf16, state->partial, state->tap_slab + (uint64_t)frame->step->dispatch_row_offset * state->tap_stride + (uint64_t)state->tap_output[index] * c->hidden,
			frame->step->rows, c->hidden, state->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	if ( status == SPARK_STATUS_OK ) CudaStageLayerDone(base, index);
	return status;
}

static inline SparkStatus QwenStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	QwenHybridState *state = (QwenHybridState *)model;
	QwenHybridFrame *frame = (QwenHybridFrame *)frame_void;
	const CudaStageState *base = QwenBaseC(state);
	const QwenHybridConfig *c = QwenCfg(state);
	SparkGpuStream stream = (SparkGpuStream)queue;
	if ( step->rows == 0u || step->rows > base->max_rows || step->sequences > base->slots || (step->commit == 0u && step->rows > c->verify_rows) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( step->tree != 0u && (!QwenTreeVerify(c) || step->commit != 0u || step->sequences != 1u || state->gdn_snapshots == 0 || step->slots == 0 ||
		step->fork_positions == 0 || step->slot_offsets == 0 || step->parent_rows == 0 || step->state_loads == 0 || step->state_saves == 0) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	state->hc_pending_inject = 0u;
	frame->step = step; frame->stream = stream;
	if ( state->dump != 0 )
	{
		SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
		if ( SparkGpuStreamIsCapturing(stream, &cap) != SPARK_GPU_SUCCESS || cap != SPARK_GPU_CAPTURE_STATUS_NONE ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		SparkStatus st = QwenDumpLayer(state, 0xffffffffu, step, step->hidden_bf16, 0, stream);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	if ( QwenIsHyper(c) )
	{
		if ( QwenSkl2_hc_expand_streams_256(LmVecBlocksC(c->hidden, QH_THREADS), step->rows, 1u, 0u, 1u, stream, step->hidden_bf16, state->residual, c->streams, c->hidden, step->rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (QwenIsPle(c) || QwenIsIndexer(c)) && QwenSkl2_ngram_row_lanes_256(step->sequences, 1u, 1u, 0u, 1u, stream, step->sequence_row_begin, step->sequence_row_indices, state->row_lane, state->row_ordinal) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return CudaStageLaunched();
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridFrame *frame = (const QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStageState *base = QwenBaseC(state);
	const QwenHybridLayer *layer = &state->layers[index];
	SparkStatus status = SPARK_STATUS_OK;
	(void)queue;
	if ( QwenIsHyper(c) )
	{
		if ( QwenIsPle(c) && index == c->ple_layer ) status = QwenPle(state, frame);
		for ( uint32_t part = 0u; part < 2u && status == SPARK_STATUS_OK; ++part )
		{
			status = QwenHcPre(state, layer->hc_norm[part], layer->hc_down[part], layer->hc_up[part], layer->hc_inject[part], state->normed,
				frame->step->rows, QwenExact(frame->step), frame->step->multiprocessors, frame->stream, CudaStagePrefillWave(frame->step));
			if ( status == SPARK_STATUS_OK ) status = part == 1u ? QwenFfn(state, frame, layer) : (QwenIsAttn(c, index) ? QwenAttention(state, frame, layer) : QwenGdn(state, frame, layer));
			if ( status == SPARK_STATUS_OK && c->tp_degree > 1u ) status = CudaStageAllReduceSum(base, frame->stream, state->partial, frame->step->rows);
			if ( status == SPARK_STATUS_OK ) { if ( state->dump == 0 ) state->hc_pending_inject = 1u; else status = QwenHcInject(state, frame->step->rows, frame->stream); }
		}
	}
	else
	{
		status = QwenRmsNorm(state, frame, layer->input_norm, index != 0u);
		if ( status == SPARK_STATUS_OK ) status = QwenIsAttn(c, index) ? QwenAttention(state, frame, layer) : QwenGdn(state, frame, layer);
		if ( status == SPARK_STATUS_OK && c->tp_degree > 1u ) status = CudaStageAllReduceSum(base, frame->stream, state->partial, frame->step->rows);
		if ( status != SPARK_STATUS_OK ) return status;
		status = QwenRmsNorm(state, frame, layer->post_norm, true);
		if ( status == SPARK_STATUS_OK ) status = QwenFfn(state, frame, layer);
		if ( status == SPARK_STATUS_OK && c->tp_degree > 1u ) status = CudaStageAllReduceSum(base, frame->stream, state->partial, frame->step->rows);
	}
	if ( status == SPARK_STATUS_OK ) status = QwenLayerDone(state, frame, index);
	return status;
}

static inline SparkStatus QwenStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridFrame *frame = (const QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(state);
	(void)queue;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( QwenIsHyper(c) )
		return QwenHcPre(state, state->final_hc_norm, state->final_hc_down, state->final_hc_up, (const uint16_t *)0, frame->step->hidden_bf16,
			frame->step->rows, QwenExact(frame->step), frame->step->multiprocessors, frame->stream, CudaStagePrefillWave(frame->step));
	const uint64_t width = (uint64_t)frame->step->rows * c->hidden;
	if ( NormSkl2_add_elements_pdl_exact_bf16x8(LmVecBlocksC(width, QH_THREADS), 1u, 1u, 0u, 1u, frame->stream, frame->step->hidden_bf16, state->partial, width) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus QwenStep(void *model, const SparkStageRunnerStep *step, void *stream_void)
{
	const QwenHybridConfig *c = QwenCfg((const QwenHybridState *)model);
	QwenHybridFrame frame;
	SparkStatus status = QwenStepBegin(model, step, &frame, stream_void);
	for ( uint32_t i = 0u; i < c->layers && status == SPARK_STATUS_OK; ++i ) status = QwenStepLayer(model, &frame, i, stream_void);
	return QwenStepEnd(model, &frame, status, stream_void);
}

static inline uint64_t QwenPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	QwenHybridState *state = (QwenHybridState *)model;
	CudaStageState *base = QwenBase(state);
	const QwenHybridConfig *c = QwenCfg(state);
	const uint64_t rows = base->max_rows, slots = lane == 0u ? base->slots : 0u, routes = rows * (c->moe != 0u ? c->top_k : 0u);
	const uint64_t width = rows * c->hidden * sizeof(uint16_t), replay = lane == 0u ? c->verify_rows : 0u;
	const bool hyper = QwenIsHyper(c), ple = QwenIsPle(c), indexer = QwenIsIndexer(c);
	const uint64_t res_w = QwenResidual(c), q_w = QwenQWidth(c), qkv_w = QwenQkvWidth(c), idx_w = QwenIndexWidth(c), idx_blk = QwenIndexBlocks(c);
	const uint64_t gdn_layers = QwenGdnLayers(c), attn_layers = QwenAttnLayers(c), ple_cols = QwenPleColumns(c);
	const bool fused_ple = ple && (c->hidden & 7u) == 0u && c->hidden <= QH_THREADS * LM_RMS_NORM_STAGED;
	const uint64_t send_floats = (uint64_t)base->tp_degree * state->record_stride > state->split_gqa_floats ? (uint64_t)base->tp_degree * state->record_stride : state->split_gqa_floats;
	const CudaStageSlice persistent[] = {
		{ (void **)&state->normed, width }, { (void **)&state->partial, width },
		{ (void **)&state->residual, hyper ? rows * res_w * sizeof(uint16_t) : 0u }, { (void **)&state->hc_inject, hyper ? rows * c->streams * sizeof(float) : 0u },
		{ (void **)&state->row_lane, ple || indexer ? rows * sizeof(uint32_t) : 0u }, { (void **)&state->row_ordinal, ple || indexer ? rows * sizeof(uint32_t) : 0u },
		{ (void **)&state->gdn_state, gdn_layers * slots * state->gdn_state_bytes }, { (void **)&state->gdn_window, gdn_layers * slots * state->gdn_window_bytes },
		{ (void **)&state->gdn_snapshots, replay != 0u && QwenTreeVerify(c) ? LmDeltaRuleSnapshotBytes(state->gdn_heads, QH_KEY_DIM, QH_VALUE_DIM) : 0u },
		{ (void **)&state->replay_qkv, gdn_layers * replay * state->gdn_channels * sizeof(uint16_t) },
		{ (void **)&state->replay_ba, gdn_layers * replay * 2u * state->gdn_heads * sizeof(uint16_t) },
		{ (void **)&state->replay_ple, ple ? replay * res_w * sizeof(uint16_t) : 0u },
		{ (void **)&state->replay_index, attn_layers * replay * c->index_dim * sizeof(uint16_t) },
		{ (void **)&state->ple_window, slots * state->ple_window_bytes }, { (void **)&state->ple_history, ple ? slots * QH_PLE_HISTORY * sizeof(int32_t) : 0u },
		{ (void **)&state->index_tail, attn_layers * slots * QwenIndexTail(c) * c->index_dim * sizeof(uint16_t) },
		{ (void **)&base->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
	};
	uint64_t fixed = (CUDA_STAGE_PLACE(persistent, base_ptr) + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
	uint8_t *sb = base_ptr != 0 ? base_ptr + fixed : 0;
	uint64_t scratch = 0u, b;
	if ( c->moe != 0u )
	{
		const bool fused_nvfp4 = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && (c->hidden % 128u) == 0u && (c->moe_inter % 128u) == 0u;
		const bool warp_topk = c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES;
		const CudaStageSlice ffn_moe[] = {
			{ (void **)&state->router_logits, rows * c->experts * sizeof(uint16_t) }, { (void **)&state->router_probs, rows * (!warp_topk ? c->experts : 0u) * sizeof(float) },
			{ (void **)&state->route_expert, routes * sizeof(uint32_t) }, { (void **)&state->route_global, routes * sizeof(uint32_t) },
			{ (void **)&state->route_weight, routes * sizeof(float) }, { (void **)&state->group_row_offset, (c->local_experts + 2u) * sizeof(uint32_t) },
			{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) }, { (void **)&state->route_source_token, routes * sizeof(uint32_t) },
			{ (void **)&state->packed_expert, routes * sizeof(uint32_t) }, { (void **)&state->tile_prefix_up, (c->local_experts + 2u) * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_down, (c->local_experts + 2u) * sizeof(uint32_t) }, { (void **)&state->packed_weight, routes * sizeof(float) },
			{ (void **)&state->expert_gate, routes * (!fused_nvfp4 ? c->moe_inter : 0u) * sizeof(uint16_t) },
			{ (void **)&state->expert_up, routes * (!fused_nvfp4 ? c->moe_inter : 0u) * sizeof(uint16_t) },
			{ (void **)&state->expert_act, routes * c->moe_inter * sizeof(uint16_t) }, { (void **)&state->expert_out, routes * c->hidden * sizeof(uint16_t) },
			{ (void **)&state->shared_gate_up, rows * 2u * c->shared_rows * sizeof(uint16_t) }, { (void **)&state->shared_act, rows * c->shared_rows * sizeof(uint16_t) },
			{ (void **)&state->shared_out, width }, { (void **)&state->shared_logit, rows * sizeof(uint16_t) },
		};
		b = CUDA_STAGE_PLACE(ffn_moe, sb); if ( b > scratch ) scratch = b;
	}
	else
	{
		const CudaStageSlice ffn_dense[] = { { (void **)&state->gate_up, rows * 2u * state->ffn_rows * sizeof(uint16_t) }, { (void **)&state->intermediate, rows * state->ffn_rows * sizeof(uint16_t) } };
		b = CUDA_STAGE_PLACE(ffn_dense, sb); if ( b > scratch ) scratch = b;
	}
	const CudaStageSlice gdn_qkv[] = { { (void **)&state->qkv, rows * state->gdn_channels * sizeof(uint16_t) }, { (void **)&state->z, rows * state->gdn_v * sizeof(uint16_t) } };
	const CudaStageSlice gdn_qkvz[] = { { (void **)&state->gdn_qkvz, rows * (state->gdn_channels + state->gdn_v) * sizeof(uint16_t) } };
	const uint64_t gdn_a = CUDA_STAGE_PLACE(gdn_qkv, sb), gdn_b = CUDA_STAGE_PLACE(gdn_qkvz, sb);
	uint64_t gdn_head = ((gdn_a > gdn_b ? gdn_a : gdn_b) + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
	const CudaStageSlice gdn_rest[] = {
		{ (void **)&state->ba, rows * 2u * state->gdn_heads * sizeof(uint16_t) }, { (void **)&state->value, rows * state->gdn_v * sizeof(uint16_t) },
		{ (void **)&state->query_heads, rows * state->gdn_heads * QH_KEY_DIM * sizeof(uint16_t) }, { (void **)&state->key_heads, rows * state->gdn_heads * QH_KEY_DIM * sizeof(uint16_t) },
		{ (void **)&state->retention, rows * state->gdn_heads * QH_KEY_DIM * sizeof(float) }, { (void **)&state->write_gate, rows * state->gdn_heads * sizeof(float) },
		{ (void **)&state->mixed, rows * state->gdn_v * sizeof(uint16_t) },
	};
	b = gdn_head + CUDA_STAGE_PLACE(gdn_rest, sb != 0 ? sb + gdn_head : 0); if ( b > scratch ) scratch = b;
	const CudaStageSlice attn_group[] = {
		{ (void **)&state->attn_local, rows * state->attn_rows * sizeof(uint16_t) }, { (void **)&state->attn_gathered, c->tp_degree > 1u ? rows * qkv_w * sizeof(uint16_t) : 0u },
		{ (void **)&state->attn_query, rows * q_w * sizeof(uint16_t) }, { (void **)&state->send, send_floats * sizeof(float) },
		{ (void **)&state->received, c->tp_degree > 1u ? (uint64_t)base->tp_degree * state->record_stride * sizeof(float) : 0u },
		{ (void **)&state->merged, rows * state->attn_width * sizeof(uint16_t) }, { (void **)&state->merged_gate, c->tp_degree > 1u ? rows * state->attn_width * sizeof(uint16_t) : 0u },
		{ (void **)&state->index_qk, indexer ? rows * idx_w * sizeof(uint16_t) : 0u }, { (void **)&state->index_query, indexer ? rows * c->index_heads * c->index_dim * sizeof(uint16_t) : 0u },
		{ (void **)&state->index_key, indexer ? rows * c->index_dim * sizeof(uint16_t) : 0u }, { (void **)&state->index_scores, indexer ? rows * state->index_local_stride * sizeof(float) : 0u },
		{ (void **)&state->index_local_selected, indexer ? rows * idx_blk * sizeof(uint32_t) : 0u }, { (void **)&state->index_candidates, indexer ? rows * idx_blk * sizeof(uint64_t) : 0u },
		{ (void **)&state->index_gathered, indexer ? (uint64_t)base->tp_degree * rows * idx_blk * sizeof(uint64_t) : 0u },
		{ (void **)&state->index_mask, indexer ? rows * state->index_mask_words * sizeof(uint32_t) : 0u },
	};
	b = CUDA_STAGE_PLACE(attn_group, sb); if ( b > scratch ) scratch = b;
	const CudaStageSlice hc_ple[] = {
		{ (void **)&state->hc_normed, hyper ? rows * res_w * sizeof(uint16_t) : 0u }, { (void **)&state->hc_low, hyper ? rows * c->hc_low_rank * sizeof(uint16_t) : 0u },
		{ (void **)&state->hc_up, hyper ? rows * res_w * sizeof(uint16_t) : 0u }, { (void **)&state->ple_ids, ple ? rows * ple_cols * sizeof(int64_t) : 0u },
		{ (void **)&state->ple_embed, ple ? width : 0u }, { (void **)&state->ple_key, ple ? rows * res_w * sizeof(uint16_t) : 0u },
		{ (void **)&state->ple_query, ple && !fused_ple ? rows * res_w * sizeof(uint16_t) : 0u }, { (void **)&state->ple_value, ple ? width : 0u },
		{ (void **)&state->ple_gated, ple ? rows * res_w * sizeof(uint16_t) : 0u }, { (void **)&state->ple_conv_in, ple ? rows * res_w * sizeof(uint16_t) : 0u },
		{ (void **)&state->ple_conv_out, ple ? rows * res_w * sizeof(uint16_t) : 0u },
	};
	b = CUDA_STAGE_PLACE(hc_ple, sb); if ( b > scratch ) scratch = b;
	if ( base_ptr != 0 && c->tp_degree == 1u ) { state->attn_gathered = state->attn_local; state->received = state->send; state->merged_gate = 0; }
	return fixed + scratch;
}

static inline void QwenReleaseFn(void *model)
{
	QwenHybridState *s = (QwenHybridState *)model;
	if ( s->dump != 0 ) fclose(s->dump);
	free(s->dump_rows); free(s->dump_positions);
}

static inline SparkStatus QwenConfigFn(void *model, const SparkStageRunnerConfiguration *configuration)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(state);
	const CudaStagePackCheck base[] = {
		{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", c->hidden },
		{ "layers", c->layers }, { "vocab_rows", c->vocab / configuration->tp_degree }
	};
	SparkStatus status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, base);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( c->moe != 0u )
	{
		const uint32_t expected_first = configuration->tp_rank * c->local_experts;
		const CudaStagePackCheck moe[] = { { "experts", c->experts }, { "local_experts", c->local_experts }, { "expert_first", expected_first }, { "top_k", c->top_k } };
		status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, moe);
		if ( status != SPARK_STATUS_OK ) return status;
		state->expert_first = expected_first;
	}
	else if ( SparkNamedPackConfigU32(&state->pack.pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK || state->ffn_rows == 0u || state->ffn_rows % QH_SCALE_K != 0u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( QwenIsHyper(c) )
	{
		const CudaStagePackCheck hc[] = { { "hc_streams", c->streams }, { "hc_lowrank", c->hc_low_rank }, { "shared_rows", c->shared_rows } };
		status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, hc);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	if ( QwenIsPle(c) )
	{
		const CudaStagePackCheck ple[] = { { "ple_layer", c->ple_layer }, { "ple_eos", c->ple_eos } };
		const CudaStagePackValue tbl[] = { { "ple_table_first", &state->ple_table_first }, { "ple_table_rows", &state->ple_table_rows } };
		status = CUDA_STAGE_PACK_EXPECT(c->tag, &state->pack.pack, ple);
		if ( status != SPARK_STATUS_OK ) return status;
		if ( CUDA_STAGE_PACK_VALUES(&state->pack.pack, tbl) != SPARK_STATUS_OK || state->ple_table_rows == 0u ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenShapeFn(void *model)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const CudaStageState *base = QwenBaseC(state);
	const QwenHybridConfig *c = QwenCfg(state);
	state->gdn_heads = c->gdn_value_heads / base->tp_degree;
	state->gdn_qk = c->gdn_key_heads / base->tp_degree * QH_KEY_DIM;
	state->gdn_v = state->gdn_heads * QH_VALUE_DIM;
	state->gdn_channels = 2u * state->gdn_qk + state->gdn_v;
	state->attn_rows = QwenQkvWidth(c) / base->tp_degree;
	state->attn_width = QwenQWidth(c) / base->tp_degree;
	state->gdn_state_bytes = (uint64_t)state->gdn_heads * QH_KEY_DIM * QH_VALUE_DIM * sizeof(float);
	state->gdn_window_bytes = (uint64_t)state->gdn_channels * QH_CONV * sizeof(uint16_t);
	state->ple_window_bytes = QwenIsPle(c) ? (uint64_t)QwenResidual(c) * QwenPleSpan(c) * sizeof(uint16_t) : 0u;
	if ( QwenIsIndexer(c) )
	{
		SparkKvShard shard = { base->tp_degree, base->tp_rank, 1u };
		const uint32_t blocks = state->max_positions / c->index_ratio, idx_blk = QwenIndexBlocks(c);
		const uint32_t local = ((SparkKvShardGatherKeys(shard, blocks) + 63u) / 64u) * 64u, global = ((blocks + 63u) / 64u) * 64u;
		state->index_local_stride = local > idx_blk ? local : idx_blk;
		state->index_global_stride = global > idx_blk ? global : idx_blk;
		state->index_mask_words = state->index_global_stride / 32u;
	}
	state->record_stride = CudaStageRecordStride(base->max_rows, LmGqaShardRecordFloats(c->heads, c->head_dim, base->tp_degree), c->hidden);
	if ( c->tp_degree == 1u && !QwenIsIndexer(c) && c->head_dim == 256u && (c->heads % c->kv_heads) == 0u )
	{
		const uint32_t sr = base->max_rows < 64u ? base->max_rows : 64u;
		state->split_gqa_floats = (uint64_t)sr * QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u);
	}
	else state->split_gqa_floats = 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrepareFn(void *model, const SparkStageRunnerConfiguration *configuration)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(state);
	for ( uint32_t i = 0u; i < c->layers; ++i ) state->tap_output[i] = -1;
#ifdef DEBUG
	if ( c->dump_env != 0 && getenv(c->dump_env) != 0 )
	{
		const CudaStageState *base = QwenBaseC(state);
		state->dump = fopen(getenv(c->dump_env), "wb");
		state->dump_rows = (uint16_t *)malloc((size_t)base->max_rows * (QwenResidual(c) + c->hidden) * sizeof(uint16_t));
		state->dump_positions = (uint32_t *)malloc((size_t)base->max_rows * sizeof(uint32_t));
		if ( state->dump == 0 || state->dump_rows == 0 || state->dump_positions == 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fprintf(stderr, "%s: this rank dumps every layer's residual and sublayer output to %s (debug; graphs off)\n", c->tag, getenv(c->dump_env));
	}
#endif
	if ( configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && c->moe == 0u ) { state->linear_bytes = 1u; state->linear_kind = "fp8_e4m3"; }
	else if ( configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ) { state->linear_bytes = 2u; state->linear_kind = "bf16"; }
	else { fprintf(stderr, "%s: linear weight codec %u is not supported by this model\n", c->tag, configuration->linear_weight_codec); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	state->max_positions = configuration->kv_pages_per_sequence * c->page_slots;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenHeadFn(void *model, SparkStageRunnerModelGeometry *geometry)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(state);
	geometry->tree_verify = QwenTreeVerify(c) ? 1u : 0u;
	geometry->graph_ignores_gather = 0u;
	geometry->head_prenormed = QwenIsHyper(c) ? 1u : 0u;
	return CudaStageHeadRangesC(c->tag, &state->pack.pack, geometry, false, QwenIsHyper(c));
}

static inline void QwenLinearTensors(const QwenHybridState *state, CudaStageTensors *t, const char *name, const uint8_t **field, const float **scale_field, uint64_t rows, uint64_t columns)
{
	CudaStageTensorsAdd(t, name, state->linear_kind, rows * columns * state->linear_bytes, (const void **)field, 0u);
	*scale_field = 0;
	if ( state->linear_bytes == 1u )
		CudaStageTensorsAddScaled(t, name, ".scale", "f32", rows * ((columns + QH_SCALE_K - 1u) / QH_SCALE_K) * sizeof(float), (const void **)scale_field, 0u);
}

static inline void QwenExpertTensors(const QwenHybridConfig *c, CudaStageTensors *t, const char *name, const uint8_t **field, const uint8_t **scale_field, uint64_t rows, uint64_t columns)
{
	const bool scaled = LmWeightCodecScaleEncodingC(c->expert_codec) != LM_SCALE_ENCODING_NONE;
	CudaStageTensorsAdd(t, name, scaled ? "nvfp4_e2m1" : "bf16", SparkWeightCodecPayloadBytes(c->expert_codec, c->local_experts * rows, columns), (const void **)field, 0u);
	*scale_field = 0;
	if ( scaled )
		CudaStageTensorsAddScaled(t, name, ".scale", "ue4m3_f32_global", SparkWeightCodecScaleBytes(c->expert_codec, c->local_experts, rows, columns), (const void **)scale_field, 0u);
}

static inline SparkStatus QwenGlobalTensorsFn(void *model, CudaStageTensors *t)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(state);
	if ( QwenIsHyper(c) )
	{
		const uint64_t res_w = QwenResidual(c);
		CudaStageTensorsAdd(t, "final_hc_norm", "f32", res_w * sizeof(float), (const void **)&state->final_hc_norm, 0u);
		CudaStageTensorsAdd(t, "final_hc_down", "bf16", (uint64_t)c->hc_low_rank * res_w * sizeof(uint16_t), (const void **)&state->final_hc_down, 0u);
		CudaStageTensorsAdd(t, "final_hc_up", "bf16", res_w * c->hc_low_rank * sizeof(uint16_t), (const void **)&state->final_hc_up, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(state);
	QwenHybridLayer *layer = &state->layers[index];
	const bool attn = QwenIsAttn(c, index), hyper = QwenIsHyper(c);
	const uint64_t res_w = QwenResidual(c);
	if ( c->moe != 0u )
	{
		CudaStageTensorsAdd(t, "moe_router", "bf16", (uint64_t)c->experts * c->hidden * sizeof(uint16_t), (const void **)&layer->moe_router, 0u);
		QwenExpertTensors(c, t, "moe_w1", &layer->moe_w1, &layer->moe_w1_scale, c->moe_inter, c->hidden);
		QwenExpertTensors(c, t, "moe_w3", &layer->moe_w3, &layer->moe_w3_scale, c->moe_inter, c->hidden);
		QwenExpertTensors(c, t, "moe_w2", &layer->moe_w2, &layer->moe_w2_scale, c->hidden, c->moe_inter);
		CudaStageTensorsAdd(t, "moe_shared_gate_up", "bf16", (uint64_t)2u * c->shared_rows * c->hidden * sizeof(uint16_t), (const void **)&layer->moe_shared_gate_up, 0u);
		CudaStageTensorsAdd(t, "moe_shared_down", "bf16", (uint64_t)c->hidden * c->shared_rows * sizeof(uint16_t), (const void **)&layer->moe_shared_down, 0u);
		CudaStageTensorsAdd(t, "moe_shared_gate", "bf16", (uint64_t)c->hidden * sizeof(uint16_t), (const void **)&layer->moe_shared_gate, 0u);
	}
	else
	{
		QwenLinearTensors(state, t, "ffn_gate_up", &layer->ffn_gate_up, &layer->ffn_gate_up_scale, 2u * state->ffn_rows, c->hidden);
		QwenLinearTensors(state, t, "ffn_down", &layer->ffn_down, &layer->ffn_down_scale, c->hidden, state->ffn_rows);
	}
	if ( attn )
	{
		QwenLinearTensors(state, t, "attn_qkv", &layer->mix_weight, &layer->mix_scale, QwenQkvWidth(c) / c->tp_degree, c->hidden);
		QwenLinearTensors(state, t, "attn_out", &layer->out_weight, &layer->out_scale, c->hidden, QwenQWidth(c) / c->tp_degree);
	}
	else
	{
		QwenLinearTensors(state, t, "gdn_qkvz", &layer->mix_weight, &layer->mix_scale, 2u * state->gdn_qk + 2u * state->gdn_v, c->hidden);
		QwenLinearTensors(state, t, "gdn_out", &layer->out_weight, &layer->out_scale, c->hidden, state->gdn_v);
	}
	if ( !hyper )
	{
		CudaStageTensorsAdd(t, "input_norm", "f32", (uint64_t)c->hidden * sizeof(float), (const void **)&layer->input_norm, 0u);
		CudaStageTensorsAdd(t, "post_norm", "f32", (uint64_t)c->hidden * sizeof(float), (const void **)&layer->post_norm, 0u);
	}
	for ( uint32_t part = 0u; part < 2u && hyper; ++part )
	{
		const char *p = part == 0u ? "attn_hc_" : "mlp_hc_";
		char nm[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		snprintf(nm, sizeof(nm), "%snorm", p); CudaStageTensorsAdd(t, nm, "f32", res_w * sizeof(float), (const void **)&layer->hc_norm[part], 0u);
		snprintf(nm, sizeof(nm), "%sdown", p); CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)c->hc_low_rank * res_w * sizeof(uint16_t), (const void **)&layer->hc_down[part], 0u);
		snprintf(nm, sizeof(nm), "%sup", p); CudaStageTensorsAdd(t, nm, "bf16", res_w * c->hc_low_rank * sizeof(uint16_t), (const void **)&layer->hc_up[part], 0u);
		snprintf(nm, sizeof(nm), "%sinject", p); CudaStageTensorsAdd(t, nm, "bf16", (uint64_t)c->streams * res_w * sizeof(uint16_t), (const void **)&layer->hc_inject[part], 0u);
	}
	if ( QwenIsPle(c) && index == c->ple_layer )
	{
		const uint64_t ple_cols = QwenPleColumns(c);
		CudaStageTensorsAdd(t, "ple_key", "bf16", res_w * c->hidden * sizeof(uint16_t), (const void **)&state->ple_key_weight, 0u);
		CudaStageTensorsAdd(t, "ple_value", "bf16", (uint64_t)c->hidden * c->hidden * sizeof(uint16_t), (const void **)&state->ple_value_weight, 0u);
		CudaStageTensorsAdd(t, "ple_norm_key", "f32", res_w * sizeof(float), (const void **)&state->ple_norm_key, 0u);
		CudaStageTensorsAdd(t, "ple_norm_query", "f32", res_w * sizeof(float), (const void **)&state->ple_norm_query, 0u);
		CudaStageTensorsAdd(t, "ple_norm_conv", "f32", res_w * sizeof(float), (const void **)&state->ple_norm_conv, 0u);
		CudaStageTensorsAdd(t, "ple_conv", "bf16", res_w * c->ple_conv * sizeof(uint16_t), (const void **)&state->ple_conv_weight, 0u);
		if ( c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16 )
		{
			state->ple_table_scale = 0;
			CudaStageTensorsAdd(t, "ple_table", "bf16", (uint64_t)state->ple_table_rows * c->ple_head_dim * 2u, (const void **)&state->ple_table, 0u);
		}
		else
		{
			CudaStageTensorsAdd(t, "ple_table", "fp8_e4m3", (uint64_t)state->ple_table_rows * c->ple_head_dim, (const void **)&state->ple_table, 0u);
			CudaStageTensorsAdd(t, "ple_table_scale", "f32", sizeof(float), (const void **)&state->ple_table_scale, 0u);
		}
		CudaStageTensorsAdd(t, "ple_multipliers", "i64", (uint64_t)(c->ple_orders + 1u) * sizeof(int64_t), (const void **)&state->ple_multipliers, 0u);
		CudaStageTensorsAdd(t, "ple_vocab_sizes", "i64", ple_cols * sizeof(int64_t), (const void **)&state->ple_vocab_sizes, 0u);
		CudaStageTensorsAdd(t, "ple_offsets", "i64", ple_cols * sizeof(int64_t), (const void **)&state->ple_offsets, 0u);
	}
	if ( attn )
	{
		CudaStageTensorsAdd(t, "attn_q_norm", "f32", (uint64_t)c->head_dim * sizeof(float), (const void **)&layer->q_norm, 0u);
		CudaStageTensorsAdd(t, "attn_k_norm", "f32", (uint64_t)c->head_dim * sizeof(float), (const void **)&layer->k_norm, 0u);
		if ( QwenIsIndexer(c) )
		{
			CudaStageTensorsAdd(t, "attn_index_qk", "bf16", (uint64_t)QwenIndexWidth(c) * c->hidden * sizeof(uint16_t), (const void **)&layer->index_qk, 0u);
			CudaStageTensorsAdd(t, "attn_index_q_norm", "f32", (uint64_t)c->index_dim * sizeof(float), (const void **)&layer->index_q_norm, 0u);
			CudaStageTensorsAdd(t, "attn_index_k_norm", "f32", (uint64_t)c->index_dim * sizeof(float), (const void **)&layer->index_k_norm, 0u);
		}
	}
	else
	{
		CudaStageTensorsAdd(t, "gdn_ba", "bf16", (uint64_t)2u * state->gdn_heads * c->hidden * sizeof(uint16_t), (const void **)&layer->gdn_ba, 0u);
		CudaStageTensorsAdd(t, "gdn_conv", "bf16", (uint64_t)state->gdn_channels * QH_CONV * sizeof(uint16_t), (const void **)&layer->gdn_conv, 0u);
		CudaStageTensorsAdd(t, "gdn_norm", "bf16", (uint64_t)QH_VALUE_DIM * sizeof(uint16_t), (const void **)&layer->gdn_norm, 0u);
		CudaStageTensorsAdd(t, "gdn_a_log", "f32", (uint64_t)state->gdn_heads * sizeof(float), (const void **)&layer->gdn_a_log, 0u);
		CudaStageTensorsAdd(t, "gdn_dt_bias", "f32", (uint64_t)state->gdn_heads * sizeof(float), (const void **)&layer->gdn_dt_bias, 0u);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenArrangeFn(void *model)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(state);
	uint32_t rec = 0u, att = 0u;
	for ( uint32_t i = 0u; i < c->layers; ++i )
		if ( QwenIsAttn(c, i) ) state->layers[i].kv_index = att++;
		else state->layers[i].recurrent_index = rec++;
	return SPARK_STATUS_OK;
}

static inline uint32_t QwenLaneReadyFn(const void *model)
{
	const QwenHybridState *s = (const QwenHybridState *)model;
	return QwenBaseC(s)->lane_arena != 0 && s->dump == 0 ? 1u : 0u;
}

static inline SparkStatus QwenLaneAdmitFn(void *model, const SparkStageRunnerStep *step) { (void)model; (void)step; return SPARK_STATUS_OK; }

static inline uint32_t QwenRecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const QwenHybridState *s = (const QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t n = 0u;
	parts[n].pool = s->gdn_state; parts[n].width = s->gdn_state_bytes; parts[n].layers = QwenGdnLayers(c); ++n;
	parts[n].pool = (uint8_t *)s->gdn_window; parts[n].width = s->gdn_window_bytes; parts[n].layers = QwenGdnLayers(c); ++n;
	if ( QwenIsPle(c) )
	{
		parts[n].pool = (uint8_t *)s->ple_window; parts[n].width = s->ple_window_bytes; parts[n].layers = 1u; ++n;
		parts[n].pool = (uint8_t *)s->ple_history; parts[n].width = QH_PLE_HISTORY * sizeof(int32_t); parts[n].layers = 1u; ++n;
	}
	if ( QwenIsIndexer(c) )
	{
		parts[n].pool = (uint8_t *)s->index_tail; parts[n].width = (uint64_t)QwenIndexTail(c) * c->index_dim * sizeof(uint16_t); parts[n].layers = QwenAttnLayers(c); ++n;
	}
	return n;
}

static inline uint32_t QwenReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const QwenHybridState *s = (const QwenHybridState *)model;
	return CudaStageStandardReport(QwenBaseC(s), fields, s->ffn_rows, s->expert_first);
}

static inline void QwenLaneSharedCopy(void *to, const void *from)
{
	QwenHybridState *d = (QwenHybridState *)to;
	const QwenHybridState *s = (const QwenHybridState *)from;
	d->gdn_state = s->gdn_state; d->gdn_window = s->gdn_window; d->ple_window = s->ple_window;
	d->ple_history = s->ple_history; d->index_tail = s->index_tail; d->pack.base.kv_error = s->pack.base.kv_error;
}

static inline SparkStatus QwenTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	QwenHybridState *s = (QwenHybridState *)model;
	if ( s == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const QwenHybridConfig *c = QwenCfg(s);
	if ( QwenIsHyper(c) )
	{
		fprintf(stderr, "%s: taps refused: a layer output here is several hyper-connection streams, not one residual row\n", c->tag);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return CudaStageTapPlanApplyC(c->tag, "a layer output is its residual after the feed-forward add", plan, s->tap_output, c->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t QwenGraphKey(void *model, const SparkStageRunnerStep *step)
{
	const QwenHybridState *s = (const QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(s);
	if ( s->dump != 0 ) return 0u;
	if ( step->commit == 0u && step->last_rows_only == 0u && step->sequences == 1u && step->rows > 1u && step->rows <= c->verify_rows )
		return step->tree != 0u && !QwenTreeVerify(c) ? 0u : 2u;
	return 1u;
}

static inline SparkStatus QwenKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	QwenHybridState *state = (QwenHybridState *)model;
	const CudaStageState *base = QwenBaseC(state);
	const QwenHybridConfig *c = QwenCfg(state);
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	SparkStatus status = SPARK_STATUS_OK;
	if ( c->verify_rows == 0u || kept == 0 || step->commit != 0u || step->rows == 0u || step->rows > c->verify_rows ||
		step->sequences == 0u || step->sequences > base->slots || (QwenIsPle(c) && step->token_ids == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u && (!QwenTreeVerify(c) || step->sequences != 1u || step->slots == 0 || step->sequence_row_indices == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t slot_bytes = QwenKvSlotBytes(c), kv_w = QwenKvWidth(c), idx_tail = QwenIndexTail(c);
	for ( uint32_t i = 0u; i < c->layers && status == SPARK_STATUS_OK; ++i )
	{
		const QwenHybridLayer *layer = &state->layers[i];
		const uint64_t replay = (uint64_t)layer->recurrent_index * c->verify_rows;
		if ( QwenIsAttn(c, i) )
		{
			if ( QwenIsIndexer(c) )
			{
				if ( QwenSkl2_index_tail_128(step->sequences, 1u, 1u, 0u, 1u, stream, state->replay_index + (uint64_t)layer->kv_index * c->verify_rows * c->index_dim,
					state->index_tail + (uint64_t)layer->kv_index * base->slots * idx_tail * c->index_dim, step->positions,
					step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, 1u, kept, c->index_dim, c->index_ratio) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				status = CudaStageLaunched();
			}
			else if ( step->tree != 0u )
			{
				CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
				(void)LmKvShardPathMoveLaunchC(state->kv_views[layer->kv_index], step->sequence_of_row, step->sequence_row_indices, kept, step->slots,
					c->verify_rows, 2u * kv_w, c->page_slots, c->page_slots * slot_bytes, slot_bytes, stream);
				CudaStageRowState(base, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
				status = CudaStageLaunched();
			}
			continue;
		}
		status = QwenGdnRecur(state, layer, step, state->replay_qkv + replay * state->gdn_channels, state->replay_ba + replay * 2u * state->gdn_heads, kept, 1u, stream, 0u, (uint16_t *)0);
	}
	if ( QwenIsPle(c) && status == SPARK_STATUS_OK ) status = QwenPleRecur(state, step, state->replay_ple, kept, 1u, stream);
	return status;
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
	spec->lane_ready = QwenLaneReadyFn; spec->lane_admit = QwenLaneAdmitFn; spec->lane_shared_copy = QwenLaneSharedCopy;
}

#define QWEN_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN, CHUNK_ROWS_VAL, HAS_LANES_VAL, HAS_KEEP_VAL) \
	static SparkStatus PREFIX##Open(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom) \
	{ \
		static CudaStageKvViewDesc kv[2]; \
		static SparkGpuStageSpec spec; \
		QwenInitSpec(kv, &spec, &(CFG)); \
		return SparkGpuStageOpen(&spec, req, model, geom); \
	} \
	const SparkStageRunnerModelInterface *INTERFACE_FN(void) \
	{ \
		static const SparkStageRunnerModelInterface kInterface = \
		{ \
			SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, TAG_STR, NAME_STR, "official", PREFIX##Open, SparkGpuStageDenseManifest, \
			SparkGpuStageBind, SparkGpuStageClose, QwenStep, SparkGpuStageUnsupportedSideband, SparkGpuStageAttachKv, \
			SparkGpuStageRecurrentCopy, SparkGpuStageResetSlot, SparkGpuStageProbeBuffers, SparkGpuStageReport, \
			QwenGraphKey, (HAS_LANES_VAL) ? SparkGpuStageLane : 0, (HAS_KEEP_VAL) ? QwenKeepRows : 0, QwenTapPlan, 0, 0, 0, \
			QwenStepBegin, 0, QwenStepLayer, 0, QwenStepEnd, (uint32_t)sizeof(QwenHybridFrame), (CHUNK_ROWS_VAL), 0 \
		}; \
		return &kInterface; \
	}
