#pragma once

#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "inference/kernels/attn.h"
#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_expert_planes.h"
#include "sparkpipe/spark_glm5_next_index_cp.h"
#include "sparkpipe/spark_glm5_next_kv_shard.h"
#include "sparkpipe/spark_glm5_next_family.h"
#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_glm5_next_stagepack.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_glm5next_embedded.h"

#define G5N_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define G5N_HIDDEN SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION
#define G5N_LAYERS SPARK_GLM5_NEXT_MODEL_LAYER_COUNT
#define G5N_VOCAB SPARK_GLM5_NEXT_MODEL_OUTPUT_VOCAB_COUNT
#define G5N_EPS SPARK_GLM5_NEXT_MODEL_RMS_NORM_EPSILON
#define G5N_SWIGLU_LIMIT SPARK_GLM5_NEXT_MODEL_SWIGLU_LIMIT
#define G5N_FIRST_ROUTED SPARK_GLM5_NEXT_MODEL_FIRST_ROUTED_LAYER
#define G5N_HEADS SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT
#define G5N_LATENT SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION
#define G5N_NOPE SPARK_GLM5_NEXT_MODEL_MLA_QK_NOPE_HEAD_DIMENSION
#define G5N_VALUE SPARK_GLM5_NEXT_MODEL_MLA_VALUE_HEAD_DIMENSION
#define G5N_QA SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION
#define G5N_QK_SCALE SPARK_GLM5_NEXT_MODEL_MLA_QK_SCALE
#define G5N_SELECTED SPARK_GLM5_NEXT_MODEL_INDEX_TOP_K
#define G5N_INDEX_HEADS SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_COUNT
#define G5N_INDEX_DIM SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION
#define G5N_INDEX_QUERY SPARK_GLM5_NEXT_MODEL_INDEX_QUERY_DIMENSION
#define G5N_INDEX_PACKED SPARK_GLM5_NEXT_MODEL_INDEX_PACKED_TOKEN_DIMENSION
#define G5N_INDEX_WIDTH SPARK_GLM5_NEXT_MODEL_INDEX_OUTPUT_WIDTH
#define G5N_KPOOL SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL
#define G5N_KDA_HEADS SPARK_GLM5_NEXT_MODEL_KDA_HEAD_COUNT
#define G5N_KDA_KEY SPARK_GLM5_NEXT_MODEL_KDA_HEAD_KEY_DIMENSION
#define G5N_KDA_VALUE SPARK_GLM5_NEXT_MODEL_KDA_HEAD_VALUE_DIMENSION
#define G5N_KDA_CONV SPARK_GLM5_NEXT_MODEL_KDA_CONV_KERNEL
#define G5N_KDA_LOW_RANK SPARK_GLM5_NEXT_MODEL_KDA_LOW_RANK_GATE_BOTTLENECK
#define G5N_KDA_GATE_LOWER SPARK_GLM5_NEXT_MODEL_KDA_GATE_LOWER_BOUND
#define G5N_HC SPARK_GLM5_NEXT_MODEL_HC_MULT
#define G5N_HC_MIX SPARK_GLM5_NEXT_MODEL_HC_MIX_DIMENSION
#define G5N_HC_FLAT (G5N_HC * G5N_HIDDEN)
#define G5N_EXPERTS SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT
#define G5N_TOP_K SPARK_GLM5_NEXT_MODEL_MOE_TOP_K
#define G5N_EXPERT_INTER SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION
#define G5N_DENSE_INTER SPARK_GLM5_NEXT_MODEL_DENSE_INTERMEDIATE_DIMENSION
#define G5N_ROUTED_SCALE SPARK_GLM5_NEXT_MODEL_MOE_ROUTED_SCALING_FACTOR
#define G5N_PAGE_SLOTS SPARK_GLM5_NEXT_MODEL_KV_PAGE_SLOTS
#define G5N_DSA_LAYERS SPARK_GLM5_NEXT_MODEL_DSA_LAYER_COUNT
#define G5N_KDA_LAYERS SPARK_GLM5_NEXT_MODEL_KDA_LAYER_COUNT
#define G5N_KV_SLOT_BYTES SPARK_GLM5_NEXT_MODEL_KV_SLOT_BYTES
#define G5N_KV_PAGE_BYTES (G5N_KV_SLOT_BYTES * G5N_PAGE_SLOTS)
#define G5N_INDEX_KV_SLOT_BYTES (G5N_INDEX_PACKED * 2u)
#define G5N_INDEX_KV_PAGE_BYTES (G5N_INDEX_KV_SLOT_BYTES * G5N_PAGE_SLOTS)
#define G5N_THREADS 256u
#define G5N_TILE_N 128u
#define G5N_STREAM_EXPERT_ROWS 256u
#define G5N_STREAM_EXPERT_W2_ROWS 128u
#define G5N_POOL_BLOCK_POOLS 32u
#define G5N_POOL_BLOCK_ROWS 16u
#define G5N_POOL_ROWS_MIN 64u
#define G5N_KDA_WY_C 32u
#define G5N_NO_ORDINAL 0xffffffffu
#define G5N_SCRATCH_FIELDS 64u
#define G5N_LANE_ROWS 1024u

G5N_STATIC_ASSERT(SPARK_GLM5_NEXT_MODEL_MLA_QK_ROPE_HEAD_DIMENSION == 0u, "latent slot carries no rope");
G5N_STATIC_ASSERT(G5N_HC == 4u && G5N_HC_MIX == 24u, "HC site is 4 streams");
G5N_STATIC_ASSERT(G5N_THREADS == 256u, "HC site runs stage block size");
G5N_STATIC_ASSERT(G5N_HIDDEN % 64u == 0u && G5N_QA % 64u == 0u, "BF16 K tiles");
G5N_STATIC_ASSERT(G5N_KDA_KEY == G5N_KDA_VALUE, "KDA q k v width");
G5N_STATIC_ASSERT(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");
G5N_STATIC_ASSERT((G5N_STREAM_EXPERT_ROWS - 1u) * G5N_TOP_K <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * G5N_EXPERTS, "grouped skinny bound");
G5N_STATIC_ASSERT(G5N_HIDDEN % LM_MOE_FINALIZE_ADD_ELEMENTS == 0u, "finalize alignment");

typedef struct Glm5NextConfig { uint32_t tp_degree, expert_codec, verify_rows; const char *tag, *weightd_model, *weightd_revision, *report_tag; } Glm5NextConfig;
typedef struct Glm5NextMultipartDesc { const void *w[5]; void *d[5]; uint32_t n[5], tile_end[4], pad; } Glm5NextMultipartDesc;
G5N_STATIC_ASSERT(sizeof(Glm5NextMultipartDesc) == 120u, "Glm5NextMultipartDesc matches skl2 blob[120, 8]");

typedef struct Glm5NextLayerWeights
{
	const void *attn_norm, *q_a, *q_a_norm, *q_b, *kv_a, *kv_a_norm, *kv_b_key, *kv_b_value, *attn_output, *post_attn_norm;
	const void *index_q, *index_k, *index_head, *index_norm_weight, *index_norm_bias, *index_compress_ape, *index_compress_gate;
	const void *dense_gate_up, *dense_down, *router, *shared_gate_up, *shared_down;
	const float *router_correction, *kda_decay_bias, *kda_head_log_scale;
	const void *kda_qkv_beta, *kda_decay_gate_down, *kda_decay_up, *kda_gate_up, *kda_q_conv, *kda_k_conv, *kda_v_conv, *kda_out_norm, *kda_out;
	const void *hc_attn_fn, *hc_attn_base, *hc_attn_scale, *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
	uint64_t expert_w1_offset, expert_w1_scale_offset, expert_w2_offset, expert_w2_scale_offset, seen;
	uint32_t kda_ordinal, dsa_ordinal;
} Glm5NextLayerWeights;

typedef struct Glm5NextLayerBuffers
{
	const Glm5NextLayerWeights *w;
	uint32_t layer_index, tp_rank, attn_heads, q_b_rows, attn_output_columns, dense_gate_up_rows, dense_intermediate;
	uint32_t expert_w1_rows, expert_intermediate, shared_gate_up_rows, shared_intermediate, kda_heads, row_invariant, prenormed;
	const void *kv_b_key, *kv_b_value, *expert_w1_weight, *expert_w1_scale, *expert_w2_weight, *expert_w2_scale;
	uint16_t *hidden_bf16, *normed_bf16, *q_compressed_bf16, *q_bf16, *query_latent_bf16;
	uint16_t *index_query_bf16, *index_key_bf16, *index_head_weight_bf16, *index_gate_bf16, *index_packed_bf16;
	uint16_t *kv_slot_bf16, *attention_latent_bf16, *attention_value_bf16, *attention_out_bf16, *gate_up_bf16, *intermediate_bf16, *expert_out_bf16, *shared_out_bf16;
	float *router_logits, *selection_scores, *route_weight;
	uint32_t *selected_pools, *selected_positions, *route_expert, *route_source_token, *route_packed_row, *route_fault, *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
	uint16_t *fused_qkvb_bf16, *fused_decay_gate_bf16, *kda_decay_latent_bf16, *kda_beta_logit, *kda_gate_bf16, *kda_gate_latent_bf16, *kda_decay_logit_bf16;
	float *kda_retention, *kda_write_gate, *kda_snapshots;
	uint8_t *kda_state_pool;
	uint32_t kda_state_slot_bytes;
	uint16_t *kda_q_window, *kda_k_window, *kda_v_window, *kda_q_input, *kda_k_input, *kda_v_input;
	const uint32_t *kda_state_index, *sequence_row_begin, *sequence_row_indices;
	float *hc_mixes_f32, *hc_pre_f32, *hc_post_f32, *hc_comb_f32;
	uint16_t *hc_collapsed_bf16, *hc_snapshot_bf16, *shard_query_gathered_bf16;
	LmKvShardView cache, index_cache;
	uint64_t shard_query_stride, shard_partial_stride;
	float *shard_partials_f32, *shard_partials_received_f32;
	const uint32_t *sequence_of_row, *context_length, *positions, *slots, *fork_positions, *slot_offsets, *parent_rows, *state_loads, *state_saves;
	uint32_t index_owner_rank, index_owner_degree, single_sequence, prefill_unified, prefill_wave;
	float *index_local_scores;
	const float *index_gathered_scores;
} Glm5NextLayerBuffers;

typedef struct Glm5NextModelState
{
	CudaStageState base;
	const Glm5NextConfig *cfg;
	uint32_t context_capacity, collective_capacity, entry_count, verify_rows;
	uint64_t file_bytes, global_seen, final_norm_offset, kda_state_slot_bytes, kda_window_slot_bytes, steps, prefill_rows, tap_stride;
	Glm5NextPackEntry *entries;
	Glm5NextLayerWeights layers[G5N_LAYERS];
	const void *final_norm;
	uint64_t expert_w1_offset[G5N_LAYERS], expert_w2_offset[G5N_LAYERS];
	uint8_t *kda_state, *kda_windows;
	uint16_t *replay_inputs, *streams, *snapshot, *normed, *collapsed, *streams_mean, *tap_slab;
	float *replay_retention, *replay_write_gate, *kda_snapshots, *hc_mixes, *hc_pre, *hc_post, *hc_comb;
	LmKvShardView latent_views[G5N_DSA_LAYERS], index_views[G5N_DSA_LAYERS];
	uint16_t *q_compressed, *q, *query_latent, *index_query, *index_key, *index_head_weight, *index_gate, *index_packed;
	uint32_t *selected_pools, *selected_positions, *route_expert, *route_source_token, *route_packed_row;
	uint32_t *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2, *gather_seq, *gather_offset, *gather_prior_ctx;
	float *selection_scores, *index_local_scores, *index_gathered_scores, *kda_retention, *kda_write_gate, *router_logits, *route_weight;
	uint16_t *fused_qkvb, *fused_decay_gate, *kda_decay_latent, *kda_gate_latent, *kda_beta_logit, *kda_gate, *kda_decay_logit;
	uint16_t *kv_slot, *attention_latent, *attention_value, *attention_out, *gate_up, *intermediate, *expert_out, *shared_out, *shard_query_gathered;
	float *shard_partials, *shard_partials_received;
	struct Glm5NextModelState *lane_scratch;
	int16_t tap_output[G5N_LAYERS];
} Glm5NextModelState;

typedef struct Glm5NextFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; uint32_t context, post_pending, stream_bank; Glm5NextLayerBuffers b; } Glm5NextFrame;

static inline uint32_t Glm5NextIndexKeep(void) { return G5N_SELECTED / G5N_KPOOL; }
static inline uint32_t Glm5NextIndexCandidates(uint32_t rows, uint32_t ls) { return rows >= G5N_POOL_ROWS_MIN && ls > 2u * Glm5NextIndexKeep() ? 1u : 0u; }
static inline uint32_t Glm5NextLocalStride(const Glm5NextModelState *s, uint32_t ctx) { return SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(ctx), s->base.tp_degree); }
static inline int32_t Glm5NextLaunched(void) { if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); return LM_LAUNCH_OK; }

static inline int32_t Glm5NextExactLinearLaunch(const uint16_t *act, const void *w, uint16_t *ob, float *of, uint32_t rows, uint32_t k, uint32_t n, uint32_t allow_split, SparkGpuStream stream)
{
	const uint32_t ch = k >> 3u, f32 = of != 0 ? 1u : 0u;
	SparkGpuError e;
	LmWeightPrefetchNote(stream, w, (uint64_t)n * k * sizeof(uint16_t));
	if ( allow_split && n <= LM_SKINNY_SPLIT_MAX_OUTPUTS && ch >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
		e = Glm5NextSkl2_g5n_exact_split_linear_256((n + 3u) / 4u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, f32);
	else if ( ch >= 32u ) e = Glm5NextSkl2_g5n_exact_linear_l32_r8((n + 3u) / 4u, (rows + 63u) / 64u, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, f32);
	else if ( ch >= 16u ) e = Glm5NextSkl2_g5n_exact_linear_l16_r4((n + 3u) / 4u, (rows + 63u) / 64u, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, f32);
	else return LM_LAUNCH_ERR_SHAPE;
	if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextSkinnyMulti(const Glm5NextLayerBuffers *b, const LmSkinnyDenseTarget *t, uint32_t cnt, const uint16_t *act, uint32_t rows, uint32_t k, SparkGpuStream stream)
{
	if ( rows > LM_SKINNY_ROWS_WIDE && b->row_invariant && (k & 7u) == 0u && (k >> 3u) >= 16u && LmIsAligned16(act) )
	{
		uint32_t ok = 1u;
		for ( uint32_t i = 0u; i < cnt; ++i ) if ( t[i].output_column_offset || t[i].output_row_stride != t[i].output_dimension || !LmIsAligned16(t[i].weight) ) ok = 0u;
		if ( ok )
		{
			for ( uint32_t i = 0u; i < cnt; ++i )
			{
				const int32_t st = Glm5NextExactLinearLaunch(act, t[i].weight, t[i].output_bf16, t[i].output_f32, rows, k, t[i].output_dimension, 0u, stream);
				if ( st != LM_LAUNCH_OK ) return st;
			}
			return LM_LAUNCH_OK;
		}
	}
	return LmSkinnyDenseMultiC(LM_FMT_BF16, t, cnt, act, rows, k, stream, rows > LM_SKINNY_ROWS_WIDE && b->row_invariant ? 1u : 0u, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

static inline int32_t Glm5NextLinear(const Glm5NextLayerBuffers *b, const uint16_t *act, const void *w, uint16_t *out, uint32_t rows, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream stream)
{
	if ( !sms ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const bool force_stream = b->prefill_wave != 0u || (!b->row_invariant && rows >= 16u && k >= 256u && n >= 512u);
	if ( !force_stream && b->row_invariant && rows > LM_SKINNY_ROWS_WIDE && (k & 7u) == 0u && (k >> 3u) >= 16u && LmIsAligned16(act) && LmIsAligned16(w) )
		return Glm5NextExactLinearLaunch(act, w, out, 0, rows, k, n, 1u, stream);
	return LmLinearDispatchC(LM_FMT_BF16, w, LmScaleTensorNone(), act, out, 0, rows, k, n, force_stream, b->row_invariant, sms, stream);
}

static inline int32_t Glm5NextHcPostNorm(const Glm5NextLayerBuffers *b, const uint16_t *s_in0, const uint16_t *post_out,
	uint16_t *s_out0, const void *fn, const void *base, const void *scale, const void *norm_w, uint32_t rows, SparkGpuStream stream)
{
	if ( !fn || !base || !scale || !norm_w || ((uintptr_t)fn % 16u) != 0u || !LmIsAligned16(s_in0) || !LmIsAligned16(b->hc_collapsed_bf16) || !LmIsAligned16(norm_w) || !LmIsAligned16(b->normed_bf16) ||
		(post_out && (s_out0 == s_in0 || !LmIsAligned16(post_out) || !LmIsAligned16(s_out0))) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t rt = rows >= 16u ? 6u : (rows >= 8u ? 4u : (rows >= 4u ? 2u : rows));
	const uint16_t *act = post_out ? s_out0 : s_in0;
	LmWeightPrefetchNote(stream, fn, (uint64_t)G5N_HC * G5N_HIDDEN * 24u * sizeof(uint16_t));
	if ( post_out )
	{
		if ( Glm5NextSkl2_g5n_hc_multi_dot24_fuse_post(24u, rt, 1u, 0u, 1u, stream, s_in0, post_out, b->hc_post_f32, b->hc_comb_f32, s_out0, fn, b->hc_collapsed_bf16, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( Glm5NextSkl2_g5n_hc_multi_dot24_plain(24u, rt, 1u, 0u, 1u, stream, act, 0, 0, 0, 0, fn, b->hc_collapsed_bf16, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( Glm5NextSkl2_g5n_hc_finish_norm_256(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, act, scale, base, b->hc_post_f32, b->hc_comb_f32, norm_w, b->normed_bf16, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextKdaRecur(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t seqs, const uint32_t *kept, uint32_t commit, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t heads = b->kda_heads, rqk = heads * G5N_KDA_KEY, rv = heads * G5N_KDA_VALUE;
	if ( b->prefill_unified && rows >= 256u && !kept && commit && seqs == 1u && heads == 4u && b->expert_out_bf16 )
	{
		const uint32_t hsb = b->sequence_row_begin ? 1u : 0u, hsi = b->sequence_row_indices ? 1u : 0u, nc = (rows + G5N_KDA_WY_C - 1u) / G5N_KDA_WY_C;
		if ( Glm5NextSkl2_g5n_kda_causal_conv_prefill_128((rows + 7u) / 8u, 3u * (rqk / 128u), 1u, 0u, 1u, stream, b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices, b->kda_q_input, b->kda_k_input, b->kda_v_input, w->kda_q_conv, w->kda_k_conv, w->kda_v_conv, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, rqk, rows, hsb, hsi) != SPARK_GPU_SUCCESS ||
			Glm5NextSkl2_g5n_kda_conv_window_commit_128(3u * (rqk / 128u), 1u, 1u, 0u, 1u, stream, b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices, b->kda_q_input, b->kda_k_input, b->kda_v_input, rqk, rows, hsb, hsi) != SPARK_GPU_SUCCESS ||
			Glm5NextSkl2_g5n_kda_wy_prepare_256(nc, heads, 1u, 87040u, 1u, stream, b->sequence_row_begin, b->sequence_row_indices, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate, b->expert_out_bf16, heads, nc, rows) != SPARK_GPU_SUCCESS ||
			Glm5NextSkl2_g5n_kda_wy_state_256(heads, G5N_KDA_VALUE / 16u, 1u, 66048u, 1u, stream, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices, b->expert_out_bf16, b->attention_out_bf16, heads, nc, rows, commit) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	LmCausalConvStreamsC conv;
	conv.window[0] = b->kda_q_window; conv.window[1] = b->kda_k_window; conv.window[2] = b->kda_v_window;
	conv.input_bf16[0] = b->kda_q_input; conv.input_bf16[1] = b->kda_k_input; conv.input_bf16[2] = b->kda_v_input;
	conv.output_bf16[0] = b->q_bf16; conv.output_bf16[1] = b->kv_slot_bf16; conv.output_bf16[2] = b->gate_up_bf16;
	conv.weight[0] = w->kda_q_conv; conv.weight[1] = w->kda_k_conv; conv.weight[2] = w->kda_v_conv;
	conv.channels[0] = rqk; conv.channels[1] = rqk; conv.channels[2] = rv;
	if ( LmCausalConvStreamsLaunchC(G5N_KDA_CONV, LM_CONV_SWISH, 0u, &conv, b->kda_state_index, b->sequence_row_begin, kept, seqs, commit, b->sequence_row_indices, rows, stream, commit == 0u ? b->parent_rows : 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const SparkGpuError de = (b->prefill_wave && !kept && commit)
		? LmDeltaRuleChunkLaunchC(G5N_KDA_VALUE, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index, b->sequence_row_begin, 0, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate, b->attention_out_bf16, heads, 1u, seqs, commit, b->sequence_row_indices, stream)
		: LmDeltaRuleLaunchC(G5N_KDA_VALUE, rows, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index, b->sequence_row_begin, kept, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate, b->attention_out_bf16, heads, 1u, seqs, commit, b->sequence_row_indices, stream, commit == 0u ? b->state_loads : 0, commit == 0u ? b->state_saves : 0, commit == 0u ? b->kda_snapshots : 0);
	if ( de != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextKda(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t seqs, uint32_t commit, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t heads = b->kda_heads, rqk = heads * G5N_KDA_KEY, rv = heads * G5N_KDA_VALUE, fused = rqk * 2u + rv + heads;
	int32_t st;
	if ( !b->kda_state_pool || b->kda_state_slot_bytes != rqk * G5N_KDA_VALUE * 4u || !w->kda_qkv_beta || !w->kda_decay_gate_down || !w->kda_decay_up || !w->kda_gate_up || !w->kda_q_conv || !w->kda_k_conv || !w->kda_v_conv || !w->kda_decay_bias || !w->kda_head_log_scale || !w->kda_out_norm || !w->kda_out )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( !b->prenormed && NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const uint32_t skinny = !b->prefill_wave && (rows <= 16u || b->row_invariant) ? 1u : 0u;
	const uint32_t fused_p = !skinny && heads == 4u && (b->prefill_wave || !b->row_invariant) && b->fused_qkvb_bf16 && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->kda_qkv_beta) && LmIsAligned16(w->kda_decay_gate_down) ? 1u : 0u;
	uint16_t *pq = b->fused_qkvb_bf16, *pk = pq + (uint64_t)rows * rqk, *pv = pq + (uint64_t)rows * 2u * rqk;
	if ( skinny )
	{
		LmSkinnyDenseTarget t[2];
		memset(t, 0, sizeof(t));
		t[0].weight = w->kda_qkv_beta; t[0].output_bf16 = b->fused_qkvb_bf16; t[0].output_dimension = fused; t[0].output_row_stride = fused; t[0].scale = LmScaleTensorNone();
		t[1].weight = w->kda_decay_gate_down; t[1].output_bf16 = b->fused_decay_gate_bf16; t[1].output_dimension = 2u * G5N_KDA_LOW_RANK; t[1].output_row_stride = 2u * G5N_KDA_LOW_RANK; t[1].scale = LmScaleTensorNone();
		st = Glm5NextSkinnyMulti(b, t, 2u, b->normed_bf16, rows, G5N_HIDDEN, stream);
		if ( st == LM_LAUNCH_ERR_SHAPE ) LM_LAUNCH_REFUSE("glm5 kda: fused qkv-beta/decay-gate launch refused %u rows\n", rows);
	}
	else if ( fused_p )
	{
		const uint16_t *wq = (const uint16_t *)w->kda_qkv_beta;
		const uint32_t wide = rows >= 128u ? 1u : 0u;
		Glm5NextMultipartDesc d;
		memset(&d, 0, sizeof(d));
		d.w[0] = wq; d.w[1] = wq + (uint64_t)512u * G5N_HIDDEN; d.w[2] = wq + (uint64_t)1024u * G5N_HIDDEN; d.w[3] = w->kda_decay_gate_down; d.w[4] = wq + (uint64_t)1536u * G5N_HIDDEN;
		d.d[0] = pq; d.d[1] = pk; d.d[2] = pv; d.d[3] = b->fused_decay_gate_bf16; d.d[4] = b->kda_beta_logit;
		d.n[0] = 512u; d.n[1] = 512u; d.n[2] = 512u; d.n[3] = 2u * G5N_KDA_LOW_RANK; d.n[4] = 4u;
		d.tile_end[0] = wide ? 4u : 8u; d.tile_end[1] = wide ? 8u : 16u; d.tile_end[2] = wide ? 12u : 24u; d.tile_end[3] = wide ? 14u : 28u;
		LmWeightPrefetchNote(stream, w->kda_qkv_beta, (uint64_t)fused * G5N_HIDDEN * sizeof(uint16_t)); LmWeightPrefetchNote(stream, w->kda_decay_gate_down, (uint64_t)2u * G5N_KDA_LOW_RANK * G5N_HIDDEN * sizeof(uint16_t));
		const SparkGpuError e = wide ? Glm5NextSkl2_g5n_multipart_mma_64x128(15u, (rows + 63u) / 64u, 1u, 3u * 192u * 128u, 1u, stream, &d, b->normed_bf16, rows, G5N_HIDDEN)
			: Glm5NextSkl2_g5n_multipart_mma_32x64(29u, (rows + 31u) / 32u, 1u, 3u * 96u * 128u, 1u, stream, &d, b->normed_bf16, rows, G5N_HIDDEN);
		st = e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	else
	{
		st = Glm5NextLinear(b, b->normed_bf16, w->kda_qkv_beta, b->fused_qkvb_bf16, rows, G5N_HIDDEN, fused, sms, stream);
		if ( st == LM_LAUNCH_OK ) st = Glm5NextLinear(b, b->normed_bf16, w->kda_decay_gate_down, b->fused_decay_gate_bf16, rows, G5N_HIDDEN, 2u * G5N_KDA_LOW_RANK, sms, stream);
	}
	if ( st != LM_LAUNCH_OK ) return st;
	Glm5NextLayerBuffers kb = *b;
	if ( fused_p ) { kb.kda_q_input = pq; kb.kda_k_input = pk; kb.kda_v_input = pv; kb.kda_beta_logit = b->kda_beta_logit; }
	else if ( rows == 1u && commit ) { kb.kda_q_input = b->fused_qkvb_bf16; kb.kda_k_input = b->fused_qkvb_bf16 + rqk; kb.kda_v_input = b->fused_qkvb_bf16 + 2u * rqk; kb.kda_beta_logit = b->fused_qkvb_bf16 + 2u * rqk + rv; }
	else if ( LmSplitQkvbLaunch(b->fused_qkvb_bf16, b->kda_q_input, b->kda_k_input, b->kda_v_input, b->kda_beta_logit, rows, rqk, rv, heads, fused, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const uint16_t *bsrc = fused_p ? b->kda_beta_logit : b->fused_qkvb_bf16;
	const uint32_t bstr = fused_p ? heads : fused, boff = fused_p ? 0u : (2u * rqk + rv);
	if ( (b->prefill_wave || (!b->row_invariant && rows >= 32u)) && LmIsAligned16(b->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) && LmIsAligned16(w->kda_gate_up) )
	{
		if ( Glm5NextSkl2_g5n_kda_up_decay_beta_mma_256((rqk + 63u) / 64u, (rows + 63u) / 64u, 1u, 0u, 1u, stream, b->fused_decay_gate_bf16, w->kda_decay_up, w->kda_gate_up, w->kda_decay_bias, w->kda_head_log_scale, bsrc, bstr, boff, b->kda_retention, b->kda_gate_bf16, b->kda_write_gate, rqk, heads, rows, (float)G5N_KDA_GATE_LOWER) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( !b->prefill_wave && (rows <= 64u || b->row_invariant) && LmIsAligned16(b->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) && LmIsAligned16(w->kda_gate_up) )
	{
		const uint32_t tr = rows == 1u ? 1u : (rows <= 4u ? 4u : 8u);
		if ( Glm5NextSkl2_g5n_kda_up_decay_beta_128((rqk + 7u) / 8u, (rows + tr - 1u) / tr, 1u, 0u, 1u, stream, b->fused_decay_gate_bf16, w->kda_decay_up, w->kda_gate_up, w->kda_decay_bias, w->kda_head_log_scale, bsrc, bstr, boff, b->kda_retention, b->kda_gate_bf16, b->kda_write_gate, rqk, heads, rows, tr, (float)G5N_KDA_GATE_LOWER) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		if ( LmSplit2RowsLaunch(b->fused_decay_gate_bf16, b->kda_decay_latent_bf16, b->kda_gate_latent_bf16, rows, G5N_KDA_LOW_RANK, 0u, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( (st = Glm5NextLinear(b, b->kda_decay_latent_bf16, w->kda_decay_up, b->kda_decay_logit_bf16, rows, G5N_KDA_LOW_RANK, rqk, sms, stream)) != LM_LAUNCH_OK ||
			(st = Glm5NextLinear(b, b->kda_gate_latent_bf16, w->kda_gate_up, b->kda_gate_bf16, rows, G5N_KDA_LOW_RANK, rv, sms, stream)) != LM_LAUNCH_OK )
			return st;
		if ( Glm5NextSkl2_g5n_kda_decay_beta_256(rows, 1u, 1u, 0u, 1u, stream, b->kda_decay_logit_bf16, w->kda_decay_bias, w->kda_head_log_scale, kb.kda_beta_logit, b->kda_retention, b->kda_write_gate, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	const uint32_t fo = !b->prefill_unified && heads == 4u && (rows <= 16u || b->row_invariant) && b->attention_latent_bf16 && LmIsAligned16(w->kda_out) ? 1u : 0u;
	if ( fo ) kb.attention_out_bf16 = b->attention_latent_bf16;
	if ( (st = Glm5NextKdaRecur(&kb, rows, seqs, 0, commit, stream)) != LM_LAUNCH_OK ) return st;
	if ( fo )
	{
		LmWeightPrefetchNote(stream, w->kda_out, (uint64_t)G5N_HIDDEN * rv * sizeof(uint16_t));
		const uint32_t gx = (G5N_HIDDEN + 31u) / 32u, gy = (rows + 15u) / 16u;
		const SparkGpuError e = rows == 1u ? Glm5NextSkl2_g5n_kda_norm_gate_out_r1(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, b->kda_gate_bf16, w->kda_out_norm, w->kda_out, b->attention_out_bf16, rows, G5N_HIDDEN, (float)G5N_EPS)
			: (rows <= 4u ? Glm5NextSkl2_g5n_kda_norm_gate_out_r4(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, b->kda_gate_bf16, w->kda_out_norm, w->kda_out, b->attention_out_bf16, rows, G5N_HIDDEN, (float)G5N_EPS)
			: (rows <= 8u ? Glm5NextSkl2_g5n_kda_norm_gate_out_r8(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, b->kda_gate_bf16, w->kda_out_norm, w->kda_out, b->attention_out_bf16, rows, G5N_HIDDEN, (float)G5N_EPS) : Glm5NextSkl2_g5n_kda_norm_gate_out_r16(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, b->kda_gate_bf16, w->kda_out_norm, w->kda_out, b->attention_out_bf16, rows, G5N_HIDDEN, (float)G5N_EPS)));
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( LmIsAligned16(b->attention_out_bf16) && LmIsAligned16(b->kda_gate_bf16) && LmIsAligned16(w->kda_out_norm) && LmIsAligned16(b->kv_slot_bf16) )
	{
		if ( Glm5NextSkl2_g5n_kda_norm_gate_prefill_256((rows * heads + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->attention_out_bf16, b->kda_gate_bf16, w->kda_out_norm, b->kv_slot_bf16, (float)G5N_EPS, rows * heads) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( NormSkl2_lm_rms_norm_sigmoid_gate_f32_pdl(heads, rows, 1u, 0u, 1u, stream, b->attention_out_bf16, b->kda_gate_bf16, w->kda_out_norm, b->kv_slot_bf16, rows, heads, G5N_KDA_VALUE, (float)G5N_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLinear(b, b->kv_slot_bf16, w->kda_out, b->attention_out_bf16, rows, rv, G5N_HIDDEN, sms, stream);
}

static inline int32_t Glm5NextIndexScore(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t ctx, uint32_t sms, uint32_t proj, SparkGpuStream stream, uint32_t dl, uint32_t prestored, float *scores_ovr)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t deg = b->index_owner_degree, pools = SparkGlm5NextIndexCpPools(ctx), ls = SparkGlm5NextIndexCpLocalStride(pools, deg);
	float *dst = scores_ovr ? scores_ovr : b->index_local_scores;
	int32_t st;
	if ( !w->index_q || !w->index_k || !w->index_head || !w->index_norm_weight || !w->index_norm_bias || !w->index_compress_gate || !w->index_compress_ape || deg == 0u || b->index_owner_rank >= deg || deg != b->index_cache.shard.degree || b->index_owner_rank != b->index_cache.shard.rank )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t skip = dl && ctx <= dl ? 1u : 0u;
	if ( !prestored )
	{
		if ( !proj && ((st = Glm5NextLinear(b, b->normed_bf16, w->index_k, b->index_key_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream)) != LM_LAUNCH_OK ||
			(st = Glm5NextLinear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream)) != LM_LAUNCH_OK) )
			return st;
		if ( NormSkl2_lm_layer_norm_bf16_pdl(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, w->index_norm_weight, w->index_norm_bias, b->index_key_bf16, G5N_INDEX_DIM, G5N_INDEX_DIM, (float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( !proj && !skip )
		{
			if ( dl && LmIsAligned16(w->index_head) && LmIsAligned16(b->normed_bf16) )
			{
				if ( Glm5NextSkl2_g5n_index_head_skip_32(G5N_INDEX_HEADS, (rows + 7u) / 8u, 1u, 0u, 1u, stream, w->index_head, b->normed_bf16, b->index_head_weight_bf16, b->sequence_of_row, b->context_length, b->positions, rows, G5N_HIDDEN, G5N_INDEX_HEADS, dl) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
			else if ( (st = Glm5NextLinear(b, b->normed_bf16, w->index_head, b->index_head_weight_bf16, rows, G5N_HIDDEN, G5N_INDEX_HEADS, sms, stream)) != LM_LAUNCH_OK )
				return st;
		}
		if ( Glm5NextSkl2_g5n_index_pack_256(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, b->index_gate_bf16, b->index_packed_bf16, G5N_INDEX_DIM) != SPARK_GPU_SUCCESS ||
			LmKvShardStoreLaunchC(b->index_cache, b->index_packed_bf16, b->sequence_of_row, b->slots ? b->slots : b->positions, rows, G5N_INDEX_PACKED, G5N_PAGE_SLOTS, G5N_INDEX_KV_PAGE_BYTES, G5N_INDEX_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	if ( skip ) return Glm5NextLaunched();
	if ( dl && rows == 1u )
	{
		LmSkinnyArguments a;
		memset(&a, 0, sizeof(a));
		a.weight = (const uint8_t *)w->index_q; a.activation = b->q_compressed_bf16; a.output_bf16 = b->index_query_bf16; a.scale = LmScaleTensorNone();
		a.rows = rows; a.input_dimension = G5N_QA; a.output_dimension = G5N_INDEX_QUERY; a.output_row_stride = G5N_INDEX_QUERY;
		a.skip_sequence_of_row = b->sequence_of_row; a.skip_context_length = b->context_length; a.skip_row_position = b->positions; a.skip_max_context = dl;
		st = LmSkinnyLaunchC(LM_FMT_BF16, &a, stream, 1u, 1u);
	}
	else if ( dl && LmIsAligned16(w->index_q) && LmIsAligned16(b->q_compressed_bf16) )
	{
		const SparkGpuError e = (!b->prefill_unified && (rows <= 16u || b->row_invariant))
			? Glm5NextSkl2_g5n_index_q_exact_skip_128(G5N_INDEX_QUERY / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, w->index_q, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->positions, rows, G5N_QA, G5N_INDEX_QUERY, dl)
			: (rows > 64u
				? Glm5NextSkl2_g5n_index_q_mma_skip_64x128(G5N_INDEX_QUERY / 128u, (rows + 63u) / 64u, 1u, 3u * 192u * 128u, 1u, stream, w->index_q, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->positions, rows, G5N_QA, G5N_INDEX_QUERY, dl)
				: Glm5NextSkl2_g5n_index_q_mma_skip_32x64(G5N_INDEX_QUERY / 64u, (rows + 31u) / 32u, 1u, 0u, 1u, stream, w->index_q, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->positions, rows, G5N_QA, G5N_INDEX_QUERY, dl));
		st = e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	else st = Glm5NextLinear(b, b->q_compressed_bf16, w->index_q, b->index_query_bf16, rows, G5N_QA, G5N_INDEX_QUERY, sms, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	const float sms_sc = (float)SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, hws = (float)SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE;
	SparkGpuError e;
	if ( b->single_sequence && rows >= 64u && !b->fork_positions && deg >= 8u && b->selection_scores )
	{
		float *pk = b->selection_scores;
		uint32_t *pr = (uint32_t *)(pk + (uint64_t)ls * G5N_INDEX_DIM);
		if ( Glm5NextSkl2_g5n_pool_key_build_128(ls, 1u, 1u, 0u, 1u, stream, &b->index_cache, b->sequence_of_row, b->context_length, w->index_compress_ape, pools, b->index_owner_rank, deg, ls, pk, pr) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		e = b->prefill_unified
			? Glm5NextSkl2_g5n_pool_score_mma_256((ls + 63u) / 64u, (rows + 15u) / 16u, 1u, 77184u, 1u, stream, b->index_query_bf16, b->index_head_weight_bf16, pk, pr, b->sequence_of_row, b->context_length, b->positions, pools, b->index_owner_rank, deg, ls, sms_sc, hws, dst, rows)
			: Glm5NextSkl2_g5n_pool_score_cached_256((ls + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS, (rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS, 1u, 0u, 1u, stream, b->index_query_bf16, b->index_head_weight_bf16, pk, pr, b->sequence_of_row, b->context_length, b->positions, pools, b->index_owner_rank, deg, ls, sms_sc, hws, dst, rows);
	}
	else if ( rows >= 128u && !b->fork_positions )
		e = Glm5NextSkl2_g5n_pool_score_rows_256((ls + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS, (rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS, 1u, 0u, 1u, stream, b->index_query_bf16, b->index_head_weight_bf16, &b->index_cache, b->sequence_of_row, b->context_length, b->positions, w->index_compress_ape, pools, b->index_owner_rank, deg, ls, sms_sc, hws, dst, rows);
	else
		e = (dl && ls > 128u)
			? Glm5NextSkl2_g5n_pool_score_stride_256(128u, rows, 1u, 0u, 1u, stream, b->index_query_bf16, b->index_head_weight_bf16, &b->index_cache, b->sequence_of_row, b->context_length, b->positions, w->index_compress_ape, pools, b->index_owner_rank, deg, ls, sms_sc, hws, dst, b->fork_positions, b->slot_offsets, dl)
			: Glm5NextSkl2_g5n_pool_score_256(ls, rows, 1u, 0u, 1u, stream, b->index_query_bf16, b->index_head_weight_bf16, &b->index_cache, b->sequence_of_row, b->context_length, b->positions, w->index_compress_ape, pools, b->index_owner_rank, deg, ls, sms_sc, hws, dst, b->fork_positions, b->slot_offsets, dl);
	if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextAttentionQueryProject(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const int32_t st = Glm5NextLinear(b, b->q_compressed_bf16, b->w->q_b, b->q_bf16, rows, G5N_QA, b->q_b_rows, sms, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( LmPerHeadProjectChainLaunchC(G5N_NOPE, G5N_LATENT, G5N_NOPE, 0u, G5N_LATENT, b->q_bf16, (const uint16_t *)b->kv_b_key, b->query_latent_bf16, b->attn_heads, rows, stream, b->row_invariant, b->prefill_wave) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextAttentionHead(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t ctx, uint32_t sms, SparkGpuStream stream, uint32_t proj_q, float *idx_send, uint16_t *kv_all, uint32_t total_ctx)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t ls = SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(ctx), b->index_owner_degree), cand = Glm5NextIndexCandidates(rows, ls);
	int32_t st;
	if ( !w->attn_norm || !w->q_a || !w->q_a_norm || !w->q_b || !w->kv_a || !w->kv_a_norm || !b->kv_b_key || !b->kv_b_value || !w->attn_output ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( !b->prenormed && NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const uint32_t proj = !b->prefill_wave && (rows <= 8u || b->row_invariant) ? 1u : 0u;
	const uint32_t fused = !proj && (b->prefill_wave || !b->row_invariant) && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->q_a) && LmIsAligned16(w->kv_a) && LmIsAligned16(w->index_k) && LmIsAligned16(w->index_compress_gate) && LmIsAligned16(w->index_head) ? 1u : 0u;
	if ( proj )
	{
		LmSkinnyDenseTarget t[4];
		memset(t, 0, sizeof(t));
		t[0].weight = w->q_a; t[0].output_bf16 = b->q_compressed_bf16; t[0].output_dimension = G5N_QA; t[0].output_row_stride = G5N_QA; t[0].scale = LmScaleTensorNone();
		t[1].weight = w->kv_a; t[1].output_bf16 = b->kv_slot_bf16; t[1].output_dimension = G5N_LATENT; t[1].output_row_stride = G5N_LATENT; t[1].scale = LmScaleTensorNone();
		t[2].weight = w->index_k; t[2].output_bf16 = b->index_key_bf16; t[2].output_dimension = G5N_INDEX_DIM; t[2].output_row_stride = G5N_INDEX_DIM; t[2].scale = LmScaleTensorNone();
		t[3].weight = w->index_compress_gate; t[3].output_bf16 = b->index_gate_bf16; t[3].output_dimension = G5N_INDEX_DIM; t[3].output_row_stride = G5N_INDEX_DIM; t[3].scale = LmScaleTensorNone();
		st = Glm5NextSkinnyMulti(b, t, 4u, b->normed_bf16, rows, G5N_HIDDEN, stream);
		if ( st == LM_LAUNCH_ERR_SHAPE ) LM_LAUNCH_REFUSE("glm5 mla: fused q_a and index launch refused %u rows\n", rows);
	}
	else if ( fused )
	{
		const uint32_t wide = rows >= 128u ? 1u : 0u, eh = ctx > G5N_SELECTED ? 1u : 0u;
		Glm5NextMultipartDesc d;
		memset(&d, 0, sizeof(d));
		d.w[0] = w->q_a; d.w[1] = w->kv_a; d.w[2] = w->index_k; d.w[3] = w->index_compress_gate; d.w[4] = w->index_head;
		d.d[0] = b->q_compressed_bf16; d.d[1] = b->kv_slot_bf16; d.d[2] = b->index_key_bf16; d.d[3] = b->index_gate_bf16; d.d[4] = b->index_head_weight_bf16;
		d.n[0] = G5N_QA; d.n[1] = G5N_LATENT; d.n[2] = G5N_INDEX_DIM; d.n[3] = G5N_INDEX_DIM; d.n[4] = eh ? G5N_INDEX_HEADS : 0u;
		d.tile_end[0] = wide ? 12u : 24u; d.tile_end[1] = wide ? 16u : 32u; d.tile_end[2] = wide ? 17u : 34u; d.tile_end[3] = wide ? 18u : 36u;
		LmWeightPrefetchNote(stream, w->q_a, (uint64_t)G5N_QA * G5N_HIDDEN * sizeof(uint16_t)); LmWeightPrefetchNote(stream, w->kv_a, (uint64_t)G5N_LATENT * G5N_HIDDEN * sizeof(uint16_t));
		LmWeightPrefetchNote(stream, w->index_k, (uint64_t)G5N_INDEX_DIM * G5N_HIDDEN * sizeof(uint16_t)); LmWeightPrefetchNote(stream, w->index_compress_gate, (uint64_t)G5N_INDEX_DIM * G5N_HIDDEN * sizeof(uint16_t));
		const SparkGpuError e = wide
			? Glm5NextSkl2_g5n_multipart_mma_64x128(eh ? 19u : 18u, (rows + 63u) / 64u, 1u, 3u * 192u * 128u, 1u, stream, &d, b->normed_bf16, rows, G5N_HIDDEN)
			: Glm5NextSkl2_g5n_multipart_mma_32x64(eh ? 37u : 36u, (rows + 31u) / 32u, 1u, 3u * 96u * 128u, 1u, stream, &d, b->normed_bf16, rows, G5N_HIDDEN);
		st = e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	else
	{
		st = Glm5NextLinear(b, b->normed_bf16, w->q_a, b->q_compressed_bf16, rows, G5N_HIDDEN, G5N_QA, sms, stream);
		if ( st == LM_LAUNCH_OK ) st = Glm5NextLinear(b, b->normed_bf16, w->kv_a, b->kv_slot_bf16, rows, G5N_HIDDEN, G5N_LATENT, sms, stream);
		if ( st == LM_LAUNCH_OK ) st = Glm5NextLinear(b, b->normed_bf16, w->index_k, b->index_key_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
		if ( st == LM_LAUNCH_OK ) st = Glm5NextLinear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
	}
	if ( st != LM_LAUNCH_OK ) return st;
	if ( ctx > G5N_SELECTED && !fused )
	{
		if ( LmIsAligned16(w->index_head) && LmIsAligned16(b->normed_bf16) )
		{
			if ( Glm5NextSkl2_g5n_index_head_skip_32(G5N_INDEX_HEADS, (rows + 7u) / 8u, 1u, 0u, 1u, stream, w->index_head, b->normed_bf16, b->index_head_weight_bf16, b->sequence_of_row, b->context_length, b->positions, rows, G5N_HIDDEN, G5N_INDEX_HEADS, G5N_SELECTED) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		else if ( (st = Glm5NextLinear(b, b->normed_bf16, w->index_head, b->index_head_weight_bf16, rows, G5N_HIDDEN, G5N_INDEX_HEADS, sms, stream)) != LM_LAUNCH_OK )
			return st;
	}
	if ( LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->index_gate_bf16) && LmIsAligned16(w->index_norm_weight) && LmIsAligned16(w->index_norm_bias) )
	{
		if ( Glm5NextSkl2_g5n_dsa_pre_store_256(rows, 3u, 1u, 0u, 1u, stream, b->q_compressed_bf16, w->q_a_norm, b->kv_slot_bf16, w->kv_a_norm, b->index_key_bf16, w->index_norm_weight, w->index_norm_bias, b->index_gate_bf16, &b->cache, &b->index_cache, b->sequence_of_row, b->slots ? b->slots : b->positions, rows, kv_all, total_ctx, G5N_QA, (float)G5N_EPS, (float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON, G5N_PAGE_SLOTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		st = Glm5NextIndexScore(b, rows, ctx, sms, 1u, stream, G5N_SELECTED, 1u, !cand ? idx_send : 0);
	}
	else
	{
		if ( NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->q_compressed_bf16, w->q_a_norm, b->q_compressed_bf16, G5N_QA, G5N_QA, (float)G5N_EPS) != SPARK_GPU_SUCCESS ||
			NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->kv_slot_bf16, w->kv_a_norm, b->kv_slot_bf16, G5N_LATENT, G5N_LATENT, (float)G5N_EPS) != SPARK_GPU_SUCCESS ||
			LmKvShardStoreLaunchC(b->cache, b->kv_slot_bf16, b->sequence_of_row, b->slots ? b->slots : b->positions, rows, G5N_LATENT, G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS ||
			(kv_all && total_ctx && Glm5NextSkl2_g5n_copy_new_kv_256(rows, 1u, 1u, 0u, 1u, stream, b->kv_slot_bf16, b->slots ? b->slots : b->positions, kv_all, rows, total_ctx) != SPARK_GPU_SUCCESS) )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		st = Glm5NextIndexScore(b, rows, ctx, sms, 1u, stream, G5N_SELECTED, 0u, !cand ? idx_send : 0);
	}
	if ( st == LM_LAUNCH_OK && ctx > G5N_SELECTED && cand )
	{
		SparkKvShard sh; sh.degree = b->index_owner_degree; sh.rank = b->index_owner_rank; sh.grain = 1u;
		if ( LmTopkExactRowsLaunchC(b->index_local_scores, rows, ls, Glm5NextIndexKeep(), b->selected_pools, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
			LmIndexShardCandidatePackLaunchC(sh, b->index_local_scores, ls, b->selected_pools, Glm5NextIndexKeep(), rows, idx_send ? (void *)idx_send : (void *)b->selection_scores, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		st = Glm5NextLaunched();
	}
	if ( st == LM_LAUNCH_OK && proj_q ) st = Glm5NextAttentionQueryProject(b, rows, sms, stream);
	return st;
}

static inline int32_t Glm5NextIndexSelect(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t ctx, SparkGpuStream stream, const float *g_ovr, uint64_t peer_f, uint32_t fill_dense)
{
	const uint32_t deg = b->index_owner_degree, pools = SparkGlm5NextIndexCpPools(ctx), ls = SparkGlm5NextIndexCpLocalStride(pools, deg);
	const float *g = g_ovr ? g_ovr : b->index_gathered_scores;
	if ( ctx <= G5N_SELECTED ) return LM_LAUNCH_OK;
	if ( Glm5NextIndexCandidates(rows, ls) )
	{
		const uint64_t ps = peer_f ? peer_f / 2u : (uint64_t)SparkGlm5NextIndexCpGatherSequences(rows, 2u * Glm5NextIndexKeep()) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS / 2u;
		if ( LmIndexShardCandidateScatterLaunchC(g, ps, deg, Glm5NextIndexKeep(), rows, pools, b->selection_scores, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint64_t ps = peer_f ? peer_f : (uint64_t)SparkGlm5NextIndexCpGatherSequences(rows, ls) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
		if ( Glm5NextSkl2_g5n_pool_permute_256(rows, 1u, 1u, 0u, 1u, stream, g, b->selection_scores, pools, ls, ps * 4u, deg, b->sequence_of_row, b->context_length, b->positions, G5N_SELECTED, (b->sequence_of_row && b->context_length) ? 1u : 0u, b->positions ? 1u : 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	if ( LmTopkExactRowsLaunchC(b->selection_scores, rows, pools, G5N_SELECTED / G5N_KPOOL, b->selected_pools, stream, b->sequence_of_row, b->context_length, b->positions, G5N_SELECTED, G5N_KPOOL) != SPARK_GPU_SUCCESS ||
		Glm5NextSkl2_g5n_pool_expand_256(rows, 1u, 1u, 0u, 1u, stream, b->selected_pools, b->sequence_of_row, b->context_length, b->positions, b->selected_positions, rows, G5N_SELECTED, fill_dense) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextAttentionOutput(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( LmPerHeadProjectChainLaunchC(G5N_LATENT, G5N_VALUE, G5N_LATENT, 0u, G5N_VALUE, b->attention_latent_bf16, (const uint16_t *)b->kv_b_value, b->attention_value_bf16, b->attn_heads, rows, stream, b->row_invariant, b->prefill_wave) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLinear(b, b->attention_value_bf16, b->w->attn_output, b->attention_out_bf16, rows, b->attn_output_columns, G5N_HIDDEN, sms, stream);
}

static inline int32_t Glm5NextDenseMlp(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	if ( !w->post_attn_norm || !w->dense_gate_up || !w->dense_down ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( !b->prenormed && NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->post_attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const int32_t st = Glm5NextLinear(b, b->normed_bf16, w->dense_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->dense_gate_up_rows, sms, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_clamped_up_gate_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate, (float)G5N_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLinear(b, b->intermediate_bf16, w->dense_down, b->attention_out_bf16, rows, b->dense_intermediate, G5N_HIDDEN, sms, stream);
}

static inline uint32_t Glm5NextMoeB1Fused(uint32_t codec, const Glm5NextLayerBuffers *b, uint32_t rows)
{
	const uint32_t fp8 = codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	return (fp8 || codec == SPARK_WEIGHT_CODEC_BF16) && !b->prefill_wave && rows == 1u && b->expert_w1_weight && b->expert_w2_weight && (!fp8 || (b->expert_w1_scale && b->expert_w2_scale)) &&
		b->expert_intermediate == 128u && b->shared_intermediate == 128u && (fp8 ? LmIsAligned16(b->expert_w1_weight) : LmIsAligned32(b->expert_w1_weight)) && LmIsAligned16(b->expert_w2_weight) && LmIsAligned32(b->w->shared_gate_up) && LmIsAligned16(b->w->shared_down) && LmIsAligned32(b->normed_bf16) ? 1u : 0u;
}

static inline int32_t Glm5NextMoeRoute(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t skip_build)
{
	const Glm5NextLayerWeights *w = b->w;
	if ( !w->post_attn_norm || !w->router || !w->router_correction || !w->shared_gate_up || !w->shared_down ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( !b->prenormed && NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->post_attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const int32_t st = b->prefill_wave
		? LmStreamGemmDenseC(LM_FMT_BF16, w->router, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, G5N_EXPERTS, 0u, sms, stream)
		: ((b->row_invariant && rows > LM_SKINNY_ROWS_WIDE && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->router))
			? Glm5NextExactLinearLaunch(b->normed_bf16, w->router, 0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, 1u, stream)
			: LmDenseRowsC(LM_FMT_BF16, w->router, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, b->row_invariant, sms, stream));
	if ( st != LM_LAUNCH_OK ) return st;
	const int32_t rt = skip_build ? (LmTopkRouteLaunchC(rows, G5N_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, G5N_EXPERTS, b->route_expert, b->route_weight, w->router_correction, 0, (float)G5N_ROUTED_SCALE, b->route_fault, stream) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH)
		: LmTopkRouteBuildC(G5N_EXPERTS, G5N_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, w->router_correction, 0, (float)G5N_ROUTED_SCALE, b->route_fault, rows, rows * G5N_TOP_K, b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token, b->expert_w1_rows, G5N_HIDDEN, G5N_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	return rt != LM_LAUNCH_OK ? rt : Glm5NextLaunched();
}

static inline int32_t Glm5NextMoeMmaW2Call(uint32_t is_fp8, uint32_t tm, uint32_t bl, uint32_t sh, const Glm5NextLayerBuffers *b, uint32_t col_off, uint32_t nt, uint32_t sout, SparkGpuStream stream)
{
	static const uint32_t kIds[2][4] = {
		{ GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m16, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m32, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m64, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_bf16_m128 },
		{ GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m16, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m32, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m64, GLM5NEXTSKL2_g5n_moe_mma_w2_k128_fp8_m128 }
	};
	const SparkGpuArg af[9] = { SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(b->expert_w2_scale), SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w2), SparkGpuArgP(b->expert_out_bf16), SparkGpuArgU32(col_off), SparkGpuArgU32(nt), SparkGpuArgU32(sout) };
	const SparkGpuArg ab[8] = { SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w2), SparkGpuArgP(b->expert_out_bf16), SparkGpuArgU32(col_off), SparkGpuArgU32(nt), SparkGpuArgU32(sout) };
	return Glm5NextSkl2LaunchArgs(kIds[is_fp8][CudaStageTileShift(tm) - 4u], bl, 1u, 1u, 256u, 1u, sh, stream, is_fp8 ? af : ab, is_fp8 ? 9u : 8u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t Glm5NextSharedMmaW1ActLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, SparkGpuStream stream, uint16_t *dst_ovr)
{
	uint16_t *dst = dst_ovr ? dst_ovr : b->intermediate_bf16;
	const uint32_t tm = rows >= 512u ? 32u : 16u, sh = 3u * (tm * 128u + 16384u);
	const SparkGpuError e = tm == 32u ? Glm5NextSkl2_g5n_shared_mma_w1_act_m32(2u, (rows + tm - 1u) / tm, 1u, sh, 1u, stream, b->w->shared_gate_up, b->normed_bf16, dst, rows)
		: Glm5NextSkl2_g5n_shared_mma_w1_act_m16(2u, (rows + tm - 1u) / tm, 1u, sh, 1u, stream, b->w->shared_gate_up, b->normed_bf16, dst, rows);
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t Glm5NextStreamExpertsC(LmWeightFormat fmt, const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t thr)
{
	return (fmt == LM_FMT_BF16 || fmt == LM_FMT_FP8 || fmt == LM_FMT_MXFP8 || fmt == LM_FMT_NVFP4) && (b->prefill_wave || (rows >= thr && !b->row_invariant)) ? 1u : 0u;
}

#define G5N_EXPERTS_REFUSE(kernel, weight, rows, pairs, out_dim, in_dim) \
	LM_LAUNCH_REFUSE("glm5 experts: %s refused %s for %u rows (%u pairs, %u x %u)\n", kernel, weight, rows, pairs, out_dim, in_dim)

static inline int32_t Glm5NextMoeExpertsC(uint32_t codec, const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const LmWeightFormat fmt = LmWeightCodecFormatC(codec);
	const uint32_t scale_enc = LmWeightCodecScaleEncodingC(codec), packed = rows * G5N_TOP_K, pw = rows == 1u ? 1u : 0u;
	LmScaleTensor sc;
	int32_t st;
	if ( !b->expert_w1_weight || !b->expert_w2_weight || (scale_enc != LM_SCALE_ENCODING_NONE && (!b->expert_w1_scale || !b->expert_w2_scale)) ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || codec == SPARK_WEIGHT_CODEC_BF16 )
	{
		const uint32_t fp8 = codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
		const uint32_t fa = b->expert_intermediate == 128u && b->shared_intermediate == 128u && (fp8 ? LmIsAligned16(b->expert_w1_weight) : LmIsAligned32(b->expert_w1_weight)) && LmIsAligned16(b->expert_w2_weight) && LmIsAligned32(b->w->shared_gate_up) && LmIsAligned16(b->w->shared_down) && LmIsAligned32(b->normed_bf16) ? 1u : 0u;
		if ( fa ) { LmWeightPrefetchNote(stream, b->w->shared_gate_up, (uint64_t)b->shared_gate_up_rows * G5N_HIDDEN * sizeof(uint16_t)); LmWeightPrefetchNote(stream, b->w->shared_down, (uint64_t)G5N_HIDDEN * b->shared_intermediate * sizeof(uint16_t)); }
		if ( !b->prefill_wave && rows == 1u && fa )
		{
			const uint32_t w1b = G5N_TOP_K * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
			const SparkGpuError e1 = fp8 ? Glm5NextSkl2_g5n_moe_b1_w1_act_fp8(w1b, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->w->shared_gate_up, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate)
				: Glm5NextSkl2_g5n_moe_b1_w1_act_bf16(w1b, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->w->shared_gate_up, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate);
			const SparkGpuError e2 = fp8 ? Glm5NextSkl2_g5n_moe_b1_w2_finalize_fp8(G5N_HIDDEN / 32u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16)
				: Glm5NextSkl2_g5n_moe_b1_w2_finalize_bf16(G5N_HIDDEN / 16u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16);
			if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( !b->prefill_wave && rows >= 2u && rows <= (fp8 ? 8u : 4u) && fa )
		{
			const SparkGpuError e1 = fp8 ? Glm5NextSkl2_g5n_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16)
				: Glm5NextSkl2_g5n_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16);
			const SparkGpuError e2 = rows <= 4u ? Glm5NextSkl2_g5n_shared_w1_act_tile_r4(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, stream, b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, rows) : Glm5NextSkl2_g5n_shared_w1_act_tile_r8(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, stream, b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, rows);
			const SparkGpuError e3 = fp8 ? Glm5NextSkl2_g5n_moe_small_w2_finalize_fp8(G5N_HIDDEN / 32u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->attention_out_bf16)
				: Glm5NextSkl2_g5n_moe_small_w2_finalize_bf16(G5N_HIDDEN / 16u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->attention_out_bf16);
			if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( (rows > (fp8 ? 8u : 4u) || b->prefill_wave) && fa && LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->expert_out_bf16) )
		{
			const uint32_t mean = (packed + G5N_EXPERTS - 1u) / G5N_EXPERTS;
			if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_ROWS) )
			{
				const uint32_t tm = mean > 12u ? 64u : (mean > 6u ? 32u : 16u), sh = 3u * (tm * (fp8 ? 256u : 128u) + 16384u);
				if ( Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w1, CudaStageTileShift(tm), 2u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				static const uint32_t kW1[2][3] = {
					{ GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m16, GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m32, GLM5NEXTSKL2_g5n_moe_mma_w1_act_bf16_m64 },
					{ GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m16, GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m32, GLM5NEXTSKL2_g5n_moe_mma_w1_act_fp8_m64 }
				};
				const SparkGpuArg af[7] = { SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(b->expert_w1_scale), SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w1), SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16) };
				const SparkGpuArg ab[6] = { SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w1), SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16) };
				st = Glm5NextSkl2LaunchArgs(kW1[fp8][CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(sms, sh), 1u, 1u, (!fp8 && tm == 16u) ? 128u : 256u, 1u, sh, stream, fp8 ? af : ab, fp8 ? 7u : 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			}
			else
				st = (fp8 ? Glm5NextSkl2_g5n_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16)
					: Glm5NextSkl2_g5n_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			if ( st != LM_LAUNCH_OK ) return st;
			if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_W2_ROWS) )
			{
				const uint32_t tm = mean > 16u ? 128u : (mean > 8u ? 64u : (mean > 4u ? 32u : 16u)), nt = G5N_HIDDEN / 128u;
				if ( Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, CudaStageTileShift(tm), nt) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				else { const uint32_t sh = 2u * (tm * (fp8 ? 256u : 128u) + 16384u); st = Glm5NextMoeMmaW2Call(fp8, tm, CudaStagePersistentBlocks(sms, sh), sh, b, 0u, nt, 1u, stream); }
			}
			else
				st = (fp8 ? Glm5NextSkl2_g5n_moe_exact_w2_fp8(G5N_HIDDEN / 64u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16)
					: Glm5NextSkl2_g5n_moe_exact_w2_bf16(G5N_HIDDEN / 32u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			if ( st != LM_LAUNCH_OK ) return st;
			if ( !b->prefill_wave && (rows <= 16u || b->row_invariant) )
			{
				if ( Glm5NextSkl2_g5n_shared_w1_act_tile_r8(b->shared_intermediate / 2u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->w->shared_gate_up, b->normed_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS ||
					Glm5NextSkl2_g5n_shared_down_finalize_exact_r8(G5N_HIDDEN / 16u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				return LM_LAUNCH_OK;
			}
			if ( b->prefill_wave || (!b->row_invariant && rows > 16u) )
			{
				if ( (st = Glm5NextSharedMmaW1ActLaunch(b, rows, stream, 0)) != LM_LAUNCH_OK ) return st;
				if ( (rows <= 32u ? Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m32(G5N_HIDDEN / 128u, (rows + 31u) / 32u, 1u, 2u * (32u * 128u + 16384u), 1u, stream, b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16, rows, 0u, G5N_HIDDEN) : Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m64(G5N_HIDDEN / 128u, (rows + 63u) / 64u, 1u, 2u * (64u * 128u + 16384u), 1u, stream, b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16, rows, 0u, G5N_HIDDEN)) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				return LM_LAUNCH_OK;
			}
			if ( (st = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->shared_gate_up_rows, sms, stream)) != LM_LAUNCH_OK ) return st;
			if ( Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			if ( (st = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, G5N_HIDDEN, sms, stream)) != LM_LAUNCH_OK ) return st;
			if ( Glm5NextSkl2_g5n_moe_finalize_add_256((G5N_HIDDEN / 8u + 255u) / 256u, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
	}
	sc = LmWeightCodecScaleTensorC(codec, b->expert_w1_scale, G5N_EXPERTS, b->expert_w1_rows, G5N_HIDDEN);
	if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_ROWS) )
	{
		st = LmStreamGemmGroupedC(fmt, b->expert_w1_weight, sc, b->normed_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed, G5N_HIDDEN, b->expert_w1_rows, sms, stream);
		if ( st == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE("grouped stream GEMM", "w1", rows, packed, b->expert_w1_rows, G5N_HIDDEN);
	}
	else
	{
		st = pw ? LmSkinnyExpertsC(fmt, b->expert_w1_weight, sc, b->normed_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, packed, G5N_TOP_K, 0u, G5N_HIDDEN, b->expert_w1_rows, stream)
			: LmSkinnyGroupedExpertsC(fmt, b->expert_w1_weight, sc, b->normed_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed, 0u, G5N_HIDDEN, b->expert_w1_rows, stream, b->row_invariant);
		if ( st == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE(pw ? "per-pair skinny" : "grouped skinny", "w1", rows, packed, b->expert_w1_rows, G5N_HIDDEN);
	}
	if ( st != LM_LAUNCH_OK ) return st;
	if ( b->expert_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{ if ( Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((packed + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); }
	else if ( NormSkl2_lm_clamped_up_gate_pdl(packed, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->expert_intermediate, (float)G5N_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	sc = LmWeightCodecScaleTensorC(codec, b->expert_w2_scale, G5N_EXPERTS, G5N_HIDDEN, b->expert_intermediate);
	if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_W2_ROWS) )
	{
		st = LmStreamGemmGroupedC(fmt, b->expert_w2_weight, sc, b->intermediate_bf16, b->expert_out_bf16, b->group_row_offset, 0, G5N_EXPERTS, packed, b->expert_intermediate, G5N_HIDDEN, sms, stream);
		if ( st == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE("grouped stream GEMM", "w2", rows, packed, G5N_HIDDEN, b->expert_intermediate);
	}
	else
	{
		st = pw ? LmSkinnyExpertsC(fmt, b->expert_w2_weight, sc, b->intermediate_bf16, b->expert_out_bf16, b->route_expert, b->route_packed_row, packed, G5N_TOP_K, 1u, b->expert_intermediate, G5N_HIDDEN, stream)
			: LmSkinnyGroupedExpertsC(fmt, b->expert_w2_weight, sc, b->intermediate_bf16, b->expert_out_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed, 1u, b->expert_intermediate, G5N_HIDDEN, stream, b->row_invariant);
		if ( st == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE(pw ? "per-pair skinny" : "grouped skinny", "w2", rows, packed, G5N_HIDDEN, b->expert_intermediate);
	}
	if ( st != LM_LAUNCH_OK || (st = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->shared_gate_up_rows, sms, stream)) != LM_LAUNCH_OK ) return st;
	if ( b->shared_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{ if ( Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); }
	else if ( NormSkl2_lm_clamped_up_gate_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->shared_intermediate, (float)G5N_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( (st = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, G5N_HIDDEN, sms, stream)) != LM_LAUNCH_OK ) return st;
	if ( Glm5NextSkl2_g5n_moe_finalize_add_256((G5N_HIDDEN / 8u + 255u) / 256u, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline uint32_t Glm5NextKdaOrdinal(uint32_t l) { uint32_t o = 0u; for ( uint32_t i = 0u; i < l; ++i ) o += SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(i) ? 1u : 0u; return SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(l) ? o : G5N_NO_ORDINAL; }
static inline uint64_t Glm5NextExpectedMask(uint32_t l) { uint64_t m = 0u; for ( uint32_t k = GLM5_NEXT_T_ATTN_NORM; k < GLM5_NEXT_T_COUNT; ++k ) if ( Glm5NextPackKindAllowed(k, l) ) m |= UINT64_C(1) << k; return m; }
static inline SparkStatus Glm5NextPackRead(FILE *f, uint64_t off, void *dst, uint64_t n) { if ( fseeko(f, (off_t)off, SEEK_SET) != 0 || fread(dst, 1u, (size_t)n, f) != (size_t)n ) SPARK_FAIL(SPARK_STATUS_IO_ERROR); return SPARK_STATUS_OK; }

static inline SparkStatus Glm5NextPackOpen(Glm5NextModelState *s, const char *path, uint32_t codec, SparkStageRunnerModelGeometry *g)
{
	Glm5NextPackHeader h;
	FILE *file = fopen(path, "rb");
	SparkStatus st;
	uint32_t i, l, mtp = 0u;
	uint64_t mtp_seen = 0u;
	if ( !file ) { fprintf(stderr, "sparkpipe_glm5_next: rank pack %s cannot be opened\n", path); SPARK_FAIL(SPARK_STATUS_NOT_FOUND); }
	memset(&h, 0, sizeof(h));
	st = fseeko(file, 0, SEEK_END) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	off_t fend = st == SPARK_STATUS_OK ? ftello(file) : -1;
	if ( fend < 0 ) st = SPARK_STATUS_IO_ERROR;
	else { s->file_bytes = (uint64_t)fend; st = Glm5NextPackRead(file, 0u, &h, sizeof(h)); }
	if ( st == SPARK_STATUS_OK )
	{
		if ( h.magic != GLM5_NEXT_PACK_MAGIC || h.format_version != GLM5_NEXT_PACK_VERSION || h.header_bytes != sizeof(h) || h.directory_entry_bytes != sizeof(Glm5NextPackEntry) || h.codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION )
		{ fprintf(stderr, "sparkpipe_glm5_next: not GLM stage pack v1 (magic 0x%08x v%u)\n", h.magic, h.format_version); st = SPARK_STATUS_ABI_MISMATCH; }
		else if ( (h.flags & ~GLM5_NEXT_PACK_FLAG_MTP) != 0u || h.tp_degree != s->base.tp_degree || h.tp_rank != s->base.tp_rank || h.stage_count != 1u || h.stage_index != 0u || h.first_layer_index != 0u || h.layer_count != G5N_LAYERS || h.total_layer_count != G5N_LAYERS || h.hidden_dimension != G5N_HIDDEN || h.vocab_count != G5N_VOCAB || h.routed_expert_count != G5N_EXPERTS || h.tensor_count == 0u || h.tensor_count > GLM5_NEXT_PACK_MAX_TENSORS || h.file_bytes != s->file_bytes || h.directory_offset < h.header_bytes || h.directory_offset % GLM5_NEXT_PACK_ALIGNMENT != 0u || h.directory_offset > s->file_bytes || (uint64_t)h.tensor_count * sizeof(Glm5NextPackEntry) > s->file_bytes - h.directory_offset )
			st = SPARK_STATUS_SCHEMA_ERROR;
		else if ( h.linear_weight_codec != SPARK_WEIGHT_CODEC_BF16 || h.expert_weight_codec != codec || h.kv_cache_codec != SPARK_WEIGHT_CODEC_BF16 )
			st = SPARK_STATUS_TARGET_MISMATCH;
	}
	if ( st == SPARK_STATUS_OK )
	{
		s->entry_count = h.tensor_count;
		s->entries = (Glm5NextPackEntry *)calloc(h.tensor_count, sizeof(Glm5NextPackEntry));
		st = s->entries ? Glm5NextPackRead(file, h.directory_offset, s->entries, (uint64_t)h.tensor_count * sizeof(Glm5NextPackEntry)) : SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	(void)fclose(file);
	for ( i = 0u; st == SPARK_STATUS_OK && i < s->entry_count; ++i )
	{
		const Glm5NextPackEntry *e = &s->entries[i];
		if ( Glm5NextPackEntryCheck(e, codec, s->base.tp_degree, s->file_bytes) != 0 || e->tensor_kind >= GLM5_NEXT_T_COUNT ) { st = SPARK_STATUS_SCHEMA_ERROR; break; }
		const uint64_t bit = UINT64_C(1) << e->tensor_kind;
		if ( e->layer_index == SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX ) { if ( mtp_seen & bit ) { st = SPARK_STATUS_DUPLICATE; break; } mtp_seen |= bit; mtp = 1u; }
		else if ( e->layer_index == GLM5_NEXT_PACK_GLOBAL_LAYER )
		{
			if ( s->global_seen & bit ) { st = SPARK_STATUS_DUPLICATE; break; }
			s->global_seen |= bit;
			if ( e->tensor_kind == GLM5_NEXT_T_FINAL_NORM ) s->final_norm_offset = e->payload_offset;
			else if ( e->tensor_kind == GLM5_NEXT_T_EMBEDDING ) { g->embed_offset = e->payload_offset; g->embed_bytes = e->payload_bytes; g->embed_rows = e->rows; }
			else if ( e->tensor_kind == GLM5_NEXT_T_LM_HEAD ) { g->head_offset = e->payload_offset; g->head_bytes = e->payload_bytes; g->head_rows = e->rows; }
		}
		else if ( e->layer_index < G5N_LAYERS )
		{
			Glm5NextLayerWeights *w = &s->layers[e->layer_index];
			if ( w->seen & bit ) { st = SPARK_STATUS_DUPLICATE; break; }
			w->seen |= bit;
			if ( e->tensor_kind == GLM5_NEXT_T_EXPERT_UP_GATE ) { w->expert_w1_offset = e->payload_offset; w->expert_w1_scale_offset = e->scale_offset; s->expert_w1_offset[e->layer_index] = e->payload_offset; }
			if ( e->tensor_kind == GLM5_NEXT_T_EXPERT_DOWN ) { w->expert_w2_offset = e->payload_offset; w->expert_w2_scale_offset = e->scale_offset; s->expert_w2_offset[e->layer_index] = e->payload_offset; }
		}
	}
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->global_seen != ((UINT64_C(1) << GLM5_NEXT_T_EMBEDDING) | (UINT64_C(1) << GLM5_NEXT_T_FINAL_NORM) | (UINT64_C(1) << GLM5_NEXT_T_LM_HEAD)) ||
		mtp != ((h.flags & GLM5_NEXT_PACK_FLAG_MTP) ? 1u : 0u) || (mtp && mtp_seen != Glm5NextExpectedMask(SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX)) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( l = 0u; l < G5N_LAYERS; ++l ) if ( s->layers[l].seen != Glm5NextExpectedMask(l) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextAllocate(Glm5NextModelState *s, uint32_t lane)
{
	const uint64_t R = s->base.max_rows, P = R * G5N_TOP_K, D = s->base.tp_degree;
	const uint64_t gf = (uint64_t)SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, Glm5NextLocalStride(s, s->context_capacity)) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
	const uint64_t qs = SparkGlm5NextKvShardQueryStride(s->base.max_rows, s->base.tp_degree), ps = SparkGlm5NextKvShardPartialStrideCapacity(s->base.tp_degree, s->base.max_rows);
	const uint64_t kh = G5N_KDA_HEADS / D, rqk = kh * G5N_KDA_KEY, mh = G5N_HEADS / D;
	const uint64_t qw = mh * G5N_NOPE > rqk ? mh * G5N_NOPE : rqk, ql = (R * mh * G5N_LATENT > qs ? R * mh * G5N_LATENT : qs) + gf * 2u;
	const uint64_t gu = P * (2u * G5N_EXPERT_INTER / D) > R * (2u * G5N_DENSE_INTER / D) ? P * (2u * G5N_EXPERT_INTER / D) : R * (2u * G5N_DENSE_INTER / D);
	const uint64_t inter = P * (G5N_EXPERT_INTER / D) > R * (G5N_DENSE_INTER / D) ? P * (G5N_EXPERT_INTER / D) : R * (G5N_DENSE_INTER / D);
	const uint64_t rep = lane == 0u ? (uint64_t)G5N_KDA_LAYERS * s->verify_rows : 0u;
	const CudaStageSlice plan[] = {
		{ (void **)&s->streams, R * G5N_HC_FLAT * 2u }, { (void **)&s->snapshot, R * G5N_HC_FLAT * 2u }, { (void **)&s->normed, R * G5N_HIDDEN * 2u },
		{ (void **)&s->collapsed, R * G5N_HIDDEN * 2u }, { (void **)&s->streams_mean, R * G5N_HIDDEN * 2u },
		{ (void **)&s->hc_mixes, R * G5N_HC_MIX * 4u }, { (void **)&s->hc_pre, R * G5N_HC * 4u }, { (void **)&s->hc_post, R * G5N_HC * 4u }, { (void **)&s->hc_comb, R * G5N_HC * G5N_HC * 4u },
		{ (void **)&s->q_compressed, R * G5N_QA * 2u }, { (void **)&s->q, R * qw * 2u }, { (void **)&s->query_latent, ql * 2u },
		{ (void **)&s->index_query, R * G5N_INDEX_QUERY * 2u }, { (void **)&s->index_key, R * G5N_INDEX_DIM * 2u },
		{ (void **)&s->index_head_weight, R * G5N_INDEX_HEADS * 2u }, { (void **)&s->index_gate, R * G5N_INDEX_DIM * 2u }, { (void **)&s->index_packed, R * G5N_INDEX_PACKED * 2u },
		{ (void **)&s->selected_pools, R * (G5N_SELECTED / G5N_KPOOL) * 4u }, { (void **)&s->selected_positions, R * G5N_INDEX_WIDTH * 4u },
		{ (void **)&s->selection_scores, R * SparkGlm5NextIndexCpPools(s->context_capacity) * 4u }, { (void **)&s->index_local_scores, gf * 4u }, { (void **)&s->index_gathered_scores, 0u },
		{ (void **)&s->fused_qkvb, R * (3u * rqk + kh) * 2u }, { (void **)&s->fused_decay_gate, R * 2u * G5N_KDA_LOW_RANK * 2u },
		{ (void **)&s->kda_decay_latent, R * G5N_KDA_LOW_RANK * 2u }, { (void **)&s->kda_gate_latent, R * G5N_KDA_LOW_RANK * 2u },
		{ (void **)&s->kda_beta_logit, R * kh * 2u }, { (void **)&s->kda_gate, R * rqk * 2u }, { (void **)&s->kda_decay_logit, R * rqk * 2u },
		{ (void **)&s->kda_retention, R * rqk * 4u }, { (void **)&s->kda_write_gate, R * kh * 4u }, { (void **)&s->kv_slot, R * (rqk > G5N_LATENT ? rqk : G5N_LATENT) * 2u },
		{ (void **)&s->attention_latent, R * mh * G5N_LATENT * 2u }, { (void **)&s->attention_value, R * mh * G5N_VALUE * 2u }, { (void **)&s->attention_out, R * G5N_HIDDEN * 2u },
		{ (void **)&s->gate_up, gu * 2u }, { (void **)&s->intermediate, inter * 2u }, { (void **)&s->expert_out, P * G5N_HIDDEN * 2u }, { (void **)&s->shared_out, R * G5N_HIDDEN * 2u },
		{ (void **)&s->router_logits, R * G5N_EXPERTS * 4u }, { (void **)&s->route_expert, P * 4u }, { (void **)&s->route_weight, P * 4u },
		{ (void **)&s->route_source_token, P * 4u }, { (void **)&s->route_packed_row, P * 4u },
		{ (void **)&s->group_row_offset, (G5N_EXPERTS + 1u) * 4u }, { (void **)&s->group_tile_prefix_w1, (G5N_EXPERTS + 1u) * 4u }, { (void **)&s->group_tile_prefix_w2, (G5N_EXPERTS + 1u) * 4u },
		{ (void **)&s->shard_query_gathered, D * (qs + gf * 2u) * 2u }, { (void **)&s->shard_partials, D * ps * 4u }, { (void **)&s->shard_partials_received, D * ps * 4u },
		{ (void **)&s->gather_seq, 4u }, { (void **)&s->gather_offset, (uint64_t)s->base.slots * 4u }, { (void **)&s->gather_prior_ctx, (uint64_t)s->base.slots * 4u },
		{ (void **)&s->kda_state, lane == 0u ? (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_state_slot_bytes : 0u },
		{ (void **)&s->kda_windows, lane == 0u ? 3u * (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes : 0u },
		{ (void **)&s->replay_inputs, rep * 3u * rqk * 2u }, { (void **)&s->replay_retention, rep * rqk * 4u }, { (void **)&s->replay_write_gate, rep * kh * 4u },
		{ (void **)&s->kda_snapshots, rep ? LmDeltaRuleSnapshotBytes((uint32_t)kh, G5N_KDA_KEY, G5N_KDA_VALUE) : 0u },
	};
	for ( uint32_t i = 0u; i < (uint32_t)(sizeof(plan) / sizeof(plan[0])); ++i )
		if ( !plan[i].bytes ) *plan[i].target = 0;
		else if ( SparkGpuMalloc(plan[i].target, (size_t)plan[i].bytes) != SPARK_GPU_SUCCESS || SparkGpuMemset(*plan[i].target, 0, (size_t)plan[i].bytes) != SPARK_GPU_SUCCESS )
		{ *plan[i].target = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( lane == 0u ) { s->base.kv_error_tag = s->cfg->tag; return CudaStageAllocKvErrorN(&s->base.kv_error_host, &s->base.kv_error, 1u); }
	return SPARK_STATUS_OK;
}

static inline uint32_t Glm5NextScratch(Glm5NextModelState *s, void ***fields)
{
	void **p[] = {
		(void **)&s->streams, (void **)&s->snapshot, (void **)&s->normed, (void **)&s->collapsed, (void **)&s->streams_mean,
		(void **)&s->hc_mixes, (void **)&s->hc_pre, (void **)&s->hc_post, (void **)&s->hc_comb,
		(void **)&s->q_compressed, (void **)&s->q, (void **)&s->query_latent, (void **)&s->index_query, (void **)&s->index_key,
		(void **)&s->index_head_weight, (void **)&s->index_gate, (void **)&s->index_packed, (void **)&s->selected_pools, (void **)&s->selected_positions,
		(void **)&s->selection_scores, (void **)&s->index_local_scores, (void **)&s->fused_qkvb, (void **)&s->fused_decay_gate,
		(void **)&s->kda_decay_latent, (void **)&s->kda_gate_latent, (void **)&s->kda_beta_logit, (void **)&s->kda_gate, (void **)&s->kda_decay_logit,
		(void **)&s->kda_retention, (void **)&s->kda_write_gate, (void **)&s->kv_slot, (void **)&s->attention_latent, (void **)&s->attention_value,
		(void **)&s->attention_out, (void **)&s->gate_up, (void **)&s->intermediate, (void **)&s->expert_out, (void **)&s->shared_out,
		(void **)&s->router_logits, (void **)&s->route_expert, (void **)&s->route_weight, (void **)&s->route_source_token, (void **)&s->route_packed_row,
		(void **)&s->group_row_offset, (void **)&s->group_tile_prefix_w1, (void **)&s->group_tile_prefix_w2,
		(void **)&s->shard_query_gathered, (void **)&s->shard_partials, (void **)&s->shard_partials_received,
		(void **)&s->gather_seq, (void **)&s->gather_offset, (void **)&s->gather_prior_ctx,
	};
	const uint32_t n = (uint32_t)(sizeof(p) / sizeof(p[0]));
	for ( uint32_t i = 0u; i < n; ++i ) fields[i] = p[i];
	return n;
}

static inline void Glm5NextFree(Glm5NextModelState *s)
{
	void **f[G5N_SCRATCH_FIELDS];
	if ( s->lane_scratch )
	{
		for ( uint32_t i = 0u, n = Glm5NextScratch(s->lane_scratch, f); i < n; ++i ) if ( *f[i] ) (void)SparkGpuFree(*f[i]);
		free(s->lane_scratch); s->lane_scratch = 0;
	}
	for ( uint32_t i = 0u, n = Glm5NextScratch(s, f); i < n; ++i ) if ( *f[i] ) (void)SparkGpuFree(*f[i]);
	CudaStageFreeKvErrorN(&s->base.kv_error_host, &s->base.kv_error);
	void *extra[6] = { s->kda_state, s->kda_windows, s->replay_inputs, s->replay_retention, s->replay_write_gate, s->kda_snapshots };
	for ( uint32_t i = 0u; i < 6u; ++i ) if ( extra[i] ) (void)SparkGpuFree(extra[i]);
	for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l ) free(s->base.lane_states[l]);
	free(s->entries);
}

static inline SparkStatus Glm5NextPlaceTensor(Glm5NextLayerWeights *w, uint32_t kind, const void *p)
{
	switch ( kind )
	{
	case GLM5_NEXT_T_ATTN_NORM: w->attn_norm = p; break; case GLM5_NEXT_T_Q_A: w->q_a = p; break;
	case GLM5_NEXT_T_Q_A_NORM: w->q_a_norm = p; break; case GLM5_NEXT_T_Q_B: w->q_b = p; break;
	case GLM5_NEXT_T_KV_A: w->kv_a = p; break; case GLM5_NEXT_T_KV_A_NORM: w->kv_a_norm = p; break;
	case GLM5_NEXT_T_KV_B_KEY_T: w->kv_b_key = p; break; case GLM5_NEXT_T_KV_B_VALUE: w->kv_b_value = p; break;
	case GLM5_NEXT_T_ATTN_OUTPUT: w->attn_output = p; break; case GLM5_NEXT_T_POST_ATTN_NORM: w->post_attn_norm = p; break;
	case GLM5_NEXT_T_INDEX_Q: w->index_q = p; break; case GLM5_NEXT_T_INDEX_K: w->index_k = p; break;
	case GLM5_NEXT_T_INDEX_HEAD: w->index_head = p; break; case GLM5_NEXT_T_INDEX_NORM_WEIGHT: w->index_norm_weight = p; break;
	case GLM5_NEXT_T_INDEX_NORM_BIAS: w->index_norm_bias = p; break; case GLM5_NEXT_T_INDEX_COMPRESS_APE: w->index_compress_ape = p; break;
	case GLM5_NEXT_T_INDEX_COMPRESS_GATE: w->index_compress_gate = p; break; case GLM5_NEXT_T_DENSE_GATE_UP: w->dense_gate_up = p; break;
	case GLM5_NEXT_T_DENSE_DOWN: w->dense_down = p; break; case GLM5_NEXT_T_ROUTER: w->router = p; break;
	case GLM5_NEXT_T_ROUTER_CORRECTION: w->router_correction = (const float *)p; break;
	case GLM5_NEXT_T_SHARED_GATE_UP: w->shared_gate_up = p; break; case GLM5_NEXT_T_SHARED_DOWN: w->shared_down = p; break;
	case GLM5_NEXT_T_KDA_QKV_BETA: w->kda_qkv_beta = p; break; case GLM5_NEXT_T_KDA_DECAY_GATE_DOWN: w->kda_decay_gate_down = p; break;
	case GLM5_NEXT_T_KDA_DECAY_UP: w->kda_decay_up = p; break; case GLM5_NEXT_T_KDA_GATE_UP: w->kda_gate_up = p; break;
	case GLM5_NEXT_T_KDA_Q_CONV: w->kda_q_conv = p; break; case GLM5_NEXT_T_KDA_K_CONV: w->kda_k_conv = p; break;
	case GLM5_NEXT_T_KDA_V_CONV: w->kda_v_conv = p; break; case GLM5_NEXT_T_KDA_DECAY_BIAS: w->kda_decay_bias = (const float *)p; break;
	case GLM5_NEXT_T_KDA_HEAD_LOG_SCALE: w->kda_head_log_scale = (const float *)p; break;
	case GLM5_NEXT_T_KDA_OUT_NORM: w->kda_out_norm = p; break; case GLM5_NEXT_T_KDA_OUT: w->kda_out = p; break;
	case GLM5_NEXT_T_HC_ATTN_FN: w->hc_attn_fn = p; break; case GLM5_NEXT_T_HC_ATTN_BASE: w->hc_attn_base = p; break; case GLM5_NEXT_T_HC_ATTN_SCALE: w->hc_attn_scale = p; break;
	case GLM5_NEXT_T_HC_FFN_FN: w->hc_ffn_fn = p; break; case GLM5_NEXT_T_HC_FFN_BASE: w->hc_ffn_base = p; break; case GLM5_NEXT_T_HC_FFN_SCALE: w->hc_ffn_scale = p; break;
	default: SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline void Glm5NextBindLayer(const Glm5NextModelState *s, const SparkStageRunnerStep *step, uint32_t layer, Glm5NextLayerBuffers *b)
{
	const Glm5NextLayerWeights *w = &s->layers[layer];
	const uint32_t D = s->base.tp_degree, heads = G5N_HEADS / D;
	memset(b, 0, sizeof(*b));
	b->w = w; b->layer_index = layer; b->tp_rank = s->base.tp_rank; b->attn_heads = heads;
	b->q_b_rows = heads * G5N_NOPE; b->attn_output_columns = heads * G5N_VALUE;
	b->dense_gate_up_rows = 2u * G5N_DENSE_INTER / D; b->dense_intermediate = G5N_DENSE_INTER / D;
	b->expert_w1_rows = 2u * G5N_EXPERT_INTER / D; b->expert_intermediate = G5N_EXPERT_INTER / D;
	b->shared_gate_up_rows = 2u * G5N_EXPERT_INTER / D; b->shared_intermediate = G5N_EXPERT_INTER / D;
	b->kda_heads = G5N_KDA_HEADS / D; b->row_invariant = step->commit == 0u ? 1u : 0u;
	b->prefill_wave = step && step->commit && step->last_rows_only && !step->tree ? 1u : 0u; b->prefill_unified = b->prefill_wave && step->sequences == 1u ? 1u : 0u;
	if ( w->kv_b_key ) b->kv_b_key = (const uint16_t *)w->kv_b_key + (uint64_t)s->base.tp_rank * heads * G5N_LATENT * G5N_NOPE;
	if ( w->kv_b_value ) b->kv_b_value = (const uint16_t *)w->kv_b_value + (uint64_t)s->base.tp_rank * heads * G5N_VALUE * G5N_LATENT;
	b->hidden_bf16 = s->streams; b->normed_bf16 = s->normed; b->q_compressed_bf16 = s->q_compressed; b->q_bf16 = s->q; b->query_latent_bf16 = s->query_latent;
	b->index_query_bf16 = s->index_query; b->index_key_bf16 = s->index_key; b->index_head_weight_bf16 = s->index_head_weight; b->index_gate_bf16 = s->index_gate; b->index_packed_bf16 = s->index_packed;
	b->kv_slot_bf16 = s->kv_slot; b->attention_latent_bf16 = s->attention_latent; b->attention_value_bf16 = s->attention_value; b->attention_out_bf16 = s->attention_out;
	b->gate_up_bf16 = s->gate_up; b->intermediate_bf16 = s->intermediate; b->expert_out_bf16 = s->expert_out; b->shared_out_bf16 = s->shared_out;
	b->router_logits = s->router_logits; b->selection_scores = s->selection_scores; b->selected_pools = s->selected_pools; b->selected_positions = s->selected_positions;
	b->route_expert = s->route_expert; b->route_weight = s->route_weight; b->route_source_token = s->route_source_token; b->route_packed_row = s->route_packed_row; b->route_fault = step->route_fault;
	b->group_row_offset = s->group_row_offset; b->group_tile_prefix_w1 = s->group_tile_prefix_w1; b->group_tile_prefix_w2 = s->group_tile_prefix_w2;
	b->fused_qkvb_bf16 = s->fused_qkvb; b->fused_decay_gate_bf16 = s->fused_decay_gate; b->kda_decay_latent_bf16 = s->kda_decay_latent; b->kda_beta_logit = s->kda_beta_logit;
	b->kda_gate_bf16 = s->kda_gate; b->kda_gate_latent_bf16 = s->kda_gate_latent; b->kda_decay_logit_bf16 = s->kda_decay_logit; b->kda_retention = s->kda_retention; b->kda_write_gate = s->kda_write_gate;
	b->hc_mixes_f32 = s->hc_mixes; b->hc_pre_f32 = s->hc_pre; b->hc_post_f32 = s->hc_post; b->hc_comb_f32 = s->hc_comb; b->hc_collapsed_bf16 = s->collapsed; b->hc_snapshot_bf16 = s->snapshot;
	b->shard_query_gathered_bf16 = s->shard_query_gathered; b->shard_partials_f32 = s->shard_partials; b->shard_partials_received_f32 = s->shard_partials_received;
	b->index_owner_rank = s->base.tp_rank; b->index_owner_degree = s->base.tp_degree; b->index_local_scores = s->index_local_scores; b->index_gathered_scores = (const float *)s->shard_query_gathered;
	b->single_sequence = step->sequences == 1u ? 1u : 0u; b->sequence_of_row = step->sequence_of_row; b->context_length = step->context_length; b->positions = step->positions;
	if ( step->tree ) { b->slots = step->slots; b->fork_positions = step->fork_positions; b->slot_offsets = step->slot_offsets; b->parent_rows = step->parent_rows; b->state_loads = step->state_loads; b->state_saves = step->state_saves; b->kda_snapshots = s->kda_snapshots; }
	b->kda_state_index = step->recurrent_index; b->sequence_row_begin = step->sequence_row_begin; b->sequence_row_indices = step->sequence_row_indices;
	b->shard_query_stride = SparkGlm5NextKvShardQueryStride(step->rows, D); b->shard_partial_stride = SparkGlm5NextKvShardPartialStride(step->rows, D, UINT32_MAX);
	if ( w->kda_ordinal != G5N_NO_ORDINAL )
	{
		const uint64_t ws = (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes, w0 = (uint64_t)w->kda_ordinal * s->base.slots * s->kda_window_slot_bytes;
		b->kda_state_pool = s->kda_state + (uint64_t)w->kda_ordinal * s->base.slots * s->kda_state_slot_bytes; b->kda_state_slot_bytes = (uint32_t)s->kda_state_slot_bytes;
		b->kda_q_window = (uint16_t *)(s->kda_windows + w0); b->kda_k_window = (uint16_t *)(s->kda_windows + ws + w0); b->kda_v_window = (uint16_t *)(s->kda_windows + 2u * ws + w0);
		b->kda_q_input = b->q_bf16; b->kda_k_input = b->kv_slot_bf16; b->kda_v_input = b->gate_up_bf16;
		if ( !step->commit )
		{
			const uint64_t rep = (uint64_t)w->kda_ordinal * s->verify_rows, rqk = (uint64_t)b->kda_heads * G5N_KDA_KEY;
			b->kda_q_input = s->replay_inputs + rep * 3u * rqk; b->kda_k_input = b->kda_q_input + s->verify_rows * rqk; b->kda_v_input = b->kda_k_input + s->verify_rows * rqk;
			b->kda_retention = s->replay_retention + rep * rqk; b->kda_write_gate = s->replay_write_gate + rep * b->kda_heads;
		}
	}
	if ( w->dsa_ordinal != G5N_NO_ORDINAL ) { b->cache = s->latent_views[w->dsa_ordinal]; b->index_cache = s->index_views[w->dsa_ordinal]; }
}

static inline SparkStatus Glm5NextLatentShardOf(const void *m, const SparkStageRunnerKv *kv, SparkKvShard *sh)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)m;
	*sh = SparkGlm5NextKvShardLatent(s->base.tp_rank, s->base.tp_degree);
	if ( kv->context_shard.degree != sh->degree || kv->context_shard.rank != sh->rank || kv->context_shard.grain != sh->grain )
	{ fprintf(stderr, "sparkpipe_glm5_next: KV attach refused: shard %u/%u grain %u\n", kv->context_shard.rank, kv->context_shard.degree, kv->context_shard.grain); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextIndexShardOf(const void *m, const SparkStageRunnerKv *kv, SparkKvShard *sh)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)m;
	(void)kv; *sh = SparkGlm5NextKvShardIndex(s->base.tp_rank, s->base.tp_degree);
	return SPARK_STATUS_OK;
}

static inline void Glm5NextKvDescs(CudaStageKvViewDesc kv[2])
{
	memset(kv, 0, 2u * sizeof(*kv));
	kv[0].pool = 0u; kv[0].layers = G5N_DSA_LAYERS; kv[0].page_slots = G5N_PAGE_SLOTS; kv[0].page_bytes = G5N_KV_PAGE_BYTES; kv[0].slot_bytes = G5N_KV_SLOT_BYTES; kv[0].views_offset = offsetof(Glm5NextModelState, latent_views); kv[0].shard_of = Glm5NextLatentShardOf;
	kv[1].pool = 1u; kv[1].layers = G5N_DSA_LAYERS; kv[1].page_slots = G5N_PAGE_SLOTS; kv[1].page_bytes = G5N_INDEX_KV_PAGE_BYTES; kv[1].slot_bytes = G5N_INDEX_KV_SLOT_BYTES; kv[1].views_offset = offsetof(Glm5NextModelState, index_views); kv[1].shard_of = Glm5NextIndexShardOf;
}

static inline uint32_t Glm5NextRecurrentParts(const Glm5NextModelState *s, CudaStageRecurrent *p)
{
	const uint64_t w = (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes;
	p[0].pool = s->kda_state; p[0].width = s->kda_state_slot_bytes; p[0].layers = G5N_KDA_LAYERS;
	for ( uint32_t i = 0u; i < 3u; ++i ) { p[i + 1u].pool = s->kda_windows + i * w; p[i + 1u].width = s->kda_window_slot_bytes; p[i + 1u].layers = G5N_KDA_LAYERS; }
	return 4u;
}

static inline SparkStatus Glm5NextRound(Glm5NextModelState *s, SparkGpuStream stream, uint32_t op, uint32_t rows, const void *local, void *full)
{
	if ( s->base.tp_degree <= 1u ) return SPARK_STATUS_OK;
	if ( !rows || rows > s->collective_capacity ) { fprintf(stderr, "%s: %u-seq collective exceeds %u\n", s->cfg->tag, rows, s->collective_capacity); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	return CudaStageRound(&s->base, stream, op, rows, 0u, local, full);
}
static inline SparkStatus Glm5NextRoundNoWire(Glm5NextModelState *s, SparkGpuStream stream, uint32_t op, uint32_t rows, const void *local, void *full)
{
	if ( s->base.tp_degree <= 1u ) return SPARK_STATUS_OK;
	if ( !rows || rows > s->collective_capacity ) { fprintf(stderr, "%s: %u-seq collective exceeds %u\n", s->cfg->tag, rows, s->collective_capacity); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	return CudaStageRoundNoWire(&s->base, stream, op, rows, 0u, local, full);
}

static inline SparkStatus Glm5NextLatentAttention(Glm5NextModelState *s, const Glm5NextLayerBuffers *b, const SparkStageRunnerStep *step, uint32_t ctx, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, layer = b->layer_index, D = s->base.tp_degree;
	const uint32_t qseqs = SparkGlm5NextKvShardQuerySequences(rows, D), ls = Glm5NextLocalStride(s, ctx), cand = Glm5NextIndexCandidates(rows, ls);
	const uint32_t iseqs = ctx > G5N_SELECTED ? SparkGlm5NextIndexCpGatherSequences(rows, cand ? 2u * Glm5NextIndexKeep() : ls) : 0u;
	const uint32_t combine = !iseqs || qseqs + iseqs <= s->collective_capacity ? 1u : 0u;
	const uint32_t total_ctx = step->gather_context && step->gather_context <= s->context_capacity ? step->gather_context : 0u;
	const uint32_t old_ctx = total_ctx > rows ? total_ctx - rows : 0u, prior_lk = old_ctx ? SparkKvShardGatherKeys(b->cache.shard, old_ctx) : 0u;
	const uint64_t ub = (uint64_t)G5N_HIDDEN * 2u, pcap = (uint64_t)D * SparkGlm5NextKvShardPartialStrideCapacity(D, s->base.max_rows) * 4u;
	const uint32_t kv_pu = (D > 1u && prior_lk) ? (uint32_t)(((uint64_t)prior_lk * G5N_KV_SLOT_BYTES + ub - 1u) / ub) : 0u;
	const uint64_t kv_rs = (uint64_t)kv_pu * ub, gcap = (uint64_t)D * (SparkGlm5NextKvShardQueryStride(s->base.max_rows, D) + (uint64_t)SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, Glm5NextLocalStride(s, s->context_capacity)) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS * 2u) * 2u;
	const uint32_t sparse = ctx > G5N_SELECTED ? 1u : 0u, keep = Glm5NextIndexKeep(), sslice = (rows + D - 1u) / D, prows = sslice * D, ie = cand ? 4u * keep : 2u * ls;
	const uint32_t ublks = (rows + 7u) / 8u, ucap = 8u * G5N_INDEX_WIDTH;
	const uint64_t upb = (uint64_t)ublks * ucap * 4u, umb = (((uint64_t)ublks * ucap + 15u) & ~UINT64_C(15)), utb = upb + umb + (uint64_t)ublks * 4u;
	const uint64_t ia2a = (uint64_t)prows * ie * 2u;
	const uint32_t ifits = !sparse || (ie <= G5N_HIDDEN && sslice <= s->collective_capacity && ia2a <= pcap && ia2a <= gcap && (uint64_t)prows * keep * 4u <= pcap && utb <= pcap) ? 1u : 0u;
	Glm5NextLayerBuffers lb = *b;
	SparkStatus st;
	if ( b->prefill_unified && rows >= 256u && b->attn_heads == 4u && total_ctx >= rows && kv_pu <= s->collective_capacity && (uint64_t)total_ctx * G5N_KV_SLOT_BYTES <= pcap && kv_rs <= pcap && (uint64_t)D * kv_rs <= gcap && ifits )
	{
		uint16_t *kv_all = (uint16_t *)b->shard_partials_received_f32;
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextAttentionHead(b, rows, ctx, sms, stream, 1u, sparse ? b->shard_partials_f32 : 0, kv_all, total_ctx), "attention head", layer, 1u);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( st == SPARK_STATUS_OK && sparse )
		{
			const uint32_t pools = SparkGlm5NextIndexCpPools(ctx);
			if ( prows > rows )
			{
				const uint64_t pe = (uint64_t)(prows - rows) * (cand ? keep : ls);
				const SparkGpuError e = cand ? Glm5NextSkl2_g5n_pad_candidates_256((uint32_t)((pe + G5N_THREADS - 1u) / G5N_THREADS), 1u, 1u, 0u, 1u, stream, b->shard_partials_f32, rows, prows, keep)
					: Glm5NextSkl2_g5n_pad_floats_256((uint32_t)((pe + G5N_THREADS - 1u) / G5N_THREADS), 1u, 1u, 0u, 1u, stream, b->shard_partials_f32, rows, prows, ls);
				if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, sslice, ie, b->shard_partials_f32, b->shard_query_gathered_bf16);
			if ( st == SPARK_STATUS_OK )
			{
				const uint32_t of = s->base.tp_rank * sslice, orows = of < rows ? (rows - of < sslice ? rows - of : sslice) : 0u;
				if ( orows )
				{
					const SparkGpuError e = cand ? LmIndexShardCandidateScatterLaunchC(b->shard_query_gathered_bf16, (uint64_t)sslice * keep, D, keep, orows, pools, b->selection_scores, stream)
						: Glm5NextSkl2_g5n_pool_permute_256(orows, 1u, 1u, 0u, 1u, stream, b->shard_query_gathered_bf16, b->selection_scores, pools, ls, (uint64_t)sslice * ls * 4u, D, b->sequence_of_row + of, b->context_length, b->positions + of, G5N_SELECTED, 1u, 1u);
					if ( e != SPARK_GPU_SUCCESS || LmTopkExactRowsLaunchC(b->selection_scores, orows, pools, keep, b->selected_pools, stream, b->sequence_of_row + of, b->context_length, b->positions + of, G5N_SELECTED, G5N_KPOOL) != SPARK_GPU_SUCCESS || SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, sslice, 2u * keep, b->selected_pools, b->shard_partials_f32);
				if ( st == SPARK_STATUS_OK && Glm5NextSkl2_g5n_pool_expand_256(rows, 1u, 1u, 0u, 1u, stream, b->shard_partials_f32, b->sequence_of_row, b->context_length, b->positions, b->selected_positions, rows, G5N_SELECTED, 1u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		if ( st == SPARK_STATUS_OK && old_ctx )
		{
			if ( Glm5NextSkl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, b->sequence_of_row, old_ctx, s->gather_seq, s->gather_offset, s->gather_prior_ctx) != SPARK_GPU_SUCCESS ||
				LmKvShardGatherPackRangeLaunchC(b->cache, s->gather_seq, s->gather_offset, s->gather_prior_ctx, 1u, 0u, LM_KV_SHARD_KEYS_ALL, prior_lk, (uint8_t *)b->shard_partials_f32, G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pu, 0u, b->shard_partials_f32, b->shard_query_gathered_bf16);
			if ( st == SPARK_STATUS_OK && Glm5NextSkl2_g5n_unpack_prior_kv_64(prior_lk, D, 1u, 0u, 1u, stream, b->cache.shard.degree, b->cache.shard.grain, b->shard_query_gathered_bf16, kv_rs, prior_lk, old_ctx, kv_all) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( st == SPARK_STATUS_OK )
		{
			uint8_t *u = (uint8_t *)b->shard_partials_f32;
			const SparkGpuError e = sparse
				? ((LmPrefillSparseUnionLaunchC(8u, G5N_INDEX_WIDTH, ublks, b->selected_positions, b->positions, rows, 0, ucap, (uint32_t *)u, u + upb, (uint32_t *)(u + upb + umb), stream) == SPARK_GPU_SUCCESS)
					? Glm5NextSkl2_g5n_mla_gather_prefill_sparse_256(ublks, 1u, 1u, 79264u, 1u, stream, b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions, (float)G5N_QK_SCALE, b->attention_latent_bf16, rows, total_ctx, (uint32_t *)u, u + upb, (uint32_t *)(u + upb + umb), ucap)
					: SPARK_GPU_ERROR_UNKNOWN)
				: Glm5NextSkl2_g5n_mla_gather_prefill_dense_256(ublks, 1u, 1u, 79264u, 1u, stream, b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions, (float)G5N_QK_SCALE, b->attention_latent_bf16, rows, total_ctx, 0, 0, 0, 0u);
			st = CudaStageCheckLaunch(s->cfg->tag, e == SPARK_GPU_SUCCESS ? Glm5NextLaunched() : LM_LAUNCH_ERR_LAUNCH, "attention gather prefill", layer, 1u);
		}
		return st == SPARK_STATUS_OK ? CudaStageCheckLaunch(s->cfg->tag, Glm5NextAttentionOutput(b, rows, sms, stream), "attention output", layer, 1u) : st;
	}
	if ( D == 1u ) {
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextAttentionHead(b, rows, ctx, sms, stream, 1u, cand ? (float *)b->shard_query_gathered_bf16 : 0, 0, 0u), "attention head", layer, 1u);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( st == SPARK_STATUS_OK && iseqs ) st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextIndexSelect(b, rows, ctx, stream, cand ? (const float *)b->shard_query_gathered_bf16 : b->index_local_scores, 0u, 0u), "index select", layer, 1u);
		if ( st == SPARK_STATUS_OK ) st = CudaStageCheckLaunch(s->cfg->tag, LmLatentShardAttendHeadsLaunchC(G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, G5N_LATENT, 0u, LmKvShardToAnyView(lb.cache), lb.query_latent_bf16, lb.shard_query_stride, lb.attn_heads, lb.attn_heads, lb.sequence_of_row, lb.context_length, lb.positions, lb.selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED, (float)G5N_QK_SCALE, lb.shard_partials_f32, lb.shard_partial_stride, lb.attn_heads, 1u, rows, stream, 0, 0, 4u, lb.fork_positions, lb.slot_offsets) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH, "attention partial", layer, 1u);
		if ( st == SPARK_STATUS_OK ) st = CudaStageCheckLaunch(s->cfg->tag, LmLatentShardMergeLaunchC(G5N_LATENT, b->shard_partials_f32, b->shard_partial_stride, 1u, b->attn_heads, b->attention_latent_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? Glm5NextAttentionOutput(b, rows, sms, stream) : LM_LAUNCH_ERR_LAUNCH, "attention merge", layer, 1u);
		return st; }
	CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextAttentionHead(b, rows, ctx, sms, stream, combine, (combine && iseqs) ? (float *)(b->query_latent_bf16 + (uint64_t)qseqs * G5N_HIDDEN) : 0, 0, 0u), "attention head", layer, 1u);
	CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( combine )
	{
		if ( st == SPARK_STATUS_OK ) st = (iseqs != 0u ? Glm5NextRoundNoWire : Glm5NextRound)(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, qseqs + iseqs, b->query_latent_bf16, b->shard_query_gathered_bf16);
		if ( st == SPARK_STATUS_OK && iseqs )
		{
			lb.shard_query_stride = (uint64_t)(qseqs + iseqs) * G5N_HIDDEN;
			st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextIndexSelect(&lb, rows, ctx, stream, (const float *)(b->shard_query_gathered_bf16 + (uint64_t)qseqs * G5N_HIDDEN), (uint64_t)(qseqs + iseqs) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS, 0u), "index select", layer, 1u);
		}
	}
	else
	{
		if ( st == SPARK_STATUS_OK ) st = Glm5NextRoundNoWire(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, iseqs, cand ? (const void *)b->selection_scores : (const void *)b->index_local_scores, (void *)b->index_gathered_scores);
		if ( st == SPARK_STATUS_OK )
		{
			const int32_t ts = Glm5NextIndexSelect(b, rows, ctx, stream, 0, 0u, 0u);
			st = CudaStageCheckLaunch(s->cfg->tag, ts == LM_LAUNCH_OK ? Glm5NextAttentionQueryProject(b, rows, sms, stream) : ts, "attention tail", layer, 1u);
		}
		if ( st == SPARK_STATUS_OK ) st = Glm5NextRound(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, qseqs, b->query_latent_bf16, b->shard_query_gathered_bf16);
	}
	if ( st == SPARK_STATUS_OK )
		st = CudaStageCheckLaunch(s->cfg->tag, LmLatentShardAttendHeadsLaunchC(G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, G5N_LATENT, 0u, LmKvShardToAnyView(lb.cache), lb.shard_query_gathered_bf16, lb.shard_query_stride, lb.attn_heads, lb.attn_heads * lb.cache.shard.degree, lb.sequence_of_row, lb.context_length, lb.positions, lb.selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED, (float)G5N_QK_SCALE, lb.shard_partials_f32, lb.shard_partial_stride, lb.attn_heads, 1u, rows, stream, 0, 0, 4u, lb.fork_positions, lb.slot_offsets) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH, "attention partial", layer, 1u);
	if ( st == SPARK_STATUS_OK ) st = Glm5NextRound(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, SparkGlm5NextKvShardPartialSequences(rows, D, UINT32_MAX), b->shard_partials_f32, b->shard_partials_received_f32);
	if ( st == SPARK_STATUS_OK )
		st = CudaStageCheckLaunch(s->cfg->tag, LmLatentShardMergeLaunchC(G5N_LATENT, b->shard_partials_received_f32, b->shard_partial_stride, b->cache.shard.degree, b->attn_heads, b->attention_latent_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? Glm5NextAttentionOutput(b, rows, sms, stream) : LM_LAUNCH_ERR_LAUNCH, "attention merge", layer, 1u);
	return st;
}

static inline SparkStatus Glm5NextTapStreams(const Glm5NextModelState *s, const Glm5NextFrame *f, const uint16_t *streams, uint32_t layer)
{
	if ( !s->tap_slab || s->tap_output[layer] < 0 ) return SPARK_STATUS_OK;
	const uint64_t off = (uint64_t)f->step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[layer] * G5N_HIDDEN;
	return NormSkl2_lm_stream_mean_rows_pdl((G5N_HIDDEN + G5N_THREADS - 1u) / G5N_THREADS, f->step->rows, 1u, 0u, 1u, f->stream, streams, s->tap_slab + off, f->step->rows, G5N_HC, G5N_HIDDEN, s->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Glm5NextHyperNorm(Glm5NextModelState *s, Glm5NextFrame *f, uint32_t layer, Glm5NextPart part)
{
	const Glm5NextLayerWeights *w = &s->layers[layer];
	const uint16_t *si = f->stream_bank ? s->snapshot : s->streams;
	uint16_t *so = f->stream_bank ? s->streams : s->snapshot;
	const uint16_t *po = f->post_pending ? f->b.attention_out_bf16 : 0;
	const bool ffn = part == GLM5_NEXT_FFN_PART;
	f->b.prenormed = 1u;
	if ( f->post_pending ) { f->stream_bank ^= 1u; f->post_pending = 0u; }
	SparkStatus st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextHcPostNorm(&f->b, si, po, so, ffn ? w->hc_ffn_fn : w->hc_attn_fn, ffn ? w->hc_ffn_base : w->hc_attn_base, ffn ? w->hc_ffn_scale : w->hc_attn_scale, ffn ? w->post_attn_norm : w->attn_norm, f->step->rows, f->stream), ffn ? "ffn hc site" : "attention hc site", layer, 1u);
	if ( st == SPARK_STATUS_OK && !ffn && layer > 0u ) st = Glm5NextTapStreams(s, f, so, layer - 1u);
	return st;
}

static inline SparkStatus Glm5NextStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *stream_void)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
	memset(f, 0, sizeof(*f));
	f->step = step; f->stream = (SparkGpuStream)stream_void;
	f->context = step->commit && step->gather_context && step->gather_context <= s->context_capacity ? step->gather_context : s->context_capacity;
	if ( f->context < G5N_KPOOL ) f->context = G5N_KPOOL;
	if ( !s->base.kv_attached || !step->rows || step->rows > s->base.max_rows || !step->sequences || step->sequences > s->base.slots || !step->recurrent_index || !step->sequence_row_begin || !step->sequence_row_indices || (!step->commit && step->rows > s->verify_rows) ||
		(step->tree && (step->commit || step->sequences != 1u || !step->slots || !step->fork_positions || !step->slot_offsets || !step->parent_rows || !step->state_loads || !step->state_saves || !s->kda_snapshots)) )
	{ fprintf(stderr, "%s: step refused rows=%u seqs=%u commit=%u kv=%u\n", s->cfg->tag, step->rows, step->sequences, step->commit, s->base.kv_attached); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( Glm5NextSkl2_hc_expand_streams_256(((G5N_HIDDEN >> 3u) + G5N_THREADS - 1u) / G5N_THREADS, step->rows, 1u, 0u, 1u, f->stream, step->hidden_bf16, s->streams, G5N_HC, G5N_HIDDEN, step->rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextStepLayer(void *model, void *frame_void, uint32_t layer, void *queue)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkStatus st;
	(void)queue;
	Glm5NextBindLayer(s, step, layer, &f->b);
	st = Glm5NextHyperNorm(s, f, layer, GLM5_NEXT_ATTENTION_PART);
	if ( st == SPARK_STATUS_OK )
	{
		if ( SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer) )
		{
			CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextKda(&f->b, step->rows, step->sequences, step->commit, step->multiprocessors, f->stream), "kda", layer, 1u);
			CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		}
		else st = Glm5NextLatentAttention(s, &f->b, step, f->context, f->stream);
	}
	if ( st == SPARK_STATUS_OK ) st = Glm5NextRound(s, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, step->rows, f->b.attention_out_bf16, f->b.attention_out_bf16);
	if ( st == SPARK_STATUS_OK ) { f->post_pending = 1u; st = Glm5NextHyperNorm(s, f, layer, GLM5_NEXT_FFN_PART); }
	if ( st == SPARK_STATUS_OK )
	{
		if ( layer >= G5N_FIRST_ROUTED )
		{
			const void *w1 = 0, *w2 = 0;
			const uint32_t ahead = step->rows == 1u && s->base.services->expert_weights_ahead && s->base.services->expert_weights_ahead(s->base.services->context, layer, step->rows * G5N_TOP_K, &w1, &w2) == SPARK_STATUS_OK && w1 && w2 ? 1u : 0u;
			if ( ahead ) { f->b.expert_w1_weight = w1; f->b.expert_w2_weight = w2; if ( LmWeightCodecScaleEncodingC(s->cfg->expert_codec) != LM_SCALE_ENCODING_NONE ) { f->b.expert_w1_scale = (const uint8_t *)w1 - f->b.w->expert_w1_offset + f->b.w->expert_w1_scale_offset; f->b.expert_w2_scale = (const uint8_t *)w2 - f->b.w->expert_w2_offset + f->b.w->expert_w2_scale_offset; } }
			st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextMoeRoute(&f->b, step->rows, step->multiprocessors, f->stream, ahead && Glm5NextMoeB1Fused(s->cfg->expert_codec, &f->b, step->rows) ? 1u : 0u), "moe route", layer, 1u);
			if ( st == SPARK_STATUS_OK && !ahead ) st = s->base.services->expert_weights(s->base.services->context, layer, f->b.group_row_offset, step->rows * G5N_TOP_K, &w1, &w2);
			if ( st == SPARK_STATUS_OK )
			{
				if ( !ahead ) { f->b.expert_w1_weight = w1; f->b.expert_w2_weight = w2; if ( LmWeightCodecScaleEncodingC(s->cfg->expert_codec) != LM_SCALE_ENCODING_NONE ) { f->b.expert_w1_scale = (const uint8_t *)w1 - f->b.w->expert_w1_offset + f->b.w->expert_w1_scale_offset; f->b.expert_w2_scale = (const uint8_t *)w2 - f->b.w->expert_w2_offset + f->b.w->expert_w2_scale_offset; } }
				st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextMoeExpertsC(s->cfg->expert_codec, &f->b, step->rows, step->multiprocessors, f->stream), "moe experts", layer, 1u);
				s->base.services->layer_done(s->base.services->context, layer);
			}
		}
		else { st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextDenseMlp(&f->b, step->rows, step->multiprocessors, f->stream), "dense mlp", layer, 1u); s->base.services->layer_done(s->base.services->context, layer); }
	}
	if ( st == SPARK_STATUS_OK ) st = Glm5NextRound(s, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, step->rows, f->b.attention_out_bf16, f->b.attention_out_bf16);
	if ( st == SPARK_STATUS_OK )
	{
		if ( layer + 1u < G5N_LAYERS ) f->post_pending = 1u;
		else
		{
			const uint16_t *src = f->stream_bank ? s->snapshot : s->streams;
			f->stream_bank = 0u;
			const int32_t pe = (LmIsAligned16(f->b.attention_out_bf16) && LmIsAligned16(src) && LmIsAligned16(s->streams))
				? (Glm5NextSkl2_g5n_hc_post_vec_256(step->rows, 1u, 1u, 0u, 1u, f->stream, f->b.attention_out_bf16, src, f->b.hc_post_f32, f->b.hc_comb_f32, s->streams, step->rows) == SPARK_GPU_SUCCESS ? Glm5NextLaunched() : LM_LAUNCH_ERR_LAUNCH)
				: (LmHcPostBf16_4C(1u, step->rows, G5N_HIDDEN / G5N_THREADS, f->stream, f->b.attention_out_bf16, src, f->b.hc_post_f32, f->b.hc_comb_f32, s->streams, G5N_HIDDEN) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
			st = CudaStageCheckLaunch(s->cfg->tag, pe, "ffn hc post", layer, 1u);
			if ( st == SPARK_STATUS_OK ) st = Glm5NextTapStreams(s, f, s->streams, layer);
		}
	}
	return st;
}

static inline SparkStatus Glm5NextStepEnd(void *model, void *frame_void, SparkStatus st, void *queue)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
	(void)queue;
	if ( st == SPARK_STATUS_OK )
	{
		const uint32_t rows = f->step->rows;
		if ( Glm5NextSkl2_hc_streams_mean_256(rows, 1u, 1u, 0u, 1u, f->stream, s->streams, s->streams_mean, G5N_HIDDEN, rows) != SPARK_GPU_SUCCESS ||
			NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, f->stream, s->streams_mean, s->final_norm, f->step->hidden_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS ||
			SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
		else { s->steps++; if ( rows > f->step->sequences ) s->prefill_rows += rows; }
	}
	return st;
}

CUDA_STAGE_DEFINE_STEP(Glm5NextStep, Glm5NextStepBegin, Glm5NextStepLayer, Glm5NextStepEnd, Glm5NextFrame, G5N_LAYERS)

static inline SparkStatus Glm5NextOpenWith(const Glm5NextConfig *cfg, const SparkStageRunnerModelOpen *req, void **model_out, SparkStageRunnerModelGeometry *g)
{
	const SparkStageRunnerConfiguration *cf = req ? req->configuration : 0; const SparkStageRunnerServices *sv = req ? req->services : 0;
	CudaStageKvViewDesc kv[2]; CudaStageRecurrent parts[4]; SparkStatus st;
	if ( !cf || !sv || !model_out || !g ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( cf->stage_count != 1u || cf->tp_degree != cfg->tp_degree || cf->tp_degree == 0u || cf->tp_rank >= cf->tp_degree || !cf->max_input_row_count || !cf->state_budget_bytes || (cf->tp_degree > 1u && !cf->device_collective) || !cf->kv_pages_per_sequence || cf->resident_sequence_capacity > cf->max_active_sequence_count )
	{ fprintf(stderr, "%s: runner must be 1 TP%u stage with collective and KV pages\n", cfg->tag, cfg->tp_degree); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	Glm5NextModelState *s = (Glm5NextModelState *)calloc(1u, sizeof(*s));
	if ( !s ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->cfg = cfg; s->base.services = sv; s->base.tp_degree = cf->tp_degree; s->base.tp_rank = cf->tp_rank; s->base.max_rows = cf->max_input_row_count;
	s->base.slots = cf->resident_sequence_capacity > cf->max_active_sequence_count ? cf->resident_sequence_capacity : cf->max_active_sequence_count;
	s->context_capacity = cf->kv_pages_per_sequence * G5N_PAGE_SLOTS; s->collective_capacity = cf->device_collective ? cf->device_collective->max_active_sequence_count : s->base.max_rows;
	s->kda_state_slot_bytes = (uint64_t)(G5N_KDA_HEADS / s->base.tp_degree) * G5N_KDA_KEY * G5N_KDA_VALUE * 4u;
	s->kda_window_slot_bytes = (uint64_t)(G5N_KDA_HEADS / s->base.tp_degree) * G5N_KDA_KEY * G5N_KDA_CONV * 2u; s->verify_rows = cfg->verify_rows;
	for ( uint32_t l = 0u; l < G5N_LAYERS; ++l ) { s->tap_output[l] = -1; s->layers[l].kda_ordinal = Glm5NextKdaOrdinal(l); s->layers[l].dsa_ordinal = SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(l) ? G5N_NO_ORDINAL : l / SPARK_GLM5_NEXT_MODEL_ATTENTION_PERIOD; }
	const uint32_t D = s->base.tp_degree, ls = Glm5NextLocalStride(s, s->context_capacity), keep2 = 2u * Glm5NextIndexKeep();
	const uint32_t small_r = s->base.max_rows < G5N_POOL_ROWS_MIN - 1u ? s->base.max_rows : G5N_POOL_ROWS_MIN - 1u;
	const uint32_t is_small = SparkGlm5NextIndexCpGatherSequences(small_r, ls), is_large = SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, ls > keep2 ? keep2 : ls);
	const uint32_t is_max = is_small > is_large ? is_small : is_large;
	if ( D > SPARK_KV_SHARD_MAX_DEGREE || (G5N_HEADS % D) != 0u || (G5N_KDA_HEADS % D) != 0u || (G5N_EXPERTS % D) != 0u || (G5N_DENSE_INTER % D) != 0u || (G5N_EXPERT_INTER % D) != 0u ||
		!SparkKvShardValid(SparkGlm5NextKvShardLatent(0u, D), G5N_PAGE_SLOTS) || !SparkKvShardValid(SparkGlm5NextKvShardIndex(0u, D), G5N_PAGE_SLOTS) ||
		(D > 1u && (is_max > s->collective_capacity || SparkGlm5NextKvShardPartialSequences(s->base.max_rows, D, UINT32_MAX) > s->collective_capacity || SparkGlm5NextKvShardQuerySequences(s->base.max_rows, D) > s->collective_capacity || s->base.max_rows > s->collective_capacity)) )
	{ Glm5NextFree(s); free(s); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	memset(g, 0, sizeof(*g));
	st = Glm5NextPackOpen(s, cf->rank_pack_path, cfg->expert_codec, g);
	if ( st == SPARK_STATUS_OK ) st = Glm5NextAllocate(s, 0u);
	if ( st == SPARK_STATUS_OK ) {
		void **f[G5N_SCRATCH_FIELDS]; Glm5NextModelState *donor = (Glm5NextModelState *)malloc(sizeof(*donor));
		if ( !donor ) st = SPARK_STATUS_CAPACITY_EXCEEDED;
		else {
			memcpy(donor, s, sizeof(*donor)); for ( uint32_t i = 0u, n = Glm5NextScratch(donor, f); i < n; ++i ) *f[i] = 0;
			s->lane_scratch = donor;
			for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES && st == SPARK_STATUS_OK; ++l ) if ( (s->base.lane_states[l] = calloc(1u, sizeof(Glm5NextModelState))) == 0 ) st = SPARK_STATUS_CAPACITY_EXCEEDED;
			if ( st == SPARK_STATUS_OK ) st = Glm5NextAllocate(donor, 1u); } }
	if ( st != SPARK_STATUS_OK ) { Glm5NextFree(s); free(s); return st; }
	g->hidden = G5N_HIDDEN; g->vocab = G5N_VOCAB; g->total_layers = G5N_LAYERS; g->first_layer = 0u; g->layer_count = G5N_LAYERS; g->rms_epsilon = G5N_EPS; g->pack_bytes = s->file_bytes; g->head_prenormed = 1u;
	Glm5NextKvDescs(kv); CudaStageKvGeometryC(kv, 2u, g); g->kv_shard = SparkGlm5NextKvShardLatent(s->base.tp_rank, D);
	g->recurrent_bytes = CudaStageRecurrentBytes(parts, Glm5NextRecurrentParts(s, parts)); g->tree_verify = s->verify_rows ? 1u : 0u; g->tree_slot_grain = G5N_KPOOL * D;
	g->experts = G5N_EXPERTS; g->top_k = G5N_TOP_K; g->expert_w1_offset = s->expert_w1_offset; g->expert_w2_offset = s->expert_w2_offset;
	fprintf(stderr, "%s: rank %u/%u rows=%u slots=%u context=%u collective=%u pack=%llu bytes recurrent=%llu bytes per slot\n", cfg->tag, s->base.tp_rank, D, s->base.max_rows, s->base.slots, s->context_capacity, s->collective_capacity, (unsigned long long)s->file_bytes, (unsigned long long)g->recurrent_bytes);
	*model_out = s; return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextManifestCheck(void *m, const SparkWeightdManifest *mf)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)m; uint64_t cov = 0u;
	for ( uint32_t i = 0u; i < s->entry_count; ++i ) {
		const Glm5NextPackEntry *e = &s->entries[i];
		if ( e->tensor_kind != GLM5_NEXT_T_EXPERT_UP_GATE && e->tensor_kind != GLM5_NEXT_T_EXPERT_DOWN ) continue;
		const SparkStatus st = SparkExpertPlanesCovered(mf, e->tensor_kind, e->layer_index, e->weight_codec, e->scale_encoding, e->group_count, e->payload_offset, e->payload_bytes, e->scale_offset, e->scale_bytes, &cov);
		if ( st != SPARK_STATUS_OK ) return st; }
	if ( cov != mf->range_count ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextBind(void *m, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *g)
{
	Glm5NextModelState *s = (Glm5NextModelState *)m; (void)g;
	for ( uint32_t i = 0u; i < s->entry_count; ++i ) {
		const Glm5NextPackEntry *e = &s->entries[i]; const void *p = 0;
		if ( e->tensor_kind == GLM5_NEXT_T_EXPERT_UP_GATE || e->tensor_kind == GLM5_NEXT_T_EXPERT_DOWN || e->tensor_kind == GLM5_NEXT_T_EMBEDDING || e->tensor_kind == GLM5_NEXT_T_LM_HEAD || (e->layer_index >= G5N_LAYERS && e->layer_index != GLM5_NEXT_PACK_GLOBAL_LAYER) ) continue;
		if ( SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( e->tensor_kind == GLM5_NEXT_T_FINAL_NORM ) { s->final_norm = p; continue; }
		if ( Glm5NextPlaceTensor(&s->layers[e->layer_index], e->tensor_kind, p) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
	if ( !s->final_norm ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static inline void Glm5NextClose(void *m) { Glm5NextModelState *s = (Glm5NextModelState *)m; if ( s ) { Glm5NextFree(s); free(s); } }
static inline SparkStatus Glm5NextAttachKv(void *m, const SparkStageRunnerKv *kv) { CudaStageKvViewDesc d[2]; Glm5NextKvDescs(d); return CudaStageKvAttachC(((const Glm5NextModelState *)m)->cfg->tag, d, 2u, m, kv); }
static inline SparkStatus Glm5NextRecurrentCopy(void *m, uint32_t tb, uint32_t slot, void *buf, uint64_t bytes, SparkDeviceQueue *st) { const Glm5NextModelState *s = (const Glm5NextModelState *)m; CudaStageRecurrent p[4]; return CudaStageRecurrentCopy(s->cfg->tag, p, Glm5NextRecurrentParts(s, p), s->base.slots, tb, slot, buf, bytes, st); }
static inline SparkStatus Glm5NextResetSlot(void *m, uint32_t slot, SparkDeviceQueue *st) { const Glm5NextModelState *s = (const Glm5NextModelState *)m; CudaStageRecurrent p[4]; return CudaStageRecurrentReset(p, Glm5NextRecurrentParts(s, p), s->base.slots, slot, st); }

static inline void Glm5NextLaneFold(Glm5NextModelState *s)
{
	for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l ) {
		const Glm5NextModelState *c = (const Glm5NextModelState *)s->base.lane_states[l];
		if ( !s->base.lane_bound[l] || !c ) continue;
		s->steps += c->steps - s->base.lane_base[l][0]; s->base.lane_base[l][0] = c->steps;
		s->prefill_rows += c->prefill_rows - s->base.lane_base[l][1]; s->base.lane_base[l][1] = c->prefill_rows; }
}

static inline SparkStatus Glm5NextLane(void *m, uint32_t lane, const SparkStageRunnerStep *step, const SparkStageRunnerServices *sv, void **lm)
{
	Glm5NextModelState *s = (Glm5NextModelState *)m;
	if ( lane >= SPARK_STAGE_RUNNER_LANES || !step || !sv || !lm || !s->base.lane_states[lane] || !s->lane_scratch ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->rows > s->base.max_rows || step->commit == 0u ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	Glm5NextLaneFold(s); Glm5NextModelState *copy = (Glm5NextModelState *)s->base.lane_states[lane];
	memcpy(copy, s, sizeof(*copy)); copy->base.services = sv;
	if ( lane ) {
		copy->replay_inputs = 0; copy->replay_retention = 0; copy->replay_write_gate = 0; copy->kda_snapshots = 0;
		void **dst[G5N_SCRATCH_FIELDS], **src[G5N_SCRATCH_FIELDS]; const uint32_t n = Glm5NextScratch(copy, dst);
		if ( Glm5NextScratch(s->lane_scratch, src) != n ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t i = 0u; i < n; ++i ) *dst[i] = *src[i]; }
	s->base.lane_bound[lane] = 1u; s->base.lane_base[lane][0] = copy->steps; s->base.lane_base[lane][1] = copy->prefill_rows;
	*lm = copy; return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextTapPlan(void *m, const SparkStageRunnerTapPlan *p)
{
	Glm5NextModelState *s = (Glm5NextModelState *)m; char detail[64];
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	snprintf(detail, sizeof(detail), "layer outputs are the mean of the %u streams", G5N_HC);
	return CudaStageTapPlanApplyC(s->cfg->tag, detail, p, s->tap_output, G5N_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline void Glm5NextReport(void *m, uint32_t rank)
{
	Glm5NextModelState *s = (Glm5NextModelState *)m; Glm5NextLaneFold(s);
	const CudaStageReportField f[3] = { { "steps", s->steps }, { "prefill_rows", s->prefill_rows }, { "context_capacity", s->context_capacity } };
	CudaStageReport(s->cfg->report_tag, rank, f, 3u);
}

static inline SparkStatus Glm5NextKeepRows(void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *sv)
{
	Glm5NextModelState *s = (Glm5NextModelState *)m;
	Glm5NextLayerBuffers b;
	SparkStatus st = SPARK_STATUS_OK;
	if ( !kept || step->commit || !step->rows || step->rows > s->verify_rows || !step->sequences || step->sequences > s->base.slots || !step->recurrent_index || !step->sequence_row_begin || !step->sequence_row_indices ||
		(step->tree && (step->sequences != 1u || !step->slots || !step->sequence_of_row)) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < G5N_LAYERS && st == SPARK_STATUS_OK; ++l )
		if ( s->layers[l].kda_ordinal != G5N_NO_ORDINAL )
		{
			Glm5NextBindLayer(s, step, l, &b);
			st = CudaStageCheckLaunch(s->cfg->tag, Glm5NextKdaRecur(&b, step->rows, step->sequences, kept, 1u, (SparkGpuStream)sv), "kda keep", l, 1u);
		}
	if ( st == SPARK_STATUS_OK && step->tree )
		st = CudaStageKeepMoveTwoViewsC(G5N_PAGE_SLOTS, G5N_KV_SLOT_BYTES, s->latent_views, G5N_DSA_LAYERS, G5N_LATENT, G5N_INDEX_KV_SLOT_BYTES, s->index_views, G5N_DSA_LAYERS, G5N_INDEX_PACKED, &s->base, step, kept, sv, true);
	return st;
}
