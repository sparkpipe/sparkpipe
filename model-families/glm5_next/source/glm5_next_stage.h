#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/attn_prefill.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/hc.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/linear_attn.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/project_chain.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/index_shard.cuh"
#include "inference/kernels/topk.cuh"
#include "inference/kernels/topk_exact.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/weight_codec.cuh"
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

#ifdef __cplusplus
#define G5N_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define G5N_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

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
#define G5N_HC_ITERATIONS SPARK_GLM5_NEXT_MODEL_HC_SINKHORN_ITERATIONS
#define G5N_HC_EPS SPARK_GLM5_NEXT_MODEL_HC_EPSILON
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
#define G5N_STREAM_EXPERT_ROWS 512u
#define G5N_STREAM_EXPERT_W2_ROWS 128u
#define G5N_KDA_DELTA_COLUMNS 16u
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

typedef struct Glm5NextConfig
{
	uint32_t tp_degree, expert_codec, verify_rows;
	const char *tag, *weightd_model, *weightd_revision, *report_tag;
} Glm5NextConfig;

typedef struct Glm5NextMultipartDesc
{
	const void *w[5];
	void *d[5];
	uint32_t n[5];
	uint32_t tile_end[4];
	uint32_t pad;
} Glm5NextMultipartDesc;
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
	uint16_t *kv_slot_bf16, *attention_latent_bf16, *attention_value_bf16, *attention_out_bf16;
	uint16_t *gate_up_bf16, *intermediate_bf16, *expert_out_bf16, *shared_out_bf16;
	float *router_logits, *selection_scores, *route_weight;
	uint32_t *selected_pools, *selected_positions, *route_expert, *route_source_token, *route_packed_row, *route_fault;
	uint32_t *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
	uint16_t *fused_qkvb_bf16, *fused_decay_gate_bf16, *kda_decay_latent_bf16, *kda_beta_logit, *kda_gate_bf16, *kda_gate_latent_bf16, *kda_decay_logit_bf16;
	float *kda_retention, *kda_write_gate, *kda_snapshots;
	uint8_t *kda_state_pool;
	uint32_t kda_state_slot_bytes;
	uint16_t *kda_q_window, *kda_k_window, *kda_v_window, *kda_q_input, *kda_k_input, *kda_v_input;
	const uint32_t *kda_state_index, *sequence_row_begin, *sequence_row_indices;
	float *hc_mixes_f32, *hc_pre_f32, *hc_post_f32, *hc_comb_f32;
	uint16_t *hc_collapsed_bf16, *hc_snapshot_bf16;
	LmKvShardView cache, index_cache;
	uint16_t *shard_query_gathered_bf16;
	uint64_t shard_query_stride, shard_partial_stride;
	float *shard_partials_f32, *shard_partials_received_f32;
	const uint32_t *sequence_of_row, *context_length, *positions, *slots, *fork_positions, *slot_offsets, *parent_rows, *state_loads, *state_saves;
	uint32_t index_owner_rank, index_owner_degree, single_sequence, prefill_unified;
	float *index_local_scores;
	const float *index_gathered_scores;
} Glm5NextLayerBuffers;

typedef struct Glm5NextBuffer { void **pointer; uint64_t bytes; } Glm5NextBuffer;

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

typedef struct Glm5NextFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	uint32_t context, post_pending, stream_bank;
	Glm5NextLayerBuffers b;
} Glm5NextFrame;

static inline uint32_t Glm5NextTileShift(uint32_t tile_m) { return tile_m == 128u ? 7u : (tile_m == 64u ? 6u : (tile_m == 32u ? 5u : 4u)); }
static inline uint32_t Glm5NextMoePersistentBlocks(uint32_t sms, uint32_t sh) { return sh <= 49152u ? sms * 2u : sms; }
static inline uint32_t Glm5NextIndexKeep(void) { return G5N_SELECTED / G5N_KPOOL; }
static inline uint32_t Glm5NextIndexCandidates(uint32_t rows, uint32_t local_stride) { return rows >= G5N_POOL_ROWS_MIN && local_stride > 2u * Glm5NextIndexKeep() ? 1u : 0u; }
static inline uint32_t Glm5NextRankHeads(uint32_t total, uint32_t degree) { return total / degree; }
static inline uint32_t Glm5NextLocalStride(const Glm5NextModelState *s, uint32_t ctx) { return SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(ctx), s->base.tp_degree); }

static inline int32_t Glm5NextLaunched(void)
{
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextExactLinearLaunch(const uint16_t *act, const void *w, uint16_t *ob, float *of, uint32_t rows,
	uint32_t k, uint32_t n, uint32_t allow_split, SparkGpuStream stream)
{
	const uint32_t chunks = k >> 3u, use_f32 = of != 0 ? 1u : 0u;
	if ( allow_split != 0u && n <= LM_SKINNY_SPLIT_MAX_OUTPUTS && chunks >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
	{
		if ( Glm5NextSkl2_g5n_exact_split_linear_256((n + 3u) / 4u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, use_f32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	if ( chunks >= 32u )
	{
		if ( Glm5NextSkl2_g5n_exact_linear_l32_r8((n + 3u) / 4u, (rows + 63u) / 64u, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, use_f32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	if ( chunks >= 16u )
	{
		if ( Glm5NextSkl2_g5n_exact_linear_l16_r4((n + 3u) / 4u, (rows + 63u) / 64u, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, use_f32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	return LM_LAUNCH_ERR_SHAPE;
}

static inline int32_t Glm5NextSkinnyMulti(const Glm5NextLayerBuffers *b, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *act,
	uint32_t rows, uint32_t k, SparkGpuStream stream)
{
	if ( rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u && (k & 7u) == 0u && (k >> 3u) >= 16u && LmIsAligned16(act) )
	{
		uint32_t ok = 1u;
		for ( uint32_t i = 0u; i < count; ++i )
			if ( targets[i].output_column_offset != 0u || targets[i].output_row_stride != targets[i].output_dimension || !LmIsAligned16(targets[i].weight) )
				ok = 0u;
		if ( ok != 0u )
		{
			for ( uint32_t i = 0u; i < count; ++i )
			{
				const int32_t st = Glm5NextExactLinearLaunch(act, targets[i].weight, targets[i].output_bf16, targets[i].output_f32, rows, k, targets[i].output_dimension, 0u, stream);
				if ( st != LM_LAUNCH_OK ) return st;
			}
			return LM_LAUNCH_OK;
		}
	}
	return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, act, rows, k, stream,
		rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u ? 1u : 0u, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

static inline int32_t Glm5NextLinear(const Glm5NextLayerBuffers *b, const uint16_t *act, const void *w, uint16_t *out, uint32_t rows,
	uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream stream)
{
	if ( sms == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 16u && k >= 256u && n >= 512u) )
		return LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), act, out, (float *)0, rows, k, n, 0u, 0u, sms, stream);
	if ( b->row_invariant != 0u && rows > LM_SKINNY_ROWS_WIDE && (k & 7u) == 0u && (k >> 3u) >= 16u && LmIsAligned16(act) && LmIsAligned16(w) )
		return Glm5NextExactLinearLaunch(act, w, out, (float *)0, rows, k, n, 1u, stream);
	return LmDenseRowsC(LM_FMT_BF16, w, LmScaleTensorNone(), act, out, (float *)0, rows, k, n, b->row_invariant, sms, stream);
}

static inline int32_t Glm5NextPoolKeyBuildLaunch(LmKvShardView index_cache, const uint32_t *seq_of_row, const uint32_t *ctx_len,
	const float *ape, uint32_t pools, uint32_t owner_rank, uint32_t owner_degree, uint32_t local_stride,
	float *pool_keys_out, uint32_t *pool_ready_out, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_pool_key_build_128(local_stride, 1u, 1u, 0u, 1u, stream, &index_cache, seq_of_row, ctx_len, ape,
		pools, owner_rank, owner_degree, local_stride, pool_keys_out, pool_ready_out) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextPoolScoreLaunch(const uint16_t *q, const uint16_t *hw, LmKvShardView ic, const uint32_t *sor,
	const uint32_t *cl, const uint32_t *rp, const float *ape, uint32_t pools, uint32_t rank, uint32_t deg, uint32_t ls,
	float sm_scale, float hw_scale, float *scores, uint32_t rows, const uint32_t *fp, const uint32_t *so, uint32_t dl,
	uint32_t stride_grid, SparkGpuStream stream)
{
	const uint32_t gx = stride_grid != 0u ? stride_grid : ls;
	const SparkGpuError err = stride_grid != 0u
		? Glm5NextSkl2_g5n_pool_score_stride_256(gx, rows, 1u, 0u, 1u, stream, q, hw, &ic, sor, cl, rp, ape, pools, rank, deg, ls, sm_scale, hw_scale, scores, fp, so, dl)
		: Glm5NextSkl2_g5n_pool_score_256(gx, rows, 1u, 0u, 1u, stream, q, hw, &ic, sor, cl, rp, ape, pools, rank, deg, ls, sm_scale, hw_scale, scores, fp, so, dl);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextPoolScoreRowsLaunch(const uint16_t *q, const uint16_t *hw, LmKvShardView ic, const uint32_t *sor,
	const uint32_t *cl, const uint32_t *rp, const float *ape, uint32_t pools, uint32_t rank, uint32_t deg, uint32_t ls,
	float sm_scale, float hw_scale, float *scores, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_pool_score_rows_256((ls + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS,
		(rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS, 1u, 0u, 1u, stream,
		q, hw, &ic, sor, cl, rp, ape, pools, rank, deg, ls, sm_scale, hw_scale, scores, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextPoolScoreCachedLaunch(const uint16_t *q, const uint16_t *hw, const float *pk, const uint32_t *pr,
	const uint32_t *sor, const uint32_t *cl, const uint32_t *rp, uint32_t pools, uint32_t rank, uint32_t deg, uint32_t ls,
	float sm_scale, float hw_scale, float *scores, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_pool_score_cached_256((ls + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS,
		(rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS, 1u, 0u, 1u, stream,
		q, hw, pk, pr, sor, cl, rp, pools, rank, deg, ls, sm_scale, hw_scale, scores, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextPoolScoreMmaLaunch(const uint16_t *q, const uint16_t *hw, const float *pk, const uint32_t *pr,
	const uint32_t *sor, const uint32_t *cl, const uint32_t *rp, uint32_t pools, uint32_t rank, uint32_t deg, uint32_t ls,
	float sm_scale, float hw_scale, float *scores, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_pool_score_mma_256((ls + 63u) / 64u, (rows + 15u) / 16u, 1u, 77184u, 1u, stream,
		q, hw, pk, pr, sor, cl, rp, pools, rank, deg, ls, sm_scale, hw_scale, scores, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextHcPostNorm(const Glm5NextLayerBuffers *b, const uint16_t *streams_in, const uint16_t *post_out,
	uint16_t *streams_out, const void *fn, const void *base, const void *scale, const void *norm_w, uint32_t rows, SparkGpuStream stream)
{
	if ( fn == 0 || base == 0 || scale == 0 || norm_w == 0 || ((uintptr_t)fn % 16u) != 0u ||
		!LmIsAligned16(streams_in) || !LmIsAligned16(b->hc_collapsed_bf16) || !LmIsAligned16(norm_w) || !LmIsAligned16(b->normed_bf16) ||
		(post_out != 0 && (streams_out == streams_in || !LmIsAligned16(post_out) || !LmIsAligned16(streams_out))) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t chunk_max = rows > 512u ? 512u : rows;
	for ( uint32_t r0 = 0u; r0 < rows; r0 += chunk_max )
	{
		const uint32_t chunk = rows - r0 < chunk_max ? rows - r0 : chunk_max;
		const uint16_t *s_in = streams_in + (uint64_t)r0 * G5N_HC_FLAT;
		uint16_t *s_out = streams_out + (uint64_t)r0 * G5N_HC_FLAT;
		const uint16_t *active = post_out != 0 ? s_out : s_in;
		float *post_p = b->hc_post_f32 + (uint64_t)r0 * G5N_HC;
		float *comb_p = b->hc_comb_f32 + (uint64_t)r0 * (G5N_HC * G5N_HC);
		const uint32_t row_tiles = chunk >= 16u ? 6u : (chunk >= 8u ? 4u : (chunk >= 4u ? 2u : chunk));
		if ( post_out != 0 && chunk < 16u )
		{
			if ( Glm5NextSkl2_g5n_hc_multi_dot24_fuse_post(8u, row_tiles, 1u, 0u, 1u, stream,
				s_in, post_out + (uint64_t)r0 * G5N_HIDDEN, post_p, comb_p, s_out, fn, b->hc_collapsed_bf16, chunk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		else
		{
			if ( post_out != 0 && Glm5NextSkl2_g5n_hc_post_vec_256(chunk, 1u, 1u, 0u, 1u, stream,
				post_out + (uint64_t)r0 * G5N_HIDDEN, s_in, post_p, comb_p, s_out, chunk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			if ( Glm5NextSkl2_g5n_hc_multi_dot24_plain(8u, row_tiles, 1u, 0u, 1u, stream,
				active, 0, 0, 0, 0, fn, b->hc_collapsed_bf16, chunk) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		if ( Glm5NextSkl2_g5n_hc_finish_norm_256(chunk, 1u, 1u, 0u, 1u, stream,
			b->hc_collapsed_bf16, active, scale, base, post_p, comb_p, norm_w, b->normed_bf16 + (uint64_t)r0 * G5N_HIDDEN, chunk) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextHcPostFrom(const Glm5NextLayerBuffers *b, const uint16_t *src, uint16_t *dst, uint32_t rows, SparkGpuStream stream)
{
	if ( LmIsAligned16(b->attention_out_bf16) && LmIsAligned16(src) && LmIsAligned16(dst) )
	{
		if ( Glm5NextSkl2_g5n_hc_post_vec_256(rows, 1u, 1u, 0u, 1u, stream, b->attention_out_bf16, src, b->hc_post_f32, b->hc_comb_f32, dst, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return Glm5NextLaunched();
	}
	return LmHcPostBf16_4C(1u, rows, G5N_HIDDEN / G5N_THREADS, stream, b->attention_out_bf16, src, b->hc_post_f32, b->hc_comb_f32, dst, G5N_HIDDEN) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t Glm5NextKdaWyLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t commit, SparkGpuStream stream)
{
	const uint32_t num_chunks = (rows + G5N_KDA_WY_C - 1u) / G5N_KDA_WY_C;
	if ( Glm5NextSkl2_g5n_kda_wy_prepare_256(num_chunks, b->kda_heads, 1u, 87040u, 1u, stream,
		b->sequence_row_begin, b->sequence_row_indices, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16,
		b->kda_retention, b->kda_write_gate, b->expert_out_bf16, b->kda_heads, num_chunks, rows) != SPARK_GPU_SUCCESS ||
		Glm5NextSkl2_g5n_kda_wy_state_256(b->kda_heads, G5N_KDA_VALUE / 16u, 1u, 66048u, 1u, stream,
		b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices,
		b->expert_out_bf16, b->attention_out_bf16, b->kda_heads, num_chunks, rows, commit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextKdaProjMmaLaunch(const Glm5NextLayerBuffers *b, uint16_t *out_q, uint16_t *out_k, uint16_t *out_v,
	uint16_t *out_beta, uint32_t rows, SparkGpuStream stream)
{
	const uint16_t *wq = (const uint16_t *)b->w->kda_qkv_beta;
	const uint32_t wide = rows >= 128u ? 1u : 0u;
	Glm5NextMultipartDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.w[0] = wq; desc.w[1] = wq + (uint64_t)512u * G5N_HIDDEN; desc.w[2] = wq + (uint64_t)1024u * G5N_HIDDEN;
	desc.w[3] = b->w->kda_decay_gate_down; desc.w[4] = wq + (uint64_t)1536u * G5N_HIDDEN;
	desc.d[0] = out_q; desc.d[1] = out_k; desc.d[2] = out_v; desc.d[3] = b->fused_decay_gate_bf16; desc.d[4] = out_beta;
	desc.n[0] = 512u; desc.n[1] = 512u; desc.n[2] = 512u; desc.n[3] = 2u * G5N_KDA_LOW_RANK; desc.n[4] = 4u;
	desc.tile_end[0] = wide ? 4u : 8u; desc.tile_end[1] = wide ? 8u : 16u; desc.tile_end[2] = wide ? 12u : 24u; desc.tile_end[3] = wide ? 14u : 28u;
	const SparkGpuError err = wide != 0u
		? Glm5NextSkl2_g5n_multipart_mma_64x128(15u, (rows + 63u) / 64u, 1u, 3u * (64u + 128u) * 128u, 1u, stream, &desc, b->normed_bf16, rows, G5N_HIDDEN)
		: Glm5NextSkl2_g5n_multipart_mma_32x64(29u, (rows + 31u) / 32u, 1u, 3u * (32u + 64u) * 128u, 1u, stream, &desc, b->normed_bf16, rows, G5N_HIDDEN);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextKdaRecur(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sequences, const uint32_t *kept, uint32_t commit, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t heads = b->kda_heads, rank_qk = heads * G5N_KDA_KEY, rank_v = heads * G5N_KDA_VALUE;
	if ( b->prefill_unified != 0u && kept == 0 && commit != 0u && sequences == 1u && heads == 4u && b->expert_out_bf16 != 0 )
	{
		const uint32_t has_sb = b->sequence_row_begin != 0 ? 1u : 0u, has_si = b->sequence_row_indices != 0 ? 1u : 0u;
		if ( Glm5NextSkl2_g5n_kda_causal_conv_prefill_128((rows + 7u) / 8u, 3u * (rank_qk / 128u), 1u, 0u, 1u, stream,
			b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices,
			b->kda_q_input, b->kda_k_input, b->kda_v_input, w->kda_q_conv, w->kda_k_conv, w->kda_v_conv,
			b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, rank_qk, rows, has_sb, has_si) != SPARK_GPU_SUCCESS ||
			Glm5NextSkl2_g5n_kda_conv_window_commit_128(3u * (rank_qk / 128u), 1u, 1u, 0u, 1u, stream,
			b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices,
			b->kda_q_input, b->kda_k_input, b->kda_v_input, rank_qk, rows, has_sb, has_si) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return Glm5NextKdaWyLaunch(b, rows, commit, stream);
	}
	LmCausalConvStreamsC conv;
	conv.window[0] = b->kda_q_window; conv.window[1] = b->kda_k_window; conv.window[2] = b->kda_v_window;
	conv.input_bf16[0] = b->kda_q_input; conv.input_bf16[1] = b->kda_k_input; conv.input_bf16[2] = b->kda_v_input;
	conv.output_bf16[0] = b->q_bf16; conv.output_bf16[1] = b->kv_slot_bf16; conv.output_bf16[2] = b->gate_up_bf16;
	conv.weight[0] = w->kda_q_conv; conv.weight[1] = w->kda_k_conv; conv.weight[2] = w->kda_v_conv;
	conv.channels[0] = rank_qk; conv.channels[1] = rank_qk; conv.channels[2] = rank_v;
	if ( LmCausalConvStreamsLaunchC(G5N_KDA_CONV, LM_CONV_SWISH, 0u, &conv, b->kda_state_index, b->sequence_row_begin, kept,
		sequences, commit, b->sequence_row_indices, rows, stream, commit == 0u ? b->parent_rows : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( b->prefill_unified != 0u && kept == 0 && commit != 0u )
	{
		if ( LmDeltaRuleChunkLaunchC(G5N_KDA_VALUE, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
			b->sequence_row_begin, 0, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate,
			b->attention_out_bf16, heads, 1u, sequences, commit, b->sequence_row_indices, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( LmDeltaRuleLaunchC(G5N_KDA_VALUE, rows, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
		b->sequence_row_begin, kept, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate,
		b->attention_out_bf16, heads, 1u, sequences, commit, b->sequence_row_indices, stream,
		commit == 0u ? b->state_loads : (const uint32_t *)0, commit == 0u ? b->state_saves : (const uint32_t *)0,
		commit == 0u ? b->kda_snapshots : (float *)0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextKdaUpDecayBetaMmaLaunch(const uint16_t *fdg, const uint16_t *du, const uint16_t *gu,
	const float *db, const float *hls, const uint16_t *bs, uint32_t bstride, uint32_t boff,
	float *ret, uint16_t *gate, float *wg, uint32_t rank_qk, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_kda_up_decay_beta_mma_256((rank_qk + 63u) / 64u, (rows + 63u) / 64u, 1u, 0u, 1u, stream,
		fdg, du, gu, db, hls, bs, bstride, boff, ret, gate, wg, rank_qk, heads, rows, (float)G5N_KDA_GATE_LOWER) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextKdaNormGateOutLaunch(const uint16_t *mixed, const uint16_t *gate, const float *nw, const uint16_t *ow,
	uint16_t *out, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t gx = (G5N_HIDDEN + 31u) / 32u, gy = rows <= 4u ? 1u : (rows + 7u) / 8u;
	const SparkGpuError err = rows == 1u
		? Glm5NextSkl2_g5n_kda_norm_gate_out_r1(gx, gy, 1u, 0u, 1u, stream, mixed, gate, nw, ow, out, rows, G5N_HIDDEN, (float)G5N_EPS)
		: (rows <= 4u
			? Glm5NextSkl2_g5n_kda_norm_gate_out_r4(gx, gy, 1u, 0u, 1u, stream, mixed, gate, nw, ow, out, rows, G5N_HIDDEN, (float)G5N_EPS)
			: Glm5NextSkl2_g5n_kda_norm_gate_out_r8(gx, gy, 1u, 0u, 1u, stream, mixed, gate, nw, ow, out, rows, G5N_HIDDEN, (float)G5N_EPS));
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextKdaNormGatePrefillLaunch(const uint16_t *mixed, const uint16_t *gate, const float *nw, uint16_t *out,
	uint32_t total_heads, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_kda_norm_gate_prefill_256((total_heads + 15u) / 16u, 1u, 1u, 0u, 1u, stream, mixed, gate, nw, out, (float)G5N_EPS, total_heads) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextKda(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t heads = b->kda_heads, rank_qk = heads * G5N_KDA_KEY, rank_v = heads * G5N_KDA_VALUE, fused = rank_qk * 2u + rank_v + heads;
	int32_t status;
	if ( b->kda_state_pool == 0 || b->kda_state_slot_bytes != rank_qk * G5N_KDA_VALUE * sizeof(float) || !w->kda_qkv_beta ||
		!w->kda_decay_gate_down || !w->kda_decay_up || !w->kda_gate_up || !w->kda_q_conv || !w->kda_k_conv ||
		!w->kda_v_conv || !w->kda_decay_bias || !w->kda_head_log_scale || !w->kda_out_norm || !w->kda_out )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		(void)NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS);
	const uint32_t skinny_kda = b->prefill_unified == 0u && (rows <= 8u || b->row_invariant != 0u) ? 1u : 0u;
	const uint32_t fused_kda_proj = skinny_kda == 0u && heads == 4u && (b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u)) &&
		b->fused_qkvb_bf16 != 0 && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->kda_qkv_beta) && LmIsAligned16(w->kda_decay_gate_down) ? 1u : 0u;
	uint16_t *proj_q = b->fused_qkvb_bf16, *proj_k = proj_q + (uint64_t)rows * rank_qk, *proj_v = proj_q + (uint64_t)rows * 2u * rank_qk;
	if ( skinny_kda != 0u )
	{
		LmSkinnyDenseTarget targets[2];
		memset(targets, 0, sizeof(targets));
		targets[0].weight = w->kda_qkv_beta; targets[0].output_bf16 = b->fused_qkvb_bf16;
		targets[0].output_dimension = fused; targets[0].output_row_stride = fused; targets[0].scale = LmScaleTensorNone();
		targets[1].weight = w->kda_decay_gate_down; targets[1].output_bf16 = b->fused_decay_gate_bf16;
		targets[1].output_dimension = 2u * G5N_KDA_LOW_RANK; targets[1].output_row_stride = 2u * G5N_KDA_LOW_RANK; targets[1].scale = LmScaleTensorNone();
		status = Glm5NextSkinnyMulti(b, targets, 2u, b->normed_bf16, rows, G5N_HIDDEN, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("glm5 kda: fused qkv-beta/decay-gate launch refused %u rows\n", rows);
	}
	else if ( fused_kda_proj != 0u )
		status = Glm5NextKdaProjMmaLaunch(b, proj_q, proj_k, proj_v, b->kda_beta_logit, rows, stream);
	else
	{
		status = Glm5NextLinear(b, b->normed_bf16, w->kda_qkv_beta, b->fused_qkvb_bf16, rows, G5N_HIDDEN, fused, sms, stream);
		if ( status == LM_LAUNCH_OK )
			status = Glm5NextLinear(b, b->normed_bf16, w->kda_decay_gate_down, b->fused_decay_gate_bf16, rows, G5N_HIDDEN, 2u * G5N_KDA_LOW_RANK, sms, stream);
	}
	if ( status != LM_LAUNCH_OK ) return status;
	Glm5NextLayerBuffers kda_b = *b;
	if ( fused_kda_proj != 0u )
	{
		kda_b.kda_q_input = proj_q; kda_b.kda_k_input = proj_k; kda_b.kda_v_input = proj_v; kda_b.kda_beta_logit = b->kda_beta_logit;
	}
	else if ( rows == 1u && commit != 0u )
	{
		kda_b.kda_q_input = b->fused_qkvb_bf16; kda_b.kda_k_input = b->fused_qkvb_bf16 + rank_qk;
		kda_b.kda_v_input = b->fused_qkvb_bf16 + 2u * rank_qk; kda_b.kda_beta_logit = b->fused_qkvb_bf16 + 2u * rank_qk + rank_v;
	}
	else
		(void)LmSplitQkvbLaunch(b->fused_qkvb_bf16, b->kda_q_input, b->kda_k_input, b->kda_v_input, b->kda_beta_logit, rows, rank_qk, rank_v, heads, fused, stream);
	const uint16_t *beta_src = fused_kda_proj != 0u ? b->kda_beta_logit : b->fused_qkvb_bf16;
	const uint32_t beta_stride = fused_kda_proj != 0u ? heads : fused, beta_offset = fused_kda_proj != 0u ? 0u : (2u * rank_qk + rank_v);
	if ( (b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u)) &&
		LmIsAligned16(b->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) && LmIsAligned16(w->kda_gate_up) )
	{
		status = Glm5NextKdaUpDecayBetaMmaLaunch(b->fused_decay_gate_bf16, (const uint16_t *)w->kda_decay_up, (const uint16_t *)w->kda_gate_up,
			w->kda_decay_bias, w->kda_head_log_scale, beta_src, beta_stride, beta_offset, b->kda_retention, b->kda_gate_bf16, b->kda_write_gate, rank_qk, heads, rows, stream);
		if ( status != LM_LAUNCH_OK ) return status;
	}
	else if ( b->prefill_unified == 0u && (rows <= 64u || b->row_invariant != 0u) && LmIsAligned16(b->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) && LmIsAligned16(w->kda_gate_up) )
	{
		const uint32_t tile_r = rows == 1u ? 1u : (rows <= 4u ? 4u : 8u);
		if ( Glm5NextSkl2_g5n_kda_up_decay_beta_128((rank_qk + 7u) / 8u, (rows + tile_r - 1u) / tile_r, 1u, 0u, 1u, stream,
			b->fused_decay_gate_bf16, w->kda_decay_up, w->kda_gate_up, w->kda_decay_bias, w->kda_head_log_scale,
			beta_src, beta_stride, beta_offset, b->kda_retention, b->kda_gate_bf16, b->kda_write_gate, rank_qk, heads, rows, tile_r,
			(float)G5N_KDA_GATE_LOWER) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		(void)LmSplit2RowsLaunch(b->fused_decay_gate_bf16, b->kda_decay_latent_bf16, b->kda_gate_latent_bf16, rows, G5N_KDA_LOW_RANK, 0u, stream);
		status = Glm5NextLinear(b, b->kda_decay_latent_bf16, w->kda_decay_up, b->kda_decay_logit_bf16, rows, G5N_KDA_LOW_RANK, rank_qk, sms, stream);
		if ( status == LM_LAUNCH_OK )
			status = Glm5NextLinear(b, b->kda_gate_latent_bf16, w->kda_gate_up, b->kda_gate_bf16, rows, G5N_KDA_LOW_RANK, rank_v, sms, stream);
		if ( status != LM_LAUNCH_OK ) return status;
		if ( Glm5NextSkl2_g5n_kda_decay_beta_256(rows, 1u, 1u, 0u, 1u, stream, b->kda_decay_logit_bf16,
			w->kda_decay_bias, w->kda_head_log_scale, kda_b.kda_beta_logit, b->kda_retention, b->kda_write_gate, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	const uint32_t fuse_out = b->prefill_unified == 0u && heads == 4u && (rows <= 8u || b->row_invariant != 0u) && b->attention_latent_bf16 != 0 && LmIsAligned16(w->kda_out) ? 1u : 0u;
	if ( fuse_out != 0u ) kda_b.attention_out_bf16 = b->attention_latent_bf16;
	status = Glm5NextKdaRecur(&kda_b, rows, sequences, 0, commit, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( fuse_out != 0u )
		return Glm5NextKdaNormGateOutLaunch(b->attention_latent_bf16, b->kda_gate_bf16, (const float *)w->kda_out_norm, (const uint16_t *)w->kda_out, b->attention_out_bf16, rows, stream);
	if ( LmIsAligned16(b->attention_out_bf16) && LmIsAligned16(b->kda_gate_bf16) && LmIsAligned16(w->kda_out_norm) && LmIsAligned16(b->kv_slot_bf16) )
	{
		status = Glm5NextKdaNormGatePrefillLaunch(b->attention_out_bf16, b->kda_gate_bf16, (const float *)w->kda_out_norm, b->kv_slot_bf16, rows * heads, stream);
		if ( status != LM_LAUNCH_OK ) return status;
	}
	else
		(void)NormSkl2_lm_rms_norm_sigmoid_gate_f32_pdl(heads, rows, 1u, 0u, 1u, stream, b->attention_out_bf16, b->kda_gate_bf16, w->kda_out_norm, b->kv_slot_bf16, rows, heads, G5N_KDA_VALUE, (float)G5N_EPS);
	return Glm5NextLinear(b, b->kv_slot_bf16, w->kda_out, b->attention_out_bf16, rows, rank_v, G5N_HIDDEN, sms, stream);
}

static inline int32_t Glm5NextIndexHeadSkipLaunch(const uint16_t *w, const uint16_t *act, uint16_t *out,
	const uint32_t *sor, const uint32_t *cl, const uint32_t *pos, uint32_t rows, uint32_t dl, SparkGpuStream stream)
{
	if ( Glm5NextSkl2_g5n_index_head_skip_32(G5N_INDEX_HEADS, (rows + 7u) / 8u, 1u, 0u, 1u, stream, w, act, out, sor, cl, pos, rows, G5N_HIDDEN, G5N_INDEX_HEADS, dl) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextIndexQMmaSkipLaunch(const uint16_t *w, const uint16_t *act, uint16_t *out,
	const uint32_t *sor, const uint32_t *cl, const uint32_t *pos, uint32_t rows, uint32_t dl, uint32_t wide, SparkGpuStream stream)
{
	const SparkGpuError err = wide != 0u
		? Glm5NextSkl2_g5n_index_q_mma_skip_64x128(G5N_INDEX_QUERY / 128u, (rows + 63u) / 64u, 1u, 3u * (64u * 128u + 128u * 128u), 1u, stream, w, act, out, sor, cl, pos, rows, G5N_QA, G5N_INDEX_QUERY, dl)
		: Glm5NextSkl2_g5n_index_q_mma_skip_32x64(G5N_INDEX_QUERY / 64u, (rows + 31u) / 32u, 1u, 0u, 1u, stream, w, act, out, sor, cl, pos, rows, G5N_QA, G5N_INDEX_QUERY, dl);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextDsaIndexProjMmaLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t emit_head, SparkGpuStream stream)
{
	Glm5NextMultipartDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.w[0] = b->w->index_k; desc.w[1] = b->w->index_compress_gate; desc.w[2] = b->w->index_head;
	desc.d[0] = b->index_key_bf16; desc.d[1] = b->index_gate_bf16; desc.d[2] = b->index_head_weight_bf16;
	desc.n[0] = G5N_INDEX_DIM; desc.n[1] = G5N_INDEX_DIM; desc.n[2] = emit_head != 0u ? G5N_INDEX_HEADS : 0u;
	desc.tile_end[0] = 2u; desc.tile_end[1] = 4u; desc.tile_end[2] = 5u; desc.tile_end[3] = 5u;
	if ( Glm5NextSkl2_g5n_multipart_mma_64x64(emit_head != 0u ? 5u : 4u, (rows + 63u) / 64u, 1u, 3u * (64u + 64u) * 128u, 1u, stream, &desc, b->normed_bf16, rows, G5N_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextDsaHeadProjMmaLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t emit_head, SparkGpuStream stream)
{
	const uint32_t wide = rows >= 128u ? 1u : 0u;
	Glm5NextMultipartDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.w[0] = b->w->q_a; desc.w[1] = b->w->kv_a; desc.w[2] = b->w->index_k; desc.w[3] = b->w->index_compress_gate; desc.w[4] = b->w->index_head;
	desc.d[0] = b->q_compressed_bf16; desc.d[1] = b->kv_slot_bf16; desc.d[2] = b->index_key_bf16; desc.d[3] = b->index_gate_bf16; desc.d[4] = b->index_head_weight_bf16;
	desc.n[0] = G5N_QA; desc.n[1] = G5N_LATENT; desc.n[2] = G5N_INDEX_DIM; desc.n[3] = G5N_INDEX_DIM; desc.n[4] = emit_head != 0u ? G5N_INDEX_HEADS : 0u;
	desc.tile_end[0] = wide ? 12u : 24u; desc.tile_end[1] = wide ? 16u : 32u; desc.tile_end[2] = wide ? 17u : 34u; desc.tile_end[3] = wide ? 18u : 36u;
	const SparkGpuError err = wide != 0u
		? Glm5NextSkl2_g5n_multipart_mma_64x128(emit_head != 0u ? 19u : 18u, (rows + 63u) / 64u, 1u, 3u * (64u + 128u) * 128u, 1u, stream, &desc, b->normed_bf16, rows, G5N_HIDDEN)
		: Glm5NextSkl2_g5n_multipart_mma_32x64(emit_head != 0u ? 37u : 36u, (rows + 31u) / 32u, 1u, 3u * (32u + 64u) * 128u, 1u, stream, &desc, b->normed_bf16, rows, G5N_HIDDEN);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextIndexScore(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, uint32_t sms, uint32_t projected,
	SparkGpuStream stream, uint32_t dense_limit, uint32_t prestored, float *local_scores_out)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t degree = b->index_owner_degree, pools = SparkGlm5NextIndexCpPools(context);
	const uint32_t local_stride = SparkGlm5NextIndexCpLocalStride(pools, degree);
	float *scores_dst = local_scores_out != 0 ? local_scores_out : b->index_local_scores;
	int32_t status;
	if ( !w->index_q || !w->index_k || !w->index_head || !w->index_norm_weight || !w->index_norm_bias ||
		!w->index_compress_gate || !w->index_compress_ape || degree < 2u || b->index_owner_rank >= degree ||
		degree != b->index_cache.shard.degree || b->index_owner_rank != b->index_cache.shard.rank )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t skip_dense = dense_limit != 0u && context <= dense_limit ? 1u : 0u;
	if ( prestored == 0u )
	{
		if ( projected == 0u )
		{
			status = Glm5NextLinear(b, b->normed_bf16, w->index_k, b->index_key_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
			if ( status == LM_LAUNCH_OK )
				status = Glm5NextLinear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
			if ( status != LM_LAUNCH_OK ) return status;
		}
		(void)NormSkl2_lm_layer_norm_bf16_pdl(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, w->index_norm_weight, w->index_norm_bias, b->index_key_bf16, G5N_INDEX_DIM, G5N_INDEX_DIM, (float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON);
		if ( projected == 0u && skip_dense == 0u )
		{
			if ( dense_limit != 0u && LmIsAligned16(w->index_head) && LmIsAligned16(b->normed_bf16) )
				status = Glm5NextIndexHeadSkipLaunch((const uint16_t *)w->index_head, b->normed_bf16, b->index_head_weight_bf16, b->sequence_of_row, b->context_length, b->positions, rows, dense_limit, stream);
			else
				status = Glm5NextLinear(b, b->normed_bf16, w->index_head, b->index_head_weight_bf16, rows, G5N_HIDDEN, G5N_INDEX_HEADS, sms, stream);
			if ( status != LM_LAUNCH_OK ) return status;
		}
		if ( Glm5NextSkl2_g5n_index_pack_256(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, b->index_gate_bf16, b->index_packed_bf16, G5N_INDEX_DIM) != SPARK_GPU_SUCCESS ||
			LmKvShardStoreLaunchC(b->index_cache, b->index_packed_bf16, b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, rows, G5N_INDEX_PACKED, G5N_PAGE_SLOTS, G5N_INDEX_KV_PAGE_BYTES, G5N_INDEX_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	if ( skip_dense != 0u ) return Glm5NextLaunched();
	if ( dense_limit != 0u && rows == 1u )
	{
		LmSkinnyArguments args;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)w->index_q; args.activation = b->q_compressed_bf16; args.output_bf16 = b->index_query_bf16;
		args.scale = LmScaleTensorNone(); args.rows = rows; args.input_dimension = G5N_QA; args.output_dimension = G5N_INDEX_QUERY;
		args.output_row_stride = G5N_INDEX_QUERY; args.skip_sequence_of_row = b->sequence_of_row;
		args.skip_context_length = b->context_length; args.skip_row_position = b->positions; args.skip_max_context = dense_limit;
		status = LmSkinnyLaunchC(LM_FMT_BF16, &args, stream, 1u, 1u);
	}
	else if ( dense_limit != 0u && LmIsAligned16(w->index_q) && LmIsAligned16(b->q_compressed_bf16) )
	{
		if ( b->prefill_unified == 0u && (rows <= 16u || b->row_invariant != 0u) )
		{
			if ( Glm5NextSkl2_g5n_index_q_exact_skip_128(G5N_INDEX_QUERY / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream,
				w->index_q, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->positions,
				rows, G5N_QA, G5N_INDEX_QUERY, dense_limit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			status = LM_LAUNCH_OK;
		}
		else
			status = Glm5NextIndexQMmaSkipLaunch((const uint16_t *)w->index_q, b->q_compressed_bf16, b->index_query_bf16,
				b->sequence_of_row, b->context_length, b->positions, rows, dense_limit, rows > 64u ? 1u : 0u, stream);
	}
	else
		status = Glm5NextLinear(b, b->q_compressed_bf16, w->index_q, b->index_query_bf16, rows, G5N_QA, G5N_INDEX_QUERY, sms, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( b->single_sequence != 0u && rows >= 64u && b->fork_positions == 0 && degree >= 8u && b->selection_scores != 0 )
	{
		float *pool_keys = b->selection_scores;
		uint32_t *pool_ready = (uint32_t *)(pool_keys + (uint64_t)local_stride * G5N_INDEX_DIM);
		status = Glm5NextPoolKeyBuildLaunch(b->index_cache, b->sequence_of_row, b->context_length, (const float *)w->index_compress_ape, pools, b->index_owner_rank, degree, local_stride, pool_keys, pool_ready, stream);
		if ( status != LM_LAUNCH_OK ) return status;
		if ( b->prefill_unified != 0u )
			return Glm5NextPoolScoreMmaLaunch(b->index_query_bf16, b->index_head_weight_bf16, pool_keys, pool_ready, b->sequence_of_row, b->context_length, b->positions, pools, b->index_owner_rank, degree, local_stride, (float)SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, (float)SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, stream);
		return Glm5NextPoolScoreCachedLaunch(b->index_query_bf16, b->index_head_weight_bf16, pool_keys, pool_ready, b->sequence_of_row, b->context_length, b->positions, pools, b->index_owner_rank, degree, local_stride, (float)SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, (float)SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, stream);
	}
	if ( rows >= 128u && b->fork_positions == 0 )
		return Glm5NextPoolScoreRowsLaunch(b->index_query_bf16, b->index_head_weight_bf16, b->index_cache, b->sequence_of_row, b->context_length, b->positions, (const float *)w->index_compress_ape, pools, b->index_owner_rank, degree, local_stride, (float)SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, (float)SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, stream);
	return Glm5NextPoolScoreLaunch(b->index_query_bf16, b->index_head_weight_bf16, b->index_cache, b->sequence_of_row, b->context_length, b->positions, (const float *)w->index_compress_ape, pools, b->index_owner_rank, degree, local_stride, (float)SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, (float)SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, b->fork_positions, b->slot_offsets, dense_limit, dense_limit != 0u && local_stride > 128u ? 128u : 0u, stream);
}

static inline int32_t Glm5NextIndexCandidatePack(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, SparkGpuStream stream, void *candidates_out)
{
	const uint32_t degree = b->index_owner_degree, local_stride = SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(context), degree);
	SparkKvShard shard;
	if ( context <= G5N_SELECTED || Glm5NextIndexCandidates(rows, local_stride) == 0u ) return LM_LAUNCH_OK;
	shard.degree = degree; shard.rank = b->index_owner_rank; shard.grain = 1u;
	(void)LmTopkExactRowsLaunchC(b->index_local_scores, rows, local_stride, Glm5NextIndexKeep(), b->selected_pools, stream, 0, 0, 0, 0u, 1u);
	if ( LmIndexShardCandidatePackLaunchC(shard, b->index_local_scores, local_stride, b->selected_pools, Glm5NextIndexKeep(), rows,
		candidates_out != 0 ? candidates_out : (void *)b->selection_scores, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextAttentionQueryProject(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const int32_t status = Glm5NextLinear(b, b->q_compressed_bf16, b->w->q_b, b->q_bf16, rows, G5N_QA, b->q_b_rows, sms, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( LmPerHeadProjectChainLaunchC(G5N_NOPE, G5N_LATENT, G5N_NOPE, 0u, G5N_LATENT, b->q_bf16, (const uint16_t *)b->kv_b_key, b->query_latent_bf16, b->attn_heads, rows, stream, b->row_invariant, b->prefill_unified) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextAttentionHead(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, uint32_t sms, SparkGpuStream stream,
	uint32_t project_query, float *index_send_out, uint16_t *kv_all, uint32_t total_ctx)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t local_stride = SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(context), b->index_owner_degree);
	const uint32_t use_cand = Glm5NextIndexCandidates(rows, local_stride);
	int32_t status;
	if ( !w->attn_norm || !w->q_a || !w->q_a_norm || !w->q_b || !w->kv_a || !w->kv_a_norm || !b->kv_b_key || !b->kv_b_value || !w->attn_output )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		(void)NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS);
	const uint32_t projected = b->prefill_unified == 0u && (rows <= 8u || b->row_invariant != 0u) ? 1u : 0u;
	const uint32_t fused_dsa = projected == 0u && (b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u)) &&
		LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->q_a) && LmIsAligned16(w->kv_a) && LmIsAligned16(w->index_k) && LmIsAligned16(w->index_compress_gate) && LmIsAligned16(w->index_head) ? 1u : 0u;
	if ( projected != 0u )
	{
		LmSkinnyDenseTarget targets[4];
		memset(targets, 0, sizeof(targets));
		targets[0].weight = w->q_a; targets[0].output_bf16 = b->q_compressed_bf16; targets[0].output_dimension = G5N_QA; targets[0].output_row_stride = G5N_QA; targets[0].scale = LmScaleTensorNone();
		targets[1].weight = w->kv_a; targets[1].output_bf16 = b->kv_slot_bf16; targets[1].output_dimension = G5N_LATENT; targets[1].output_row_stride = G5N_LATENT; targets[1].scale = LmScaleTensorNone();
		targets[2].weight = w->index_k; targets[2].output_bf16 = b->index_key_bf16; targets[2].output_dimension = G5N_INDEX_DIM; targets[2].output_row_stride = G5N_INDEX_DIM; targets[2].scale = LmScaleTensorNone();
		targets[3].weight = w->index_compress_gate; targets[3].output_bf16 = b->index_gate_bf16; targets[3].output_dimension = G5N_INDEX_DIM; targets[3].output_row_stride = G5N_INDEX_DIM; targets[3].scale = LmScaleTensorNone();
		status = Glm5NextSkinnyMulti(b, targets, 4u, b->normed_bf16, rows, G5N_HIDDEN, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("glm5 mla: fused q_a and index launch refused %u rows\n", rows);
	}
	else if ( fused_dsa != 0u )
		status = Glm5NextDsaHeadProjMmaLaunch(b, rows, context > G5N_SELECTED ? 1u : 0u, stream);
	else
	{
		status = Glm5NextLinear(b, b->normed_bf16, w->q_a, b->q_compressed_bf16, rows, G5N_HIDDEN, G5N_QA, sms, stream);
		if ( status == LM_LAUNCH_OK ) status = Glm5NextLinear(b, b->normed_bf16, w->kv_a, b->kv_slot_bf16, rows, G5N_HIDDEN, G5N_LATENT, sms, stream);
		if ( status == LM_LAUNCH_OK ) status = Glm5NextLinear(b, b->normed_bf16, w->index_k, b->index_key_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
		if ( status == LM_LAUNCH_OK ) status = Glm5NextLinear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
	}
	if ( status != LM_LAUNCH_OK ) return status;
	if ( context > G5N_SELECTED && fused_dsa == 0u )
	{
		if ( LmIsAligned16(w->index_head) && LmIsAligned16(b->normed_bf16) )
			status = Glm5NextIndexHeadSkipLaunch((const uint16_t *)w->index_head, b->normed_bf16, b->index_head_weight_bf16, b->sequence_of_row, b->context_length, b->positions, rows, G5N_SELECTED, stream);
		else
			status = Glm5NextLinear(b, b->normed_bf16, w->index_head, b->index_head_weight_bf16, rows, G5N_HIDDEN, G5N_INDEX_HEADS, sms, stream);
		if ( status != LM_LAUNCH_OK ) return status;
	}
	if ( LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->index_gate_bf16) && LmIsAligned16(w->index_norm_weight) && LmIsAligned16(w->index_norm_bias) )
	{
		if ( Glm5NextSkl2_g5n_dsa_pre_store_256(rows, 3u, 1u, 0u, 1u, stream, b->q_compressed_bf16, w->q_a_norm, b->kv_slot_bf16, w->kv_a_norm,
			b->index_key_bf16, w->index_norm_weight, w->index_norm_bias, b->index_gate_bf16, &b->cache, &b->index_cache,
			b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, rows, kv_all, total_ctx, G5N_QA, (float)G5N_EPS,
			(float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON, G5N_PAGE_SLOTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		status = Glm5NextIndexScore(b, rows, context, sms, 1u, stream, G5N_SELECTED, 1u, use_cand == 0u ? index_send_out : (float *)0);
	}
	else
	{
		(void)NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->q_compressed_bf16, w->q_a_norm, b->q_compressed_bf16, G5N_QA, G5N_QA, (float)G5N_EPS);
		(void)NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->kv_slot_bf16, w->kv_a_norm, b->kv_slot_bf16, G5N_LATENT, G5N_LATENT, (float)G5N_EPS);
		if ( LmKvShardStoreLaunchC(b->cache, b->kv_slot_bf16, b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, rows, G5N_LATENT, G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( kv_all != 0 && total_ctx != 0u && Glm5NextSkl2_g5n_copy_new_kv_256(rows, 1u, 1u, 0u, 1u, stream, b->kv_slot_bf16, b->slots != 0 ? b->slots : b->positions, kv_all, rows, total_ctx) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		status = Glm5NextIndexScore(b, rows, context, sms, 1u, stream, G5N_SELECTED, 0u, use_cand == 0u ? index_send_out : (float *)0);
	}
	if ( status == LM_LAUNCH_OK ) status = Glm5NextIndexCandidatePack(b, rows, context, stream, use_cand != 0u ? (void *)index_send_out : 0);
	if ( status == LM_LAUNCH_OK && project_query != 0u ) status = Glm5NextAttentionQueryProject(b, rows, sms, stream);
	return status;
}

static inline int32_t Glm5NextIndexSelect(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, SparkGpuStream stream,
	const float *gathered_override, uint64_t peer_stride_floats, uint32_t fill_dense)
{
	const uint32_t degree = b->index_owner_degree, pools = SparkGlm5NextIndexCpPools(context);
	const uint32_t local_stride = SparkGlm5NextIndexCpLocalStride(pools, degree);
	const float *gathered = gathered_override != 0 ? gathered_override : b->index_gathered_scores;
	if ( context <= G5N_SELECTED ) return LM_LAUNCH_OK;
	if ( Glm5NextIndexCandidates(rows, local_stride) != 0u )
	{
		const uint64_t peer_stride = peer_stride_floats != 0u ? peer_stride_floats / 2u :
			(uint64_t)SparkGlm5NextIndexCpGatherSequences(rows, 2u * Glm5NextIndexKeep()) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS / 2u;
		if ( LmIndexShardCandidateScatterLaunchC(gathered, peer_stride, degree, Glm5NextIndexKeep(), rows, pools, b->selection_scores, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint64_t peer_stride = peer_stride_floats != 0u ? peer_stride_floats :
			(uint64_t)SparkGlm5NextIndexCpGatherSequences(rows, local_stride) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
		if ( Glm5NextSkl2_g5n_pool_permute_256(rows, 1u, 1u, 0u, 1u, stream, gathered, b->selection_scores, pools, local_stride,
			peer_stride * sizeof(float), degree, b->sequence_of_row, b->context_length, b->positions, G5N_SELECTED,
			(b->sequence_of_row != 0 && b->context_length != 0) ? 1u : 0u, b->positions != 0 ? 1u : 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	(void)LmTopkExactRowsLaunchC(b->selection_scores, rows, pools, G5N_SELECTED / G5N_KPOOL, b->selected_pools, stream,
		b->sequence_of_row, b->context_length, b->positions, G5N_SELECTED, G5N_KPOOL);
	if ( Glm5NextSkl2_g5n_pool_expand_256(rows, 1u, 1u, 0u, 1u, stream, b->selected_pools, b->sequence_of_row, b->context_length,
		b->positions, b->selected_positions, rows, G5N_SELECTED, fill_dense) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextAttentionTail(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, uint32_t sms, SparkGpuStream stream)
{
	const int32_t status = Glm5NextIndexSelect(b, rows, context, stream, 0, 0u, 0u);
	return status == LM_LAUNCH_OK ? Glm5NextAttentionQueryProject(b, rows, sms, stream) : status;
}

static inline int32_t Glm5NextAttentionPartial(const Glm5NextLayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( LmLatentShardAttendHeadsLaunchC(G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, G5N_LATENT, 0u, LmKvShardToAnyView(b->cache),
		b->shard_query_gathered_bf16, b->shard_query_stride, b->attn_heads, b->attn_heads * b->cache.shard.degree,
		b->sequence_of_row, b->context_length, b->positions, b->selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED, (float)G5N_QK_SCALE,
		b->shard_partials_f32, b->shard_partial_stride, b->attn_heads, 1u, rows, stream, 0, 0, 4u, b->fork_positions, b->slot_offsets) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextMlaGatherPrefillLaunch(const Glm5NextLayerBuffers *b, const uint16_t *kv_all, uint32_t rows, uint32_t total_ctx,
	uint32_t sparse, uint32_t *union_pos, uint8_t *union_masks, uint32_t *union_counts, uint32_t union_cap, SparkGpuStream stream)
{
	const uint32_t blocks = (rows + 7u) / 8u;
	if ( b->attn_heads != 4u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( sparse != 0u )
	{
		if ( LmPrefillSparseUnionLaunchC(8u, G5N_INDEX_WIDTH, blocks, b->selected_positions, b->positions, rows, 0, union_cap, union_pos, union_masks, union_counts, stream) != SPARK_GPU_SUCCESS ||
			Glm5NextSkl2_g5n_mla_gather_prefill_sparse_256(blocks, 1u, 1u, 79264u, 1u, stream, b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length,
			b->positions, (float)G5N_QK_SCALE, b->attention_latent_bf16, rows, total_ctx, union_pos, union_masks, union_counts, union_cap) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( Glm5NextSkl2_g5n_mla_gather_prefill_dense_256(blocks, 1u, 1u, 79264u, 1u, stream, b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length,
		b->positions, (float)G5N_QK_SCALE, b->attention_latent_bf16, rows, total_ctx, 0, 0, 0, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static inline int32_t Glm5NextAttentionOutput(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( LmPerHeadProjectChainLaunchC(G5N_LATENT, G5N_VALUE, G5N_LATENT, 0u, G5N_VALUE, b->attention_latent_bf16, (const uint16_t *)b->kv_b_value,
		b->attention_value_bf16, b->attn_heads, rows, stream, b->row_invariant, b->prefill_unified) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLinear(b, b->attention_value_bf16, b->w->attn_output, b->attention_out_bf16, rows, b->attn_output_columns, G5N_HIDDEN, sms, stream);
}

static inline int32_t Glm5NextAttentionMerge(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( LmLatentShardMergeLaunchC(G5N_LATENT, b->shard_partials_received_f32, b->shard_partial_stride, b->cache.shard.degree, b->attn_heads,
		b->attention_latent_bf16, rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextAttentionOutput(b, rows, sms, stream);
}

static inline int32_t Glm5NextDenseMlp(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	int32_t status;
	if ( !w->post_attn_norm || !w->dense_gate_up || !w->dense_down ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		(void)NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->post_attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS);
	status = Glm5NextLinear(b, b->normed_bf16, w->dense_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->dense_gate_up_rows, sms, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	(void)NormSkl2_lm_clamped_up_gate_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate, (float)G5N_SWIGLU_LIMIT);
	return Glm5NextLinear(b, b->intermediate_bf16, w->dense_down, b->attention_out_bf16, rows, b->dense_intermediate, G5N_HIDDEN, sms, stream);
}

static inline int32_t Glm5NextMoeRoute(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t packed_rows = rows * G5N_TOP_K;
	int32_t status;
	if ( !w->post_attn_norm || !w->router || !w->router_correction || !w->shared_gate_up || !w->shared_down ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		(void)NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hc_collapsed_bf16, w->post_attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS);
	if ( b->prefill_unified != 0u )
		status = LmStreamGemmDenseC(LM_FMT_BF16, w->router, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, G5N_EXPERTS, 0u, sms, stream);
	else if ( b->row_invariant != 0u && rows > LM_SKINNY_ROWS_WIDE && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->router) )
		status = Glm5NextExactLinearLaunch(b->normed_bf16, w->router, 0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, 1u, stream);
	else
		status = LmDenseRowsC(LM_FMT_BF16, w->router, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, b->row_invariant, sms, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	status = LmTopkRouteBuildC(G5N_EXPERTS, G5N_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, w->router_correction, 0, (float)G5N_ROUTED_SCALE,
		b->route_fault, rows, packed_rows, b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token,
		b->expert_w1_rows, G5N_HIDDEN, G5N_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	return status != LM_LAUNCH_OK ? status : Glm5NextLaunched();
}

static inline int32_t Glm5NextMoeMmaW1ActLaunch(uint32_t codec, const Glm5NextLayerBuffers *b, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t mean = (packed_rows + G5N_EXPERTS - 1u) / G5N_EXPERTS, tile_m = mean > 12u ? 64u : (mean > 6u ? 32u : 16u);
	if ( Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w1, Glm5NextTileShift(tile_m), 2u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( codec == SPARK_WEIGHT_CODEC_FP8_E4M3 )
	{
		const uint32_t sh = 3u * (tile_m * 256u + 16384u), bl = Glm5NextMoePersistentBlocks(sms, sh);
		const SparkGpuError e = tile_m == 64u
			? Glm5NextSkl2_g5n_moe_mma_w1_act_fp8_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16)
			: (tile_m == 32u
				? Glm5NextSkl2_g5n_moe_mma_w1_act_fp8_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16)
				: Glm5NextSkl2_g5n_moe_mma_w1_act_fp8_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint32_t sh = 3u * (tile_m * 128u + 16384u), bl = Glm5NextMoePersistentBlocks(sms, sh);
		const SparkGpuError e = tile_m == 64u
			? Glm5NextSkl2_g5n_moe_mma_w1_act_bf16_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16)
			: (tile_m == 32u
				? Glm5NextSkl2_g5n_moe_mma_w1_act_bf16_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16)
				: Glm5NextSkl2_g5n_moe_mma_w1_act_bf16_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextMoeMmaW2K128Launch(uint32_t codec, const Glm5NextLayerBuffers *b, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t mean = (packed_rows + G5N_EXPERTS - 1u) / G5N_EXPERTS;
	const uint32_t tile_m = mean > 16u ? 128u : (mean > 8u ? 64u : (mean > 4u ? 32u : 16u)), n_tiles = G5N_HIDDEN / 128u;
	if ( codec != SPARK_WEIGHT_CODEC_FP8_E4M3 && tile_m == 16u && b->prefill_unified == 0u )
		return LmStreamGemmGroupedC(LM_FMT_BF16, b->expert_w2_weight, LmScaleTensorNone(), b->intermediate_bf16, b->expert_out_bf16, b->group_row_offset, 0, G5N_EXPERTS, packed_rows, b->expert_intermediate, G5N_HIDDEN, sms, stream);
	if ( Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, Glm5NextTileShift(tile_m), n_tiles) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( codec == SPARK_WEIGHT_CODEC_FP8_E4M3 )
	{
		const uint32_t sh = 2u * (tile_m * 256u + 16384u), bl = Glm5NextMoePersistentBlocks(sms, sh);
		const SparkGpuError e = tile_m == 128u
			? Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m128(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)
			: (tile_m == 64u
				? Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)
				: (tile_m == 32u
					? Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)
					: Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint32_t sh = 2u * (tile_m * 128u + 16384u), bl = Glm5NextMoePersistentBlocks(sms, sh);
		const SparkGpuError e = tile_m == 128u
			? Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m128(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)
			: (tile_m == 64u
				? Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)
				: (tile_m == 32u
					? Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)
					: Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, 0u, n_tiles, 1u)));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextSharedMmaW1ActLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint16_t *inter_dst)
{
	uint16_t *dst = inter_dst != 0 ? inter_dst : b->intermediate_bf16;
	const uint32_t tile_m = rows >= 512u ? 32u : 16u, sh = 3u * (tile_m * 128u + 16384u);
	(void)sms;
	const SparkGpuError e = tile_m == 32u
		? Glm5NextSkl2_g5n_shared_mma_w1_act_m32(2u, (rows + tile_m - 1u) / tile_m, 1u, sh, 1u, stream, b->w->shared_gate_up, b->normed_bf16, dst, rows)
		: Glm5NextSkl2_g5n_shared_mma_w1_act_m16(2u, (rows + tile_m - 1u) / tile_m, 1u, sh, 1u, stream, b->w->shared_gate_up, b->normed_bf16, dst, rows);
	if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextSharedDownFinalizeAddLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, const uint16_t *shared_inter)
{
	(void)sms;
	if ( Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m64(G5N_HIDDEN / 128u, (rows + 63u) / 64u, 1u, 2u * (64u * 128u + 16384u), 1u, stream,
		b->w->shared_down, shared_inter != 0 ? shared_inter : b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight,
		b->attention_out_bf16, rows, 0u, G5N_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t Glm5NextMoeMmaW2SharedSlicedLaunch(uint32_t codec, uint32_t n_tiles_slice, const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t n_slice = n_tiles_slice * 128u, mean = (packed_rows + G5N_EXPERTS - 1u) / G5N_EXPERTS;
	const uint32_t tile_m = mean > 24u ? 64u : (mean > 8u ? 32u : 16u), fin_tm = n_tiles_slice <= 2u ? 32u : 64u;
	const uint32_t fin_sh = 2u * (fin_tm * 128u + 16384u), is_fp8 = codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	const uint32_t w2_sh = is_fp8 != 0u ? 2u * (tile_m * 256u + 16384u) : 2u * (tile_m * 128u + 16384u), w2_bl = Glm5NextMoePersistentBlocks(sms, w2_sh);
	if ( Glm5NextSkl2_g5n_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, Glm5NextTileShift(tile_m), n_tiles_slice) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	for ( uint32_t col_off = 0u; col_off < G5N_HIDDEN; col_off += n_slice )
	{
		SparkGpuError e;
		if ( is_fp8 != 0u )
			e = tile_m == 64u
				? Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m64(w2_bl, 1u, 1u, w2_sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_off, n_tiles_slice, 0u)
				: (tile_m == 32u
					? Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m32(w2_bl, 1u, 1u, w2_sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_off, n_tiles_slice, 0u)
					: Glm5NextSkl2_g5n_moe_mma_w2_k128_fp8_m16(w2_bl, 1u, 1u, w2_sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_off, n_tiles_slice, 0u));
		else
			e = tile_m == 64u
				? Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m64(w2_bl, 1u, 1u, w2_sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_off, n_tiles_slice, 0u)
				: (tile_m == 32u
					? Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m32(w2_bl, 1u, 1u, w2_sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_off, n_tiles_slice, 0u)
					: Glm5NextSkl2_g5n_moe_mma_w2_k128_bf16_m16(w2_bl, 1u, 1u, w2_sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_off, n_tiles_slice, 0u));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		e = fin_tm == 32u
			? Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m32(n_tiles_slice, (rows + fin_tm - 1u) / fin_tm, 1u, fin_sh, 1u, stream, b->w->shared_down, b->gate_up_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16, rows, col_off, n_slice)
			: Glm5NextSkl2_g5n_shared_down_finalize_add_mma_m64(n_tiles_slice, (rows + fin_tm - 1u) / fin_tm, 1u, fin_sh, 1u, stream, b->w->shared_down, b->gate_up_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16, rows, col_off, n_slice);
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline uint32_t Glm5NextStreamExpertsC(LmWeightFormat fmt, const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t threshold)
{
	if ( fmt != LM_FMT_BF16 && fmt != LM_FMT_FP8 && fmt != LM_FMT_MXFP8 && fmt != LM_FMT_NVFP4 ) return 0u;
	return b->prefill_unified != 0u || (rows >= threshold && b->row_invariant == 0u) ? 1u : 0u;
}

#define G5N_EXPERTS_REFUSE(kernel, weight, rows, pairs, out_dim, in_dim) \
	LM_LAUNCH_REFUSE("glm5 experts: %s refused %s for %u rows (%u pairs, %u x %u)\n", kernel, weight, rows, pairs, out_dim, in_dim)

static inline int32_t Glm5NextMoeExpertsC(uint32_t codec, const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const LmWeightFormat fmt = LmWeightCodecFormatC(codec);
	const uint32_t scale_enc = LmWeightCodecScaleEncodingC(codec);
	const uint32_t packed_rows = rows * G5N_TOP_K, pairwise = rows == 1u ? 1u : 0u;
	LmScaleTensor scale_b;
	int32_t status;
	if ( !b->expert_w1_weight || !b->expert_w2_weight || (scale_enc != LM_SCALE_ENCODING_NONE && (!b->expert_w1_scale || !b->expert_w2_scale)) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || codec == SPARK_WEIGHT_CODEC_BF16 )
	{
		const uint32_t is_fp8 = codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
		const uint32_t fast_aligned = b->expert_intermediate == 128u && b->shared_intermediate == 128u &&
			LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->expert_w2_weight) &&
			LmIsAligned16(b->w->shared_gate_up) && LmIsAligned16(b->w->shared_down) && LmIsAligned16(b->normed_bf16) ? 1u : 0u;
		if ( b->prefill_unified == 0u && rows == 1u && fast_aligned != 0u )
		{
			const uint32_t w1_bl = G5N_TOP_K * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
			const SparkGpuError e1 = is_fp8 != 0u
				? Glm5NextSkl2_g5n_moe_b1_w1_act_fp8(w1_bl, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->w->shared_gate_up, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate)
				: Glm5NextSkl2_g5n_moe_b1_w1_act_bf16(w1_bl, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->w->shared_gate_up, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate);
			const SparkGpuError e2 = is_fp8 != 0u
				? Glm5NextSkl2_g5n_moe_b1_w2_finalize_fp8(G5N_HIDDEN / 32u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16)
				: Glm5NextSkl2_g5n_moe_b1_w2_finalize_bf16(G5N_HIDDEN / 16u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->attention_out_bf16);
			if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( b->prefill_unified == 0u && rows >= 2u && rows <= 4u && fast_aligned != 0u )
		{
			const SparkGpuError e1 = is_fp8 != 0u
				? Glm5NextSkl2_g5n_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16)
				: Glm5NextSkl2_g5n_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16);
			const SparkGpuError e2 = Glm5NextSkl2_g5n_shared_w1_act_tile_r4(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, stream, b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, rows);
			const SparkGpuError e3 = is_fp8 != 0u
				? Glm5NextSkl2_g5n_moe_small_w2_finalize_fp8(G5N_HIDDEN / 32u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->attention_out_bf16)
				: Glm5NextSkl2_g5n_moe_small_w2_finalize_bf16(G5N_HIDDEN / 16u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->attention_out_bf16);
			if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( (rows > 4u || b->prefill_unified != 0u) && fast_aligned != 0u && LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->expert_out_bf16) )
		{
			if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_ROWS) != 0u )
				status = Glm5NextMoeMmaW1ActLaunch(codec, b, packed_rows, sms, stream);
			else if ( is_fp8 != 0u )
			{
				if ( Glm5NextSkl2_g5n_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				status = LM_LAUNCH_OK;
			}
			else
			{
				status = LmSkinnyGroupedExpertsC(LM_FMT_BF16, b->expert_w1_weight, LmScaleTensorNone(), b->normed_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 0u, G5N_HIDDEN, b->expert_w1_rows, stream, b->row_invariant);
				if ( status == LM_LAUNCH_OK && Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((packed_rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed_rows) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
			if ( status != LM_LAUNCH_OK ) return status;
			if ( b->prefill_unified != 0u && rows >= 512u && b->gate_up_bf16 != 0 && LmIsAligned16(b->gate_up_bf16) )
			{
				status = Glm5NextSharedMmaW1ActLaunch(b, rows, sms, stream, b->gate_up_bf16);
				return status != LM_LAUNCH_OK ? status : Glm5NextMoeMmaW2SharedSlicedLaunch(codec, 2u, b, rows, packed_rows, sms, stream);
			}
			if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_W2_ROWS) != 0u )
				status = Glm5NextMoeMmaW2K128Launch(codec, b, packed_rows, sms, stream);
			else if ( rows <= 12u )
			{
				scale_b = LmWeightCodecScaleTensorC(codec, b->expert_w2_scale, G5N_EXPERTS, G5N_HIDDEN, b->expert_intermediate);
				status = LmSkinnyGroupedExpertsC(fmt, b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 1u, b->expert_intermediate, G5N_HIDDEN, stream, b->row_invariant);
			}
			else
			{
				const SparkGpuError e = is_fp8 != 0u
					? Glm5NextSkl2_g5n_moe_exact_w2_fp8(G5N_HIDDEN / 64u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16)
					: Glm5NextSkl2_g5n_moe_exact_w2_bf16(G5N_HIDDEN / 32u, G5N_EXPERTS, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16);
				if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				status = LM_LAUNCH_OK;
			}
			if ( status != LM_LAUNCH_OK ) return status;
			if ( b->prefill_unified == 0u && (rows <= 16u || b->row_invariant != 0u) )
			{
				if ( Glm5NextSkl2_g5n_shared_w1_act_tile_r8(b->shared_intermediate / 2u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->w->shared_gate_up, b->normed_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS ||
					Glm5NextSkl2_g5n_shared_down_finalize_exact_r8(G5N_HIDDEN / 16u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				return LM_LAUNCH_OK;
			}
			if ( b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u) )
			{
				status = Glm5NextSharedMmaW1ActLaunch(b, rows, sms, stream, 0);
				return status != LM_LAUNCH_OK ? status : Glm5NextSharedDownFinalizeAddLaunch(b, rows, sms, stream, 0);
			}
			status = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->shared_gate_up_rows, sms, stream);
			if ( status != LM_LAUNCH_OK ) return status;
			if ( Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			status = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, G5N_HIDDEN, sms, stream);
			if ( status != LM_LAUNCH_OK ) return status;
			if ( Glm5NextSkl2_g5n_moe_finalize_add_256((G5N_HIDDEN / 8u + 255u) / 256u, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
	}
	scale_b = LmWeightCodecScaleTensorC(codec, b->expert_w1_scale, G5N_EXPERTS, b->expert_w1_rows, G5N_HIDDEN);
	if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_ROWS) != 0u )
	{
		status = LmStreamGemmGroupedC(fmt, b->expert_w1_weight, scale_b, b->normed_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, G5N_HIDDEN, b->expert_w1_rows, sms, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE("grouped stream GEMM", "w1", rows, packed_rows, b->expert_w1_rows, G5N_HIDDEN);
	}
	else
	{
		status = pairwise != 0u
			? LmSkinnyExpertsC(fmt, b->expert_w1_weight, scale_b, b->normed_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, packed_rows, G5N_TOP_K, 0u, G5N_HIDDEN, b->expert_w1_rows, stream)
			: LmSkinnyGroupedExpertsC(fmt, b->expert_w1_weight, scale_b, b->normed_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 0u, G5N_HIDDEN, b->expert_w1_rows, stream, b->row_invariant);
		if ( status == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE(pairwise ? "per-pair skinny" : "grouped skinny", "w1", rows, packed_rows, b->expert_w1_rows, G5N_HIDDEN);
	}
	if ( status != LM_LAUNCH_OK ) return status;
	if ( b->expert_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		if ( Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((packed_rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		(void)NormSkl2_lm_clamped_up_gate_pdl(packed_rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->expert_intermediate, (float)G5N_SWIGLU_LIMIT);
	scale_b = LmWeightCodecScaleTensorC(codec, b->expert_w2_scale, G5N_EXPERTS, G5N_HIDDEN, b->expert_intermediate);
	if ( Glm5NextStreamExpertsC(fmt, b, rows, G5N_STREAM_EXPERT_W2_ROWS) != 0u )
	{
		status = LmStreamGemmGroupedC(fmt, b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16, b->group_row_offset, 0, G5N_EXPERTS, packed_rows, b->expert_intermediate, G5N_HIDDEN, sms, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE("grouped stream GEMM", "w2", rows, packed_rows, G5N_HIDDEN, b->expert_intermediate);
	}
	else
	{
		status = pairwise != 0u
			? LmSkinnyExpertsC(fmt, b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16, b->route_expert, b->route_packed_row, packed_rows, G5N_TOP_K, 1u, b->expert_intermediate, G5N_HIDDEN, stream)
			: LmSkinnyGroupedExpertsC(fmt, b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16, b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 1u, b->expert_intermediate, G5N_HIDDEN, stream, b->row_invariant);
		if ( status == LM_LAUNCH_ERR_SHAPE ) G5N_EXPERTS_REFUSE(pairwise ? "per-pair skinny" : "grouped skinny", "w2", rows, packed_rows, G5N_HIDDEN, b->expert_intermediate);
	}
	if ( status != LM_LAUNCH_OK ) return status;
	status = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->shared_gate_up_rows, sms, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( b->shared_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		if ( Glm5NextSkl2_g5n_clamped_up_gate_packed128_256((rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		(void)NormSkl2_lm_clamped_up_gate_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->shared_intermediate, (float)G5N_SWIGLU_LIMIT);
	status = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, G5N_HIDDEN, sms, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( Glm5NextSkl2_g5n_moe_finalize_add_256((G5N_HIDDEN / 8u + 255u) / 256u, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline uint32_t Glm5NextKdaOrdinal(uint32_t layer)
{
	uint32_t ord = 0u;
	for ( uint32_t i = 0u; i < layer; ++i ) ord += SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(i) ? 1u : 0u;
	return SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer) ? ord : G5N_NO_ORDINAL;
}

static inline uint32_t Glm5NextDsaOrdinal(uint32_t layer)
{
	return SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer) ? G5N_NO_ORDINAL : layer / SPARK_GLM5_NEXT_MODEL_ATTENTION_PERIOD;
}

static inline uint64_t Glm5NextExpectedMask(uint32_t layer)
{
	uint64_t mask = 0u;
	for ( uint32_t k = GLM5_NEXT_T_ATTN_NORM; k < GLM5_NEXT_T_COUNT; ++k )
		if ( Glm5NextPackKindAllowed(k, layer) != 0u ) mask |= UINT64_C(1) << k;
	return mask;
}

static inline SparkStatus Glm5NextPackRead(FILE *file, uint64_t off, void *dst, uint64_t bytes)
{
	if ( fseeko(file, (off_t)off, SEEK_SET) != 0 || fread(dst, 1u, (size_t)bytes, file) != (size_t)bytes )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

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
	if ( st == SPARK_STATUS_OK ) s->file_bytes = (uint64_t)ftello(file);
	if ( st == SPARK_STATUS_OK ) st = Glm5NextPackRead(file, 0u, &h, sizeof(h));
	if ( st == SPARK_STATUS_OK )
	{
		if ( h.magic != GLM5_NEXT_PACK_MAGIC || h.format_version != GLM5_NEXT_PACK_VERSION || h.header_bytes != sizeof(h) ||
			h.directory_entry_bytes != sizeof(Glm5NextPackEntry) || h.codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION )
		{
			fprintf(stderr, "sparkpipe_glm5_next: not GLM stage pack v1 (magic 0x%08x v%u)\n", h.magic, h.format_version);
			st = SPARK_STATUS_ABI_MISMATCH;
		}
		else if ( (h.flags & ~GLM5_NEXT_PACK_FLAG_MTP) != 0u || h.tp_degree != s->base.tp_degree || h.tp_rank != s->base.tp_rank ||
			h.stage_count != 1u || h.stage_index != 0u || h.first_layer_index != 0u || h.layer_count != G5N_LAYERS || h.total_layer_count != G5N_LAYERS ||
			h.hidden_dimension != G5N_HIDDEN || h.vocab_count != G5N_VOCAB || h.routed_expert_count != G5N_EXPERTS ||
			h.tensor_count == 0u || h.tensor_count > GLM5_NEXT_PACK_MAX_TENSORS || h.file_bytes != s->file_bytes ||
			h.directory_offset < h.header_bytes || h.directory_offset % GLM5_NEXT_PACK_ALIGNMENT != 0u ||
			h.directory_offset + (uint64_t)h.tensor_count * sizeof(Glm5NextPackEntry) > s->file_bytes )
			st = SPARK_STATUS_SCHEMA_ERROR;
		else if ( h.linear_weight_codec != SPARK_WEIGHT_CODEC_BF16 || h.expert_weight_codec != codec || h.kv_cache_codec != SPARK_WEIGHT_CODEC_BF16 )
			st = SPARK_STATUS_TARGET_MISMATCH;
	}
	if ( st == SPARK_STATUS_OK )
	{
		s->entry_count = h.tensor_count;
		s->entries = (Glm5NextPackEntry *)calloc(h.tensor_count, sizeof(Glm5NextPackEntry));
		st = s->entries != 0 ? Glm5NextPackRead(file, h.directory_offset, s->entries, (uint64_t)h.tensor_count * sizeof(Glm5NextPackEntry)) : SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	(void)fclose(file);
	for ( i = 0u; st == SPARK_STATUS_OK && i < s->entry_count; ++i )
	{
		const Glm5NextPackEntry *e = &s->entries[i];
		const uint64_t bit = UINT64_C(1) << e->tensor_kind;
		if ( Glm5NextPackEntryCheck(e, codec, s->base.tp_degree, s->file_bytes) != 0 ) { st = SPARK_STATUS_SCHEMA_ERROR; break; }
		if ( e->layer_index == SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX )
		{
			if ( (mtp_seen & bit) != 0u ) { st = SPARK_STATUS_DUPLICATE; break; }
			mtp_seen |= bit; mtp = 1u; continue;
		}
		if ( e->layer_index == GLM5_NEXT_PACK_GLOBAL_LAYER )
		{
			if ( (s->global_seen & bit) != 0u ) { st = SPARK_STATUS_DUPLICATE; break; }
			s->global_seen |= bit;
			if ( e->tensor_kind == GLM5_NEXT_T_FINAL_NORM ) s->final_norm_offset = e->payload_offset;
		}
		else if ( e->layer_index < G5N_LAYERS )
		{
			Glm5NextLayerWeights *w = &s->layers[e->layer_index];
			if ( (w->seen & bit) != 0u ) { st = SPARK_STATUS_DUPLICATE; break; }
			w->seen |= bit;
			if ( e->tensor_kind == GLM5_NEXT_T_EXPERT_UP_GATE )
				{ w->expert_w1_offset = e->payload_offset; w->expert_w1_scale_offset = e->scale_offset; s->expert_w1_offset[e->layer_index] = e->payload_offset; }
			if ( e->tensor_kind == GLM5_NEXT_T_EXPERT_DOWN )
				{ w->expert_w2_offset = e->payload_offset; w->expert_w2_scale_offset = e->scale_offset; s->expert_w2_offset[e->layer_index] = e->payload_offset; }
		}
	}
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->global_seen != ((UINT64_C(1) << GLM5_NEXT_T_EMBEDDING) | (UINT64_C(1) << GLM5_NEXT_T_FINAL_NORM) | (UINT64_C(1) << GLM5_NEXT_T_LM_HEAD)) ||
		mtp != ((h.flags & GLM5_NEXT_PACK_FLAG_MTP) != 0u ? 1u : 0u) || (mtp != 0u && mtp_seen != Glm5NextExpectedMask(SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX)) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( l = 0u; l < G5N_LAYERS; ++l )
		if ( s->layers[l].seen != Glm5NextExpectedMask(l) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( i = 0u; i < s->entry_count; ++i )
	{
		const Glm5NextPackEntry *e = &s->entries[i];
		if ( e->tensor_kind == GLM5_NEXT_T_EMBEDDING ) { g->embed_offset = e->payload_offset; g->embed_bytes = e->payload_bytes; g->embed_rows = e->rows; }
		else if ( e->tensor_kind == GLM5_NEXT_T_LM_HEAD ) { g->head_offset = e->payload_offset; g->head_bytes = e->payload_bytes; g->head_rows = e->rows; }
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextAllocate(Glm5NextModelState *s, uint32_t lane)
{
	const uint64_t R = s->base.max_rows, P = R * G5N_TOP_K, D = s->base.tp_degree;
	const uint32_t ls = Glm5NextLocalStride(s, s->context_capacity);
	const uint64_t gf = (uint64_t)SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, ls) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
	const uint64_t qs = SparkGlm5NextKvShardQueryStride(s->base.max_rows, s->base.tp_degree);
	const uint64_t ps = SparkGlm5NextKvShardPartialStrideCapacity(s->base.tp_degree, s->base.max_rows);
	const uint64_t kh = Glm5NextRankHeads(G5N_KDA_HEADS, s->base.tp_degree), rqk = kh * G5N_KDA_KEY, mh = Glm5NextRankHeads(G5N_HEADS, s->base.tp_degree);
	const uint64_t qw = mh * G5N_NOPE > rqk ? mh * G5N_NOPE : rqk;
	const uint64_t ql = (R * mh * G5N_LATENT > qs ? R * mh * G5N_LATENT : qs) + gf * 2u, sqe = qs + gf * 2u;
	const uint64_t gu = P * (2u * G5N_EXPERT_INTER / D) > R * (2u * G5N_DENSE_INTER / D) ? P * (2u * G5N_EXPERT_INTER / D) : R * (2u * G5N_DENSE_INTER / D);
	const uint64_t inter = P * (G5N_EXPERT_INTER / D) > R * (G5N_DENSE_INTER / D) ? P * (G5N_EXPERT_INTER / D) : R * (G5N_DENSE_INTER / D);
	const uint64_t rep = lane == 0u ? (uint64_t)G5N_KDA_LAYERS * s->verify_rows : 0u;
	const Glm5NextBuffer plan[] = {
		{ (void **)&s->base.kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
		{ (void **)&s->streams, R * G5N_HC_FLAT * 2u }, { (void **)&s->snapshot, R * G5N_HC_FLAT * 2u },
		{ (void **)&s->normed, R * G5N_HIDDEN * 2u }, { (void **)&s->collapsed, R * G5N_HIDDEN * 2u }, { (void **)&s->streams_mean, R * G5N_HIDDEN * 2u },
		{ (void **)&s->hc_mixes, R * G5N_HC_MIX * 4u }, { (void **)&s->hc_pre, R * G5N_HC * 4u }, { (void **)&s->hc_post, R * G5N_HC * 4u }, { (void **)&s->hc_comb, R * G5N_HC * G5N_HC * 4u },
		{ (void **)&s->q_compressed, R * G5N_QA * 2u }, { (void **)&s->q, R * qw * 2u }, { (void **)&s->query_latent, ql * 2u },
		{ (void **)&s->index_query, R * G5N_INDEX_QUERY * 2u }, { (void **)&s->index_key, R * G5N_INDEX_DIM * 2u },
		{ (void **)&s->index_head_weight, R * G5N_INDEX_HEADS * 2u }, { (void **)&s->index_gate, R * G5N_INDEX_DIM * 2u }, { (void **)&s->index_packed, R * G5N_INDEX_PACKED * 2u },
		{ (void **)&s->selected_pools, R * (G5N_SELECTED / G5N_KPOOL) * 4u }, { (void **)&s->selected_positions, R * G5N_INDEX_WIDTH * 4u },
		{ (void **)&s->selection_scores, R * SparkGlm5NextIndexCpPools(s->context_capacity) * 4u },
		{ (void **)&s->index_local_scores, gf * 4u }, { (void **)&s->index_gathered_scores, 0u },
		{ (void **)&s->fused_qkvb, R * (3u * rqk + kh) * 2u }, { (void **)&s->fused_decay_gate, R * 2u * G5N_KDA_LOW_RANK * 2u },
		{ (void **)&s->kda_decay_latent, R * G5N_KDA_LOW_RANK * 2u }, { (void **)&s->kda_gate_latent, R * G5N_KDA_LOW_RANK * 2u },
		{ (void **)&s->kda_beta_logit, R * kh * 2u }, { (void **)&s->kda_gate, R * rqk * 2u }, { (void **)&s->kda_decay_logit, R * rqk * 2u },
		{ (void **)&s->kda_retention, R * rqk * 4u }, { (void **)&s->kda_write_gate, R * kh * 4u },
		{ (void **)&s->kv_slot, R * (rqk > G5N_LATENT ? rqk : G5N_LATENT) * 2u },
		{ (void **)&s->attention_latent, R * mh * G5N_LATENT * 2u }, { (void **)&s->attention_value, R * mh * G5N_VALUE * 2u }, { (void **)&s->attention_out, R * G5N_HIDDEN * 2u },
		{ (void **)&s->gate_up, gu * 2u }, { (void **)&s->intermediate, inter * 2u }, { (void **)&s->expert_out, P * G5N_HIDDEN * 2u }, { (void **)&s->shared_out, R * G5N_HIDDEN * 2u },
		{ (void **)&s->router_logits, R * G5N_EXPERTS * 4u }, { (void **)&s->route_expert, P * 4u }, { (void **)&s->route_weight, P * 4u },
		{ (void **)&s->route_source_token, P * 4u }, { (void **)&s->route_packed_row, P * 4u },
		{ (void **)&s->group_row_offset, (G5N_EXPERTS + 1u) * 4u }, { (void **)&s->group_tile_prefix_w1, (G5N_EXPERTS + 1u) * 4u }, { (void **)&s->group_tile_prefix_w2, (G5N_EXPERTS + 1u) * 4u },
		{ (void **)&s->shard_query_gathered, D * sqe * 2u }, { (void **)&s->shard_partials, D * ps * 4u }, { (void **)&s->shard_partials_received, D * ps * 4u },
		{ (void **)&s->gather_seq, sizeof(uint32_t) }, { (void **)&s->gather_offset, (uint64_t)s->base.slots * sizeof(uint32_t) }, { (void **)&s->gather_prior_ctx, (uint64_t)s->base.slots * sizeof(uint32_t) },
		{ (void **)&s->kda_state, lane == 0u ? (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_state_slot_bytes : 0u },
		{ (void **)&s->kda_windows, lane == 0u ? 3u * (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes : 0u },
		{ (void **)&s->replay_inputs, rep * 3u * rqk * 2u }, { (void **)&s->replay_retention, rep * rqk * 4u }, { (void **)&s->replay_write_gate, rep * kh * 4u },
		{ (void **)&s->kda_snapshots, rep != 0u ? LmDeltaRuleSnapshotBytes((uint32_t)kh, G5N_KDA_KEY, G5N_KDA_VALUE) : 0u },
	};
	for ( uint32_t i = 0u; i < (uint32_t)(sizeof(plan) / sizeof(plan[0])); ++i )
		if ( plan[i].bytes == 0u ) *plan[i].pointer = 0;
		else if ( SparkGpuMalloc(plan[i].pointer, (size_t)plan[i].bytes) != SPARK_GPU_SUCCESS || SparkGpuMemset(*plan[i].pointer, 0, (size_t)plan[i].bytes) != SPARK_GPU_SUCCESS )
			{ *plan[i].pointer = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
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
	const uint32_t count = (uint32_t)(sizeof(p) / sizeof(p[0]));
	for ( uint32_t i = 0u; i < count; ++i ) fields[i] = p[i];
	return count;
}

static inline SparkStatus Glm5NextLaneAllocate(Glm5NextModelState *s)
{
	void **fields[G5N_SCRATCH_FIELDS];
	Glm5NextModelState *donor = (Glm5NextModelState *)malloc(sizeof(*donor));
	if ( !donor ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(donor, s, sizeof(*donor));
	for ( uint32_t i = 0u, n = Glm5NextScratch(donor, fields); i < n; ++i ) *fields[i] = 0;
	s->lane_scratch = donor;
	for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l )
		if ( (s->base.lane_states[l] = calloc(1u, sizeof(Glm5NextModelState))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return Glm5NextAllocate(donor, 1u);
}

static inline void Glm5NextFree(Glm5NextModelState *s)
{
	void **fields[G5N_SCRATCH_FIELDS];
	if ( s->lane_scratch != 0 )
	{
		for ( uint32_t i = 0u, n = Glm5NextScratch(s->lane_scratch, fields); i < n; ++i )
			if ( *fields[i] != 0 ) (void)SparkGpuFree(*fields[i]);
		free(s->lane_scratch);
		s->lane_scratch = 0;
	}
	for ( uint32_t i = 0u, n = Glm5NextScratch(s, fields); i < n; ++i )
		if ( *fields[i] != 0 ) (void)SparkGpuFree(*fields[i]);
	void *extra[7] = { s->base.kv_error, s->kda_state, s->kda_windows, s->replay_inputs, s->replay_retention, s->replay_write_gate, s->kda_snapshots };
	for ( uint32_t i = 0u; i < 7u; ++i ) if ( extra[i] != 0 ) (void)SparkGpuFree(extra[i]);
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

static inline uint32_t Glm5NextPrefillUnified(const SparkStageRunnerStep *step)
{
	return step != 0 && step->commit != 0u && step->last_rows_only != 0u && step->sequences == 1u && step->tree == 0u ? 1u : 0u;
}

static inline void Glm5NextBindLayer(const Glm5NextModelState *s, const SparkStageRunnerStep *step, uint32_t layer, Glm5NextLayerBuffers *b)
{
	const Glm5NextLayerWeights *w = &s->layers[layer];
	const uint32_t D = s->base.tp_degree, heads = Glm5NextRankHeads(G5N_HEADS, D);
	memset(b, 0, sizeof(*b));
	b->w = w; b->layer_index = layer; b->tp_rank = s->base.tp_rank; b->attn_heads = heads;
	b->q_b_rows = heads * G5N_NOPE; b->attn_output_columns = heads * G5N_VALUE;
	b->dense_gate_up_rows = 2u * G5N_DENSE_INTER / D; b->dense_intermediate = G5N_DENSE_INTER / D;
	b->expert_w1_rows = 2u * G5N_EXPERT_INTER / D; b->expert_intermediate = G5N_EXPERT_INTER / D;
	b->shared_gate_up_rows = 2u * G5N_EXPERT_INTER / D; b->shared_intermediate = G5N_EXPERT_INTER / D;
	b->kda_heads = Glm5NextRankHeads(G5N_KDA_HEADS, D);
	b->row_invariant = step->commit == 0u ? 1u : 0u; b->prefill_unified = Glm5NextPrefillUnified(step);
	if ( w->kv_b_key != 0 ) b->kv_b_key = (const uint16_t *)w->kv_b_key + (uint64_t)s->base.tp_rank * heads * G5N_LATENT * G5N_NOPE;
	if ( w->kv_b_value != 0 ) b->kv_b_value = (const uint16_t *)w->kv_b_value + (uint64_t)s->base.tp_rank * heads * G5N_VALUE * G5N_LATENT;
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
	if ( step->tree != 0u )
	{
		b->slots = step->slots; b->fork_positions = step->fork_positions; b->slot_offsets = step->slot_offsets;
		b->parent_rows = step->parent_rows; b->state_loads = step->state_loads; b->state_saves = step->state_saves; b->kda_snapshots = s->kda_snapshots;
	}
	b->kda_state_index = step->recurrent_index; b->sequence_row_begin = step->sequence_row_begin; b->sequence_row_indices = step->sequence_row_indices;
	b->shard_query_stride = SparkGlm5NextKvShardQueryStride(step->rows, D); b->shard_partial_stride = SparkGlm5NextKvShardPartialStride(step->rows, D, UINT32_MAX);
	if ( w->kda_ordinal != G5N_NO_ORDINAL )
	{
		const uint64_t windows = (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes;
		const uint64_t window = (uint64_t)w->kda_ordinal * s->base.slots * s->kda_window_slot_bytes;
		b->kda_state_pool = s->kda_state + (uint64_t)w->kda_ordinal * s->base.slots * s->kda_state_slot_bytes;
		b->kda_state_slot_bytes = (uint32_t)s->kda_state_slot_bytes;
		b->kda_q_window = (uint16_t *)(s->kda_windows + window); b->kda_k_window = (uint16_t *)(s->kda_windows + windows + window); b->kda_v_window = (uint16_t *)(s->kda_windows + 2u * windows + window);
		b->kda_q_input = b->q_bf16; b->kda_k_input = b->kv_slot_bf16; b->kda_v_input = b->gate_up_bf16;
		if ( step->commit == 0u )
		{
			const uint64_t rep = (uint64_t)w->kda_ordinal * s->verify_rows, rqk = (uint64_t)b->kda_heads * G5N_KDA_KEY;
			b->kda_q_input = s->replay_inputs + rep * 3u * rqk; b->kda_k_input = b->kda_q_input + s->verify_rows * rqk; b->kda_v_input = b->kda_k_input + s->verify_rows * rqk;
			b->kda_retention = s->replay_retention + rep * rqk; b->kda_write_gate = s->replay_write_gate + rep * b->kda_heads;
		}
	}
	if ( w->dsa_ordinal != G5N_NO_ORDINAL ) { b->cache = s->latent_views[w->dsa_ordinal]; b->index_cache = s->index_views[w->dsa_ordinal]; }
}

static inline SparkStatus Glm5NextLatentShardOf(const void *model, const SparkStageRunnerKv *kv, SparkKvShard *shard)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)model;
	*shard = SparkGlm5NextKvShardLatent(s->base.tp_rank, s->base.tp_degree);
	if ( kv->context_shard.degree != shard->degree || kv->context_shard.rank != shard->rank || kv->context_shard.grain != shard->grain )
	{
		fprintf(stderr, "sparkpipe_glm5_next: KV attach refused: shard %u/%u grain %u\n", kv->context_shard.rank, kv->context_shard.degree, kv->context_shard.grain);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextIndexShardOf(const void *model, const SparkStageRunnerKv *kv, SparkKvShard *shard)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)model;
	(void)kv;
	*shard = SparkGlm5NextKvShardIndex(s->base.tp_rank, s->base.tp_degree);
	return SPARK_STATUS_OK;
}

static inline void Glm5NextKvDescs(CudaStageKvViewDesc kv[2])
{
	memset(kv, 0, 2u * sizeof(*kv));
	kv[0].pool = 0u; kv[0].layers = G5N_DSA_LAYERS; kv[0].page_slots = G5N_PAGE_SLOTS; kv[0].page_bytes = G5N_KV_PAGE_BYTES; kv[0].slot_bytes = G5N_KV_SLOT_BYTES;
	kv[0].views_offset = offsetof(Glm5NextModelState, latent_views); kv[0].shard_of = Glm5NextLatentShardOf;
	kv[1].pool = 1u; kv[1].layers = G5N_DSA_LAYERS; kv[1].page_slots = G5N_PAGE_SLOTS; kv[1].page_bytes = G5N_INDEX_KV_PAGE_BYTES; kv[1].slot_bytes = G5N_INDEX_KV_SLOT_BYTES;
	kv[1].views_offset = offsetof(Glm5NextModelState, index_views); kv[1].shard_of = Glm5NextIndexShardOf;
}

static inline uint32_t Glm5NextRecurrentParts(const Glm5NextModelState *s, CudaStageRecurrent *parts)
{
	const uint64_t w = (uint64_t)G5N_KDA_LAYERS * s->base.slots * s->kda_window_slot_bytes;
	parts[0].pool = s->kda_state; parts[0].width = s->kda_state_slot_bytes; parts[0].layers = G5N_KDA_LAYERS;
	parts[1].pool = s->kda_windows; parts[1].width = s->kda_window_slot_bytes; parts[1].layers = G5N_KDA_LAYERS;
	parts[2].pool = s->kda_windows + w; parts[2].width = s->kda_window_slot_bytes; parts[2].layers = G5N_KDA_LAYERS;
	parts[3].pool = s->kda_windows + 2u * w; parts[3].width = s->kda_window_slot_bytes; parts[3].layers = G5N_KDA_LAYERS;
	return 4u;
}

static inline SparkStatus Glm5NextRound(Glm5NextModelState *s, SparkGpuStream stream, uint32_t op, uint32_t rows, const void *local, void *full)
{
	if ( rows == 0u || rows > s->collective_capacity )
	{
		fprintf(stderr, "%s: %u-seq collective exceeds %u\n", s->cfg->tag, rows, s->collective_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return CudaStageRound(&s->base, stream, op, rows, 0u, local, full);
}

static inline SparkStatus Glm5NextCheckLaunch(const Glm5NextModelState *s, int32_t status, const char *site, uint32_t layer)
{
	if ( status == LM_LAUNCH_OK ) return SPARK_STATUS_OK;
	fprintf(stderr, "%s: %s failed at layer %u status=%d cuda=%s\n", s->cfg->tag, site, layer, (int)status, SparkGpuGetErrorString(SparkGpuPeekAtLastError()));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static inline SparkStatus Glm5NextLatentAttention(Glm5NextModelState *s, const Glm5NextLayerBuffers *b, const SparkStageRunnerStep *step, uint32_t context, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, layer = b->layer_index, D = s->base.tp_degree;
	const uint32_t query_seqs = SparkGlm5NextKvShardQuerySequences(rows, D), local_stride = Glm5NextLocalStride(s, context);
	const uint32_t candidates = Glm5NextIndexCandidates(rows, local_stride);
	const uint32_t index_seqs = context > G5N_SELECTED ? SparkGlm5NextIndexCpGatherSequences(rows, candidates != 0u ? 2u * Glm5NextIndexKeep() : local_stride) : 0u;
	const uint32_t combine = index_seqs == 0u || query_seqs + index_seqs <= s->collective_capacity ? 1u : 0u;
	const uint32_t total_ctx = step->gather_context != 0u && step->gather_context <= s->context_capacity ? step->gather_context : 0u;
	const uint32_t old_ctx = total_ctx > rows ? total_ctx - rows : 0u;
	const uint32_t prior_local_keys = old_ctx != 0u ? SparkKvShardGatherKeys(b->cache.shard, old_ctx) : 0u;
	const uint64_t unit_bytes = (uint64_t)G5N_HIDDEN * sizeof(uint16_t);
	const uint32_t kv_pack_units = (D > 1u && prior_local_keys != 0u) ? (uint32_t)(((uint64_t)prior_local_keys * G5N_KV_SLOT_BYTES + unit_bytes - 1u) / unit_bytes) : 0u;
	const uint64_t kv_rank_stride = (uint64_t)kv_pack_units * unit_bytes, kv_all_bytes = (uint64_t)total_ctx * G5N_KV_SLOT_BYTES;
	const uint64_t partial_cap_bytes = (uint64_t)D * SparkGlm5NextKvShardPartialStrideCapacity(D, s->base.max_rows) * sizeof(float);
	const uint64_t gathered_cap_bytes = (uint64_t)D * (SparkGlm5NextKvShardQueryStride(s->base.max_rows, D) +
		(uint64_t)SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, Glm5NextLocalStride(s, s->context_capacity)) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS * 2u) * sizeof(uint16_t);
	const uint32_t sparse = context > G5N_SELECTED ? 1u : 0u, keep = Glm5NextIndexKeep();
	const uint32_t select_slice = (rows + D - 1u) / D, padded_rows = select_slice * D, idx_row_elems = candidates != 0u ? 4u * keep : 2u * local_stride;
	const uint64_t idx_a2a_bytes = (uint64_t)padded_rows * idx_row_elems * sizeof(uint16_t), sel_gather_bytes = (uint64_t)padded_rows * keep * sizeof(uint32_t);
	const uint32_t union_blocks = (rows + 7u) / 8u, union_cap = 8u * G5N_INDEX_WIDTH;
	const uint64_t union_pos_bytes = (uint64_t)union_blocks * union_cap * sizeof(uint32_t);
	const uint64_t union_mask_bytes = (((uint64_t)union_blocks * union_cap + 15u) & ~UINT64_C(15));
	const uint64_t union_total_bytes = union_pos_bytes + union_mask_bytes + (uint64_t)union_blocks * sizeof(uint32_t);
	const uint32_t idx_fits = sparse == 0u || (idx_row_elems <= G5N_HIDDEN && select_slice <= s->collective_capacity &&
		idx_a2a_bytes <= partial_cap_bytes && idx_a2a_bytes <= gathered_cap_bytes && sel_gather_bytes <= partial_cap_bytes && union_total_bytes <= partial_cap_bytes) ? 1u : 0u;
	const uint32_t use_kv_gather = b->prefill_unified != 0u && b->attn_heads == 4u && total_ctx >= rows && kv_pack_units <= s->collective_capacity &&
		kv_all_bytes <= partial_cap_bytes && kv_rank_stride <= partial_cap_bytes && (uint64_t)D * kv_rank_stride <= gathered_cap_bytes && idx_fits != 0u ? 1u : 0u;
	Glm5NextLayerBuffers local_b = *b;
	SparkStatus status;
	if ( use_kv_gather != 0u )
	{
		uint16_t *kv_all = (uint16_t *)b->shard_partials_received_f32;
		float *idx_send = sparse != 0u ? b->shard_partials_f32 : (float *)0;
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		status = Glm5NextCheckLaunch(s, Glm5NextAttentionHead(b, rows, context, sms, stream, 1u, idx_send, kv_all, total_ctx), "attention head", layer);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( status == SPARK_STATUS_OK && sparse != 0u )
		{
			const uint32_t pools = SparkGlm5NextIndexCpPools(context);
			if ( padded_rows > rows )
			{
				if ( candidates != 0u )
				{
					const uint64_t pad_elems = (uint64_t)(padded_rows - rows) * keep;
					if ( Glm5NextSkl2_g5n_pad_candidates_256((uint32_t)((pad_elems + G5N_THREADS - 1u) / G5N_THREADS), 1u, 1u, 0u, 1u, stream, b->shard_partials_f32, rows, padded_rows, keep) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else
				{
					const uint64_t pad_elems = (uint64_t)(padded_rows - rows) * local_stride;
					if ( Glm5NextSkl2_g5n_pad_floats_256((uint32_t)((pad_elems + G5N_THREADS - 1u) / G5N_THREADS), 1u, 1u, 0u, 1u, stream, b->shard_partials_f32, rows, padded_rows, local_stride) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			status = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, select_slice, idx_row_elems, b->shard_partials_f32, b->shard_query_gathered_bf16);
			if ( status == SPARK_STATUS_OK )
			{
				const uint32_t own_first = s->base.tp_rank * select_slice;
				const uint32_t own_rows = own_first < rows ? (rows - own_first < select_slice ? rows - own_first : select_slice) : 0u;
				if ( own_rows != 0u )
				{
					if ( candidates != 0u )
					{
						if ( LmIndexShardCandidateScatterLaunchC(b->shard_query_gathered_bf16, (uint64_t)select_slice * keep, D, keep, own_rows, pools, b->selection_scores, stream) != SPARK_GPU_SUCCESS )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					}
					else if ( Glm5NextSkl2_g5n_pool_permute_256(own_rows, 1u, 1u, 0u, 1u, stream, b->shard_query_gathered_bf16, b->selection_scores, pools, local_stride,
						(uint64_t)select_slice * local_stride * sizeof(float), D, b->sequence_of_row + own_first, b->context_length, b->positions + own_first, G5N_SELECTED, 1u, 1u) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					(void)LmTopkExactRowsLaunchC(b->selection_scores, own_rows, pools, keep, b->selected_pools, stream, b->sequence_of_row + own_first, b->context_length, b->positions + own_first, G5N_SELECTED, G5N_KPOOL);
					if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				status = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, select_slice, 2u * keep, b->selected_pools, b->shard_partials_f32);
				if ( status == SPARK_STATUS_OK && Glm5NextSkl2_g5n_pool_expand_256(rows, 1u, 1u, 0u, 1u, stream, b->shard_partials_f32, b->sequence_of_row, b->context_length, b->positions, b->selected_positions, rows, G5N_SELECTED, 1u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		if ( status == SPARK_STATUS_OK && old_ctx != 0u )
		{
			if ( Glm5NextSkl2_g5n_gather_meta_32(1u, 1u, 1u, 0u, 1u, stream, b->sequence_of_row, old_ctx, s->gather_seq, s->gather_offset, s->gather_prior_ctx) != SPARK_GPU_SUCCESS ||
				LmKvShardGatherPackRangeLaunchC(b->cache, s->gather_seq, s->gather_offset, s->gather_prior_ctx, 1u, 0u, LM_KV_SHARD_KEYS_ALL, prior_local_keys, (uint8_t *)b->shard_partials_f32, G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, kv_pack_units, 0u, b->shard_partials_f32, b->shard_query_gathered_bf16);
			if ( status == SPARK_STATUS_OK && Glm5NextSkl2_g5n_unpack_prior_kv_64(prior_local_keys, D, 1u, 0u, 1u, stream, b->cache.shard.degree, b->cache.shard.grain, b->shard_query_gathered_bf16, kv_rank_stride, prior_local_keys, old_ctx, kv_all) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( status == SPARK_STATUS_OK )
		{
			uint8_t *ub = (uint8_t *)b->shard_partials_f32;
			status = Glm5NextCheckLaunch(s, Glm5NextMlaGatherPrefillLaunch(b, kv_all, rows, total_ctx, sparse,
				sparse ? (uint32_t *)ub : (uint32_t *)0, sparse ? ub + union_pos_bytes : (uint8_t *)0,
				sparse ? (uint32_t *)(ub + union_pos_bytes + union_mask_bytes) : (uint32_t *)0, union_cap, stream), "attention gather prefill", layer);
		}
		return status == SPARK_STATUS_OK ? Glm5NextCheckLaunch(s, Glm5NextAttentionOutput(b, rows, sms, stream), "attention output", layer) : status;
	}
	if ( combine != 0u )
	{
		float *idx_send = index_seqs != 0u ? (float *)(b->query_latent_bf16 + (uint64_t)query_seqs * G5N_HIDDEN) : (float *)0;
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		status = Glm5NextCheckLaunch(s, Glm5NextAttentionHead(b, rows, context, sms, stream, 1u, idx_send, 0, 0u), "attention head", layer);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( status == SPARK_STATUS_OK )
			status = Glm5NextRound(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, query_seqs + index_seqs, b->query_latent_bf16, b->shard_query_gathered_bf16);
		if ( status == SPARK_STATUS_OK && index_seqs != 0u )
		{
			const uint64_t combined_floats = (uint64_t)(query_seqs + index_seqs) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
			local_b.shard_query_stride = (uint64_t)(query_seqs + index_seqs) * G5N_HIDDEN;
			status = Glm5NextCheckLaunch(s, Glm5NextIndexSelect(&local_b, rows, context, stream, (const float *)(b->shard_query_gathered_bf16 + (uint64_t)query_seqs * G5N_HIDDEN), combined_floats, 0u), "index select", layer);
		}
	}
	else
	{
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		status = Glm5NextCheckLaunch(s, Glm5NextAttentionHead(b, rows, context, sms, stream, 0u, 0, 0, 0u), "attention head", layer);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( status == SPARK_STATUS_OK )
			status = Glm5NextRound(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, index_seqs, candidates != 0u ? (const void *)b->selection_scores : (const void *)b->index_local_scores, (void *)b->index_gathered_scores);
		if ( status == SPARK_STATUS_OK )
			status = Glm5NextCheckLaunch(s, Glm5NextAttentionTail(b, rows, context, sms, stream), "attention tail", layer);
		if ( status == SPARK_STATUS_OK )
			status = Glm5NextRound(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, query_seqs, b->query_latent_bf16, b->shard_query_gathered_bf16);
	}
	if ( status == SPARK_STATUS_OK ) status = Glm5NextCheckLaunch(s, Glm5NextAttentionPartial(&local_b, rows, stream), "attention partial", layer);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextRound(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, SparkGlm5NextKvShardPartialSequences(rows, D, UINT32_MAX), b->shard_partials_f32, b->shard_partials_received_f32);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextCheckLaunch(s, Glm5NextAttentionMerge(b, rows, sms, stream), "attention merge", layer);
	return status;
}

static inline SparkStatus Glm5NextTapStreams(const Glm5NextModelState *s, const Glm5NextFrame *f, const uint16_t *streams, uint32_t layer)
{
	if ( s->tap_slab == 0 || s->tap_output[layer] < 0 ) return SPARK_STATUS_OK;
	const uint32_t rows = f->step->rows;
	const uint64_t off = (uint64_t)f->step->dispatch_row_offset * s->tap_stride + (uint64_t)s->tap_output[layer] * G5N_HIDDEN;
	return NormSkl2_lm_stream_mean_rows_pdl((G5N_HIDDEN + G5N_THREADS - 1u) / G5N_THREADS, rows, 1u, 0u, 1u, f->stream, streams, s->tap_slab + off, rows, G5N_HC, G5N_HIDDEN, s->tap_stride) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Glm5NextHyperNorm(Glm5NextModelState *s, Glm5NextFrame *f, uint32_t layer, Glm5NextPart part)
{
	const Glm5NextLayerWeights *w = &s->layers[layer];
	const uint16_t *s_in = f->stream_bank != 0u ? s->snapshot : s->streams;
	uint16_t *s_out = f->stream_bank != 0u ? s->streams : s->snapshot;
	const uint16_t *post_out = f->post_pending != 0u ? f->b.attention_out_bf16 : (const uint16_t *)0;
	const void *fn = part == GLM5_NEXT_FFN_PART ? w->hc_ffn_fn : w->hc_attn_fn;
	const void *base = part == GLM5_NEXT_FFN_PART ? w->hc_ffn_base : w->hc_attn_base;
	const void *scale = part == GLM5_NEXT_FFN_PART ? w->hc_ffn_scale : w->hc_attn_scale;
	const void *norm = part == GLM5_NEXT_FFN_PART ? w->post_attn_norm : w->attn_norm;
	f->b.prenormed = 1u;
	if ( f->post_pending != 0u ) { f->stream_bank ^= 1u; f->post_pending = 0u; }
	SparkStatus status = Glm5NextCheckLaunch(s, Glm5NextHcPostNorm(&f->b, s_in, post_out, s_out, fn, base, scale, norm, f->step->rows, f->stream), part == GLM5_NEXT_FFN_PART ? "ffn hc site" : "attention hc site", layer);
	if ( status == SPARK_STATUS_OK && part == GLM5_NEXT_ATTENTION_PART && layer > 0u )
		status = Glm5NextTapStreams(s, f, s_out, layer - 1u);
	return status;
}

static inline SparkStatus Glm5NextHyperPost(Glm5NextModelState *s, Glm5NextFrame *f, uint32_t layer, Glm5NextPart part)
{
	if ( layer + 1u < G5N_LAYERS || part == GLM5_NEXT_ATTENTION_PART ) { f->post_pending = 1u; return SPARK_STATUS_OK; }
	const uint16_t *src = f->stream_bank != 0u ? s->snapshot : s->streams;
	f->stream_bank = 0u;
	SparkStatus status = Glm5NextCheckLaunch(s, Glm5NextHcPostFrom(&f->b, src, s->streams, f->step->rows, f->stream), "ffn hc post", layer);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextTapStreams(s, f, s->streams, layer);
	return status;
}

static inline SparkStatus Glm5NextStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *stream_void)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
	memset(f, 0, sizeof(*f));
	f->step = step; f->stream = (SparkGpuStream)stream_void;
	f->context = step->commit != 0u && step->gather_context != 0u && step->gather_context <= s->context_capacity ? step->gather_context : s->context_capacity;
	if ( f->context < G5N_KPOOL ) f->context = G5N_KPOOL;
	if ( s->base.kv_attached == 0u || step->rows == 0u || step->rows > s->base.max_rows || step->sequences == 0u || step->sequences > s->base.slots ||
		!step->recurrent_index || !step->sequence_row_begin || !step->sequence_row_indices || (step->commit == 0u && step->rows > s->verify_rows) ||
		(step->tree != 0u && (step->commit != 0u || step->sequences != 1u || !step->slots || !step->fork_positions || !step->slot_offsets ||
			!step->parent_rows || !step->state_loads || !step->state_saves || !s->kda_snapshots)) )
	{
		fprintf(stderr, "%s: step refused rows=%u seqs=%u commit=%u kv=%u\n", s->cfg->tag, step->rows, step->sequences, step->commit, s->base.kv_attached);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( Glm5NextSkl2_hc_expand_streams_256(((G5N_HIDDEN >> 3u) + G5N_THREADS - 1u) / G5N_THREADS, step->rows, 1u, 0u, 1u, f->stream,
		step->hidden_bf16, s->streams, G5N_HC, G5N_HIDDEN, step->rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextStepLayer(void *model, void *frame_void, uint32_t layer, void *queue)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
	const SparkStageRunnerStep *step = f->step;
	SparkStatus status;
	(void)queue;
	Glm5NextBindLayer(s, step, layer, &f->b);
	status = Glm5NextHyperNorm(s, f, layer, GLM5_NEXT_ATTENTION_PART);
	if ( status == SPARK_STATUS_OK )
	{
		if ( SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer) )
		{
			CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			status = Glm5NextCheckLaunch(s, Glm5NextKda(&f->b, step->rows, step->sequences, step->commit, step->multiprocessors, f->stream), "kda", layer);
			CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		}
		else
			status = Glm5NextLatentAttention(s, &f->b, step, f->context, f->stream);
	}
	if ( status == SPARK_STATUS_OK )
		status = Glm5NextRound(s, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, step->rows, f->b.attention_out_bf16, f->b.attention_out_bf16);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextHyperPost(s, f, layer, GLM5_NEXT_ATTENTION_PART);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextHyperNorm(s, f, layer, GLM5_NEXT_FFN_PART);
	if ( status == SPARK_STATUS_OK )
	{
		if ( layer >= G5N_FIRST_ROUTED )
		{
			const void *w1 = 0, *w2 = 0;
			status = Glm5NextCheckLaunch(s, Glm5NextMoeRoute(&f->b, step->rows, step->multiprocessors, f->stream), "moe route", layer);
			if ( status == SPARK_STATUS_OK )
				status = s->base.services->expert_weights(s->base.services->context, layer, f->b.group_row_offset, step->rows * G5N_TOP_K, &w1, &w2);
			if ( status == SPARK_STATUS_OK )
			{
				f->b.expert_w1_weight = w1; f->b.expert_w2_weight = w2;
				if ( LmWeightCodecScaleEncodingC(s->cfg->expert_codec) != LM_SCALE_ENCODING_NONE )
				{
					f->b.expert_w1_scale = (const uint8_t *)w1 - f->b.w->expert_w1_offset + f->b.w->expert_w1_scale_offset;
					f->b.expert_w2_scale = (const uint8_t *)w2 - f->b.w->expert_w2_offset + f->b.w->expert_w2_scale_offset;
				}
				status = Glm5NextCheckLaunch(s, Glm5NextMoeExpertsC(s->cfg->expert_codec, &f->b, step->rows, step->multiprocessors, f->stream), "moe experts", layer);
				s->base.services->layer_done(s->base.services->context, layer);
			}
		}
		else
		{
			status = Glm5NextCheckLaunch(s, Glm5NextDenseMlp(&f->b, step->rows, step->multiprocessors, f->stream), "dense mlp", layer);
			s->base.services->layer_done(s->base.services->context, layer);
		}
	}
	if ( status == SPARK_STATUS_OK )
		status = Glm5NextRound(s, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, step->rows, f->b.attention_out_bf16, f->b.attention_out_bf16);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextHyperPost(s, f, layer, GLM5_NEXT_FFN_PART);
	return status;
}

static inline SparkStatus Glm5NextStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextFrame *f = (Glm5NextFrame *)frame_void;
	(void)queue;
	if ( status == SPARK_STATUS_OK )
	{
		const uint32_t rows = f->step->rows;
		if ( Glm5NextSkl2_hc_streams_mean_256(rows, 1u, 1u, 0u, 1u, f->stream, s->streams, s->streams_mean, G5N_HIDDEN, rows) != SPARK_GPU_SUCCESS ||
			NormSkl2_bf16_rmsnorm_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, f->stream, s->streams_mean, s->final_norm, f->step->hidden_bf16, G5N_HIDDEN, G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS ||
			SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
		else
		{
			s->steps++;
			if ( rows > f->step->sequences ) s->prefill_rows += rows;
		}
	}
	return status;
}

static inline SparkStatus Glm5NextStep(void *model, const SparkStageRunnerStep *step, void *stream_void)
{
	Glm5NextFrame frame;
	SparkStatus status = Glm5NextStepBegin(model, step, &frame, stream_void);
	if ( status != SPARK_STATUS_OK ) return status;
	for ( uint32_t l = 0u; l < G5N_LAYERS && status == SPARK_STATUS_OK; ++l )
		status = Glm5NextStepLayer(model, &frame, l, stream_void);
	return Glm5NextStepEnd(model, &frame, status, stream_void);
}

static inline SparkStatus Glm5NextOpenWith(const Glm5NextConfig *cfg, const SparkStageRunnerModelOpen *request,
	void **model_out, SparkStageRunnerModelGeometry *geometry)
{
	const SparkStageRunnerConfiguration *conf = request != 0 ? request->configuration : 0;
	const SparkStageRunnerServices *services = request != 0 ? request->services : 0;
	Glm5NextModelState *s;
	CudaStageKvViewDesc kv[2];
	CudaStageRecurrent parts[4];
	SparkStatus status;
	if ( !conf || !services || !model_out || !geometry ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( conf->stage_count != 1u || conf->tp_degree != cfg->tp_degree || conf->tp_rank >= conf->tp_degree ||
		conf->max_input_row_count == 0u || conf->state_budget_bytes == 0u ||
		!conf->device_collective || conf->kv_pages_per_sequence == 0u || conf->resident_sequence_capacity > conf->max_active_sequence_count )
	{
		fprintf(stderr, "%s: runner must be 1 TP%u stage with collective and KV pages\n", cfg->tag, cfg->tp_degree);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	s = (Glm5NextModelState *)calloc(1u, sizeof(*s));
	if ( !s ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->cfg = cfg;
	s->base.services = services; s->base.tp_degree = conf->tp_degree; s->base.tp_rank = conf->tp_rank;
	s->base.max_rows = conf->max_input_row_count;
	s->base.slots = conf->resident_sequence_capacity > conf->max_active_sequence_count ? conf->resident_sequence_capacity : conf->max_active_sequence_count;
	s->context_capacity = conf->kv_pages_per_sequence * G5N_PAGE_SLOTS;
	s->collective_capacity = conf->device_collective->max_active_sequence_count;
	s->kda_state_slot_bytes = (uint64_t)Glm5NextRankHeads(G5N_KDA_HEADS, s->base.tp_degree) * G5N_KDA_KEY * G5N_KDA_VALUE * sizeof(float);
	s->kda_window_slot_bytes = (uint64_t)Glm5NextRankHeads(G5N_KDA_HEADS, s->base.tp_degree) * G5N_KDA_KEY * G5N_KDA_CONV * sizeof(uint16_t);
	s->verify_rows = cfg->verify_rows;
	for ( uint32_t l = 0u; l < G5N_LAYERS; ++l )
		{ s->tap_output[l] = -1; s->layers[l].kda_ordinal = Glm5NextKdaOrdinal(l); s->layers[l].dsa_ordinal = Glm5NextDsaOrdinal(l); }
	if ( SparkGlm5NextKvShardFits(s->base.tp_degree, s->base.max_rows) == 0u ||
		SparkGlm5NextIndexCpGatherSequences(s->base.max_rows, Glm5NextLocalStride(s, s->context_capacity)) > s->collective_capacity ||
		SparkGlm5NextKvShardPartialSequences(s->base.max_rows, s->base.tp_degree, UINT32_MAX) > s->collective_capacity ||
		SparkGlm5NextKvShardQuerySequences(s->base.max_rows, s->base.tp_degree) > s->collective_capacity ||
		s->base.max_rows > s->collective_capacity )
		{ Glm5NextFree(s); free(s); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	memset(geometry, 0, sizeof(*geometry));
	status = Glm5NextPackOpen(s, conf->rank_pack_path, cfg->expert_codec, geometry);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextAllocate(s, 0u);
	if ( status == SPARK_STATUS_OK ) status = Glm5NextLaneAllocate(s);
	if ( status != SPARK_STATUS_OK ) { Glm5NextFree(s); free(s); return status; }
	geometry->hidden = G5N_HIDDEN; geometry->vocab = G5N_VOCAB; geometry->total_layers = G5N_LAYERS;
	geometry->first_layer = 0u; geometry->layer_count = G5N_LAYERS; geometry->rms_epsilon = G5N_EPS;
	geometry->pack_bytes = s->file_bytes; geometry->head_prenormed = 1u;
	Glm5NextKvDescs(kv); CudaStageKvGeometryC(kv, 2u, geometry);
	geometry->kv_shard = SparkGlm5NextKvShardLatent(s->base.tp_rank, s->base.tp_degree);
	geometry->recurrent_bytes = CudaStageRecurrentBytes(parts, Glm5NextRecurrentParts(s, parts));
	geometry->tree_verify = s->verify_rows != 0u ? 1u : 0u; geometry->tree_slot_grain = G5N_KPOOL * s->base.tp_degree;
	geometry->experts = G5N_EXPERTS; geometry->top_k = G5N_TOP_K;
	geometry->expert_w1_offset = s->expert_w1_offset; geometry->expert_w2_offset = s->expert_w2_offset;
	fprintf(stderr, "%s: rank %u/%u rows=%u slots=%u context=%u collective=%u pack=%llu bytes recurrent=%llu bytes per slot\n", cfg->tag,
		s->base.tp_rank, s->base.tp_degree, s->base.max_rows, s->base.slots, s->context_capacity, s->collective_capacity,
		(unsigned long long)s->file_bytes, (unsigned long long)geometry->recurrent_bytes);
	*model_out = s;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextManifestCheck(void *model, const SparkWeightdManifest *manifest)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)model;
	uint64_t covered = 0u;
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const Glm5NextPackEntry *e = &s->entries[i];
		if ( e->tensor_kind != GLM5_NEXT_T_EXPERT_UP_GATE && e->tensor_kind != GLM5_NEXT_T_EXPERT_DOWN ) continue;
		const SparkStatus st = SparkExpertPlanesCovered(manifest, e->tensor_kind, e->layer_index, e->weight_codec, e->scale_encoding,
			e->group_count, e->payload_offset, e->payload_bytes, e->scale_offset, e->scale_bytes, &covered);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	if ( covered != manifest->range_count ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextBind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	(void)geometry;
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const Glm5NextPackEntry *e = &s->entries[i];
		const void *p = 0;
		if ( e->tensor_kind == GLM5_NEXT_T_EXPERT_UP_GATE || e->tensor_kind == GLM5_NEXT_T_EXPERT_DOWN ||
			e->tensor_kind == GLM5_NEXT_T_EMBEDDING || e->tensor_kind == GLM5_NEXT_T_LM_HEAD ||
			(e->layer_index >= G5N_LAYERS && e->layer_index != GLM5_NEXT_PACK_GLOBAL_LAYER) )
			continue;
		if ( SparkWeightdLazyPackSlice(lazy_pack, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( e->tensor_kind == GLM5_NEXT_T_FINAL_NORM ) { s->final_norm = p; continue; }
		if ( Glm5NextPlaceTensor(&s->layers[e->layer_index], e->tensor_kind, p) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( !s->final_norm ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static inline void Glm5NextClose(void *model)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	if ( !s ) return;
	Glm5NextFree(s);
	free(s);
}

static inline SparkStatus Glm5NextAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)model;
	CudaStageKvViewDesc descs[2];
	Glm5NextKvDescs(descs);
	return CudaStageKvAttachC(s->cfg->tag, descs, 2u, model, kv);
}

static inline SparkStatus Glm5NextRecurrentCopy(void *model, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, void *stream)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)model;
	CudaStageRecurrent parts[4];
	return CudaStageRecurrentCopy(s->cfg->tag, parts, Glm5NextRecurrentParts(s, parts), s->base.slots, to_buffer, slot, buffer, bytes, stream);
}

static inline SparkStatus Glm5NextResetSlot(void *model, uint32_t slot, void *stream)
{
	const Glm5NextModelState *s = (const Glm5NextModelState *)model;
	CudaStageRecurrent parts[4];
	return CudaStageRecurrentReset(parts, Glm5NextRecurrentParts(s, parts), s->base.slots, slot, stream);
}

static inline void Glm5NextLaneFold(Glm5NextModelState *s)
{
	for ( uint32_t l = 0u; l < SPARK_STAGE_RUNNER_LANES; ++l )
	{
		const Glm5NextModelState *copy = (const Glm5NextModelState *)s->base.lane_states[l];
		if ( s->base.lane_bound[l] == 0u || !copy ) continue;
		s->steps += copy->steps - s->base.lane_base[l][0]; s->base.lane_base[l][0] = copy->steps;
		s->prefill_rows += copy->prefill_rows - s->base.lane_base[l][1]; s->base.lane_base[l][1] = copy->prefill_rows;
	}
}

static inline SparkStatus Glm5NextLane(void *model, uint32_t lane, const SparkStageRunnerStep *step, const SparkStageRunnerServices *services, void **lane_model)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	Glm5NextModelState *copy;
	if ( lane >= SPARK_STAGE_RUNNER_LANES || !step || !services || !lane_model || !s->base.lane_states[lane] || !s->lane_scratch )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->rows > s->base.max_rows ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	Glm5NextLaneFold(s);
	copy = (Glm5NextModelState *)s->base.lane_states[lane];
	memcpy(copy, s, sizeof(*copy));
	copy->base.services = services;
	if ( lane != 0u )
	{
		void **dst[G5N_SCRATCH_FIELDS], **src[G5N_SCRATCH_FIELDS];
		const uint32_t count = Glm5NextScratch(copy, dst);
		if ( Glm5NextScratch(s->lane_scratch, src) != count ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t i = 0u; i < count; ++i ) *dst[i] = *src[i];
	}
	s->base.lane_bound[lane] = 1u;
	s->base.lane_base[lane][0] = copy->steps; s->base.lane_base[lane][1] = copy->prefill_rows;
	*lane_model = copy;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Glm5NextTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	char detail[64];
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	snprintf(detail, sizeof(detail), "layer outputs are the mean of the %u streams", G5N_HC);
	return CudaStageTapPlanApplyC(s->cfg->tag, detail, plan, s->tap_output, G5N_LAYERS, &s->tap_slab, &s->tap_stride, 0);
}

static inline void Glm5NextReport(void *model, uint32_t rank)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	CudaStageReportField fields[3];
	Glm5NextLaneFold(s);
	fields[0].name = "steps"; fields[0].value = s->steps;
	fields[1].name = "prefill_rows"; fields[1].value = s->prefill_rows;
	fields[2].name = "context_capacity"; fields[2].value = s->context_capacity;
	CudaStageReport(s->cfg->report_tag, rank, fields, 3u);
}

static inline SparkStatus Glm5NextKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	Glm5NextModelState *s = (Glm5NextModelState *)model;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	Glm5NextLayerBuffers b;
	SparkStatus status = SPARK_STATUS_OK;
	if ( !kept || step->commit != 0u || step->rows == 0u || step->rows > s->verify_rows || step->sequences == 0u ||
		step->sequences > s->base.slots || !step->recurrent_index || !step->sequence_row_begin || !step->sequence_row_indices )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u && (step->sequences != 1u || !step->slots || !step->sequence_of_row) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < G5N_LAYERS && status == SPARK_STATUS_OK; ++l )
		if ( s->layers[l].kda_ordinal != G5N_NO_ORDINAL )
		{
			Glm5NextBindLayer(s, step, l, &b);
			status = Glm5NextCheckLaunch(s, Glm5NextKdaRecur(&b, step->rows, step->sequences, kept, 1u, stream), "kda keep rows", l);
		}
	if ( status == SPARK_STATUS_OK && step->tree != 0u )
	{
		CudaStageKeepMoveViewsC(G5N_PAGE_SLOTS, G5N_KV_PAGE_BYTES, G5N_KV_SLOT_BYTES, &s->base, s->latent_views, G5N_DSA_LAYERS, G5N_LATENT, step->rows, step, kept, stream, false);
		CudaStageKeepMoveViewsC(G5N_PAGE_SLOTS, G5N_INDEX_KV_PAGE_BYTES, G5N_INDEX_KV_SLOT_BYTES, &s->base, s->index_views, G5N_DSA_LAYERS, G5N_INDEX_PACKED, step->rows, step, kept, stream, false);
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return status;
}
