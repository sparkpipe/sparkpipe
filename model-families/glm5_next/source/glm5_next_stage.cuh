#pragma once

#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "runtime/launch.h"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/attn_prefill.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/formats/bf16.cuh"
#include "inference/kernels/hc.cuh"
#include "inference/kernels/hc_site.cuh"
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
#include "inference/runner/stage_model_cuda.cuh"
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

struct Glm5NextSkl2BundleTag {};

template<typename... Args>
static inline SparkGpuError Glm5NextSkl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<Glm5NextSkl2BundleTag>(kGlm5NextSkl2Cubin, sizeof(kGlm5NextSkl2Cubin), (const char *)kGlm5NextSkl2Manifest,
		sizeof(kGlm5NextSkl2Manifest) - 1u, kGlm5NextSkl2Names, (uint32_t)GLM5NEXTSKL2_COUNT, id, grid, block, shared, stream, args...);
}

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

#define G5N_THREADS 256u
#define G5N_TILE_N 128u
#define G5N_STREAM_EXPERT_ROWS 512u
#define G5N_STREAM_EXPERT_W2_ROWS 128u
#define G5N_KDA_DELTA_COLUMNS 16u
#define G5N_POOL_BLOCK_POOLS 32u
#define G5N_POOL_BLOCK_ROWS 16u
#define G5N_POOL_ROWS_MIN 64u
#define G5N_NO_ORDINAL 0xffffffffu

static_assert(SPARK_GLM5_NEXT_MODEL_MLA_QK_ROPE_HEAD_DIMENSION == 0u, "the latent slot carries no rope part");
static_assert(G5N_HC == LM_HC_SITE_STREAMS && G5N_HC_MIX == LM_HC_SITE_MIX, "the HC site is specialised for four streams");
static_assert(G5N_THREADS == LM_HC_SITE_THREADS, "the HC site runs the stage block size");
static_assert(G5N_HIDDEN % LmBf16Format::kTileK == 0u && G5N_QA % LmBf16Format::kTileK == 0u, "projections cover whole BF16 K tiles");
static_assert(G5N_KDA_KEY == G5N_KDA_VALUE, "the convolution windows and replay slabs hold q, k and v rows of one width");

struct Glm5NextKv
{
	static constexpr uint32_t kSlotBytes = SPARK_GLM5_NEXT_MODEL_KV_SLOT_BYTES;
	static constexpr uint32_t kPageSlots = G5N_PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = kSlotBytes * kPageSlots;
	static constexpr bool kGrows = true;
	static __host__ __device__ constexpr uint32_t PageOf(uint32_t position) { return position / kPageSlots; }
	static __host__ __device__ constexpr uint32_t SlotInPage(uint32_t position) { return position % kPageSlots; }
	static __host__ __device__ constexpr uint64_t PagesForTokens(uint64_t tokens) { return (tokens + kPageSlots - 1u) / kPageSlots; }
	static __host__ __device__ constexpr uint64_t PoolBytes(uint64_t pages) { return pages * (uint64_t)kPageBytes; }
};

struct Glm5NextIndexKv
{
	static constexpr uint32_t kSlotBytes = G5N_INDEX_PACKED * 2u;
	static constexpr uint32_t kPageSlots = G5N_PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = kSlotBytes * kPageSlots;
	static constexpr bool kGrows = true;
	static __host__ __device__ constexpr uint32_t PageOf(uint32_t position) { return position / kPageSlots; }
	static __host__ __device__ constexpr uint32_t SlotInPage(uint32_t position) { return position % kPageSlots; }
	static __host__ __device__ constexpr uint64_t PagesForTokens(uint64_t tokens) { return (tokens + kPageSlots - 1u) / kPageSlots; }
	static __host__ __device__ constexpr uint64_t PoolBytes(uint64_t pages) { return pages * (uint64_t)kPageBytes; }
};

typedef struct Glm5NextLayerWeights
{
	const void *attn_norm;
	const void *q_a;
	const void *q_a_norm;
	const void *q_b;
	const void *kv_a;
	const void *kv_a_norm;
	const void *kv_b_key;
	const void *kv_b_value;
	const void *attn_output;
	const void *post_attn_norm;
	const void *index_q;
	const void *index_k;
	const void *index_head;
	const void *index_norm_weight;
	const void *index_norm_bias;
	const void *index_compress_ape;
	const void *index_compress_gate;
	const void *dense_gate_up;
	const void *dense_down;
	const void *router;
	const float *router_correction;
	const void *shared_gate_up;
	const void *shared_down;
	const void *kda_qkv_beta;
	const void *kda_decay_gate_down;
	const void *kda_decay_up;
	const void *kda_gate_up;
	const void *kda_q_conv;
	const void *kda_k_conv;
	const void *kda_v_conv;
	const float *kda_decay_bias;
	const float *kda_head_log_scale;
	const void *kda_out_norm;
	const void *kda_out;
	const void *hc_attn_fn;
	const void *hc_attn_base;
	const void *hc_attn_scale;
	const void *hc_ffn_fn;
	const void *hc_ffn_base;
	const void *hc_ffn_scale;
	uint64_t expert_w1_offset;
	uint64_t expert_w1_scale_offset;
	uint64_t expert_w2_offset;
	uint64_t expert_w2_scale_offset;
	uint64_t seen;
	uint32_t kda_ordinal;
	uint32_t dsa_ordinal;
} Glm5NextLayerWeights;

struct Glm5NextLayerBuffers
{
	const Glm5NextLayerWeights *w;
	uint32_t layer_index;
	uint32_t tp_rank;
	uint32_t attn_heads;
	uint32_t q_b_rows;
	uint32_t attn_output_columns;
	uint32_t dense_gate_up_rows;
	uint32_t dense_intermediate;
	uint32_t expert_w1_rows;
	uint32_t expert_intermediate;
	uint32_t shared_gate_up_rows;
	uint32_t shared_intermediate;
	uint32_t kda_heads;
	uint32_t row_invariant;
	uint32_t prenormed;
	const void *kv_b_key;
	const void *kv_b_value;
	const void *expert_w1_weight;
	const void *expert_w1_scale;
	const void *expert_w2_weight;
	const void *expert_w2_scale;
	uint16_t *hidden_bf16;
	uint16_t *normed_bf16;
	uint16_t *q_compressed_bf16;
	uint16_t *q_bf16;
	uint16_t *query_latent_bf16;
	uint16_t *index_query_bf16;
	uint16_t *index_key_bf16;
	uint16_t *index_head_weight_bf16;
	uint16_t *index_gate_bf16;
	uint16_t *index_packed_bf16;
	uint16_t *kv_slot_bf16;
	uint16_t *attention_latent_bf16;
	uint16_t *attention_value_bf16;
	uint16_t *attention_out_bf16;
	uint16_t *gate_up_bf16;
	uint16_t *intermediate_bf16;
	uint16_t *expert_out_bf16;
	uint16_t *shared_out_bf16;
	float *router_logits;
	float *selection_scores;
	uint32_t *selected_pools;
	uint32_t *selected_positions;
	uint32_t *route_expert;
	float *route_weight;
	uint32_t *route_source_token;
	uint32_t *route_packed_row;
	uint32_t *route_fault;
	uint32_t *group_row_offset;
	uint32_t *group_tile_prefix_w1;
	uint32_t *group_tile_prefix_w2;
	uint16_t *fused_qkvb_bf16;
	uint16_t *fused_decay_gate_bf16;
	uint16_t *kda_decay_latent_bf16;
	uint16_t *kda_beta_logit;
	uint16_t *kda_gate_bf16;
	uint16_t *kda_gate_latent_bf16;
	uint16_t *kda_decay_logit_bf16;
	float *kda_retention;
	float *kda_write_gate;
	uint8_t *kda_state_pool;
	uint32_t kda_state_slot_bytes;
	uint16_t *kda_q_window;
	uint16_t *kda_k_window;
	uint16_t *kda_v_window;
	uint16_t *kda_q_input;
	uint16_t *kda_k_input;
	uint16_t *kda_v_input;
	const uint32_t *kda_state_index;
	const uint32_t *sequence_row_begin;
	const uint32_t *sequence_row_indices;
	float *hc_mixes_f32;
	float *hc_pre_f32;
	float *hc_post_f32;
	float *hc_comb_f32;
	uint16_t *hc_collapsed_bf16;
	uint16_t *hc_snapshot_bf16;
	LmKvShardView cache;
	LmKvShardView index_cache;
	uint16_t *shard_query_gathered_bf16;
	uint64_t shard_query_stride;
	float *shard_partials_f32;
	float *shard_partials_received_f32;
	uint64_t shard_partial_stride;
	const uint32_t *sequence_of_row;
	const uint32_t *context_length;
	const uint32_t *positions;
	const uint32_t *slots;
	const uint32_t *fork_positions;
	const uint32_t *slot_offsets;
	const uint32_t *parent_rows;
	const uint32_t *state_loads;
	const uint32_t *state_saves;
	float *kda_snapshots;
	uint32_t index_owner_rank;
	uint32_t index_owner_degree;
	float *index_local_scores;
	const float *index_gathered_scores;
	uint32_t single_sequence;
	uint32_t prefill_unified;
};

static int32_t Glm5NextExactLinearLaunch(const uint16_t *activation, const void *weight, uint16_t *output_bf16, float *output_f32, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t allow_split, SparkGpuStream stream)
{
	const uint32_t chunks = input_dimension >> 3u;
	const uint32_t use_f32 = output_f32 != 0 ? 1u : 0u;
	if ( allow_split != 0u && output_dimension <= LM_SKINNY_SPLIT_MAX_OUTPUTS && chunks >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_exact_split_linear_256, dim3((output_dimension + 3u) / 4u, (rows + 7u) / 8u), G5N_THREADS, 0u, stream,
			(const uint16_t *)weight, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, use_f32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	if ( chunks >= 32u )
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_exact_linear_l32_r8, dim3((output_dimension + 3u) / 4u, (rows + 63u) / 64u), G5N_THREADS, 0u, stream,
			(const uint16_t *)weight, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, use_f32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( chunks >= 16u )
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_exact_linear_l16_r4, dim3((output_dimension + 3u) / 4u, (rows + 63u) / 64u), G5N_THREADS, 0u, stream,
			(const uint16_t *)weight, activation, output_bf16, output_f32, rows, input_dimension, output_dimension, use_f32) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextSkinnyMulti(const Glm5NextLayerBuffers *b, const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *activation,
	uint32_t rows, uint32_t input_dimension, SparkGpuStream stream)
{
	if ( rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u && (input_dimension & 7u) == 0u && (input_dimension >> 3u) >= 16u &&
		LmIsAligned16(activation) )
	{
		uint32_t ok = 1u;
		for ( uint32_t i = 0u; i < count; ++i )
			if ( targets[i].output_column_offset != 0u || targets[i].output_row_stride != targets[i].output_dimension || !LmIsAligned16(targets[i].weight) )
				ok = 0u;
		if ( ok != 0u )
		{
			for ( uint32_t i = 0u; i < count; ++i )
			{
				const int32_t st = Glm5NextExactLinearLaunch(activation, targets[i].weight, targets[i].output_bf16, targets[i].output_f32, rows,
					input_dimension, targets[i].output_dimension, 0u, stream);
				if ( st != LM_LAUNCH_OK )
					return st;
			}
			return LM_LAUNCH_OK;
		}
	}
	return LmSkinnyDenseMulti<LmBf16Format>(targets, count, activation, rows, input_dimension, stream,
		rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u ? 1u : 0u);
}

static int32_t Glm5NextLinear(const Glm5NextLayerBuffers *b, const uint16_t *activation, const void *weight, uint16_t *output, uint32_t rows,
	uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( multiprocessors == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prefill_unified != 0u ||
		(b->row_invariant == 0u && rows >= 16u && input_dimension >= 256u && output_dimension >= 512u) )
		return LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), activation, output, (float *)0, rows, input_dimension,
			output_dimension, 0u, 0u, multiprocessors, stream);
	if ( b->row_invariant != 0u && rows > LM_SKINNY_ROWS_WIDE && (input_dimension & 7u) == 0u && (input_dimension >> 3u) >= 16u &&
		LmIsAligned16(activation) && LmIsAligned16(weight) )
		return Glm5NextExactLinearLaunch(activation, weight, output, (float *)0, rows, input_dimension, output_dimension, 1u, stream);
	return LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), activation, output, (float *)0, rows, input_dimension, output_dimension,
		b->row_invariant, multiprocessors, stream);
}

static int32_t Glm5NextLaunched(void)
{
	if ( !(SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS) )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static_assert(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");

struct alignas(8) Glm5NextMultipartDesc
{
	const void *w[5];
	void *d[5];
	uint32_t n[5];
	uint32_t tile_end[4];
	uint32_t pad;
};
static_assert(sizeof(Glm5NextMultipartDesc) == 120u, "Glm5NextMultipartDesc matches skl2 blob[120, 8]");

static int32_t Glm5NextPoolKeyBuildLaunch(LmKvShardView index_cache, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const float *compress_ape_f32, uint32_t pools, uint32_t owner_rank, uint32_t owner_degree, uint32_t local_stride,
	float *pool_keys_out, uint32_t *pool_ready_out, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_pool_key_build_128, local_stride, G5N_INDEX_DIM, 0u, stream, index_cache, sequence_of_row,
		context_length, compress_ape_f32, pools, owner_rank, owner_degree, local_stride, pool_keys_out, pool_ready_out) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextPoolScoreLaunch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16, LmKvShardView index_cache,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_positions, const float *compress_ape_f32,
	uint32_t pools, uint32_t owner_rank, uint32_t owner_degree, uint32_t local_stride, float softmax_scale, float head_scale,
	float *pool_scores, uint32_t rows, const uint32_t *fork_positions, const uint32_t *slot_offsets, uint32_t dense_limit,
	uint32_t stride_grid, SparkGpuStream stream)
{
	const uint32_t id = stride_grid != 0u ? GLM5NEXTSKL2_g5n_pool_score_stride_256 : GLM5NEXTSKL2_g5n_pool_score_256;
	const uint32_t gx = stride_grid != 0u ? stride_grid : local_stride;
	if ( Glm5NextSkl2Launch(id, dim3(gx, rows), G5N_THREADS, 0u, stream, query_bf16, head_weight_bf16, index_cache, sequence_of_row,
		context_length, row_positions, compress_ape_f32, pools, owner_rank, owner_degree, local_stride, softmax_scale, head_scale,
		pool_scores, fork_positions, slot_offsets, dense_limit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextPoolScoreRowsLaunch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16, LmKvShardView index_cache,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_positions, const float *compress_ape_f32,
	uint32_t pools, uint32_t owner_rank, uint32_t owner_degree, uint32_t local_stride, float softmax_scale, float head_scale,
	float *pool_scores, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_pool_score_rows_256,
		dim3((local_stride + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS, (rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS),
		G5N_THREADS, 0u, stream, query_bf16, head_weight_bf16, index_cache, sequence_of_row, context_length, row_positions,
		compress_ape_f32, pools, owner_rank, owner_degree, local_stride, softmax_scale, head_scale, pool_scores, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextPoolScoreCachedLaunch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16, const float *pool_keys_in,
	const uint32_t *pool_ready_in, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_positions,
	uint32_t pools, uint32_t owner_rank, uint32_t owner_degree, uint32_t local_stride, float softmax_scale, float head_scale,
	float *pool_scores, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_pool_score_cached_256,
		dim3((local_stride + G5N_POOL_BLOCK_POOLS - 1u) / G5N_POOL_BLOCK_POOLS, (rows + G5N_POOL_BLOCK_ROWS - 1u) / G5N_POOL_BLOCK_ROWS),
		G5N_THREADS, 0u, stream, query_bf16, head_weight_bf16, pool_keys_in, pool_ready_in, sequence_of_row, context_length, row_positions,
		pools, owner_rank, owner_degree, local_stride, softmax_scale, head_scale, pool_scores, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextPoolScoreMmaLaunch(const uint16_t *query_bf16, const uint16_t *head_weight_bf16,
	const float *pool_keys_in, const uint32_t *pool_ready_in, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *row_positions, uint32_t pools, uint32_t owner_rank, uint32_t owner_degree, uint32_t local_stride,
	float softmax_scale, float head_scale, float *pool_scores, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_pool_score_mma_256, dim3((local_stride + 63u) / 64u, (rows + 15u) / 16u), 256u, 77184u, stream,
		query_bf16, head_weight_bf16, pool_keys_in, pool_ready_in, sequence_of_row, context_length, row_positions,
		pools, owner_rank, owner_degree, local_stride, softmax_scale, head_scale, pool_scores, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

struct Glm5NextHcPolicy
{
	static constexpr float kNormEpsilon = G5N_EPS;

	static __device__ void Gates(const float *mixes, const float *scale3, const float *base, float *pre, float *post)
	{
		const uint32_t lane = threadIdx.x % LM_WARP_LANES;
		if ( lane < G5N_HC )
		{
			pre[lane] = SparkMathSigmoidFast(mixes[lane] * scale3[0] + base[lane]) + G5N_HC_EPS;
			post[lane] = SparkMathScaledSigmoidFast(2.0f,mixes[G5N_HC + lane] * scale3[1] + base[G5N_HC + lane]);
		}
	}

	static __device__ void Comb(const float *mixes, const float *scale3, const float *base, float *comb_out)
	{
		const uint32_t lane = threadIdx.x % LM_WARP_LANES, cell = lane & 15u;
		float value, total;
		value = mixes[2u * G5N_HC + cell] * scale3[2] + base[2u * G5N_HC + cell];
		value = __expf(value - LmHcRowMax(value, lane));
		total = LmHcRowSum(value, lane);
		value = value / total + G5N_HC_EPS;
		for ( uint32_t iteration = 0u; iteration < G5N_HC_ITERATIONS; ++iteration )
		{
			if ( iteration != 0u )
			{
				total = LmHcRowSum(value, lane);
				value /= total + G5N_HC_EPS;
			}
			total = LmHcColumnSum(value, lane);
			value /= total + G5N_HC_EPS;
		}
		if ( lane < G5N_HC * G5N_HC )
			comb_out[cell] = value;
	}
};

static int32_t Glm5NextHcSite(const Glm5NextLayerBuffers *b, const void *fn, const void *base, const void *scale, uint32_t rows, SparkGpuStream stream)
{
	if ( fn == 0 || base == 0 || scale == 0 || ((uintptr_t)fn % 16u) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmHcSite<G5N_HIDDEN, Glm5NextHcPolicy>((const uint16_t *)b->hidden_bf16, (const float *)fn, (const float *)scale, (const float *)base,
			b->hc_mixes_f32, b->hc_pre_f32, b->hc_post_f32, b->hc_comb_f32, b->hc_collapsed_bf16, b->hc_snapshot_bf16, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextHcSiteNorm(const Glm5NextLayerBuffers *b, const void *fn, const void *base, const void *scale, const void *norm_weight,
	uint32_t rows, SparkGpuStream stream)
{
	if ( fn == 0 || base == 0 || scale == 0 || norm_weight == 0 || ((uintptr_t)fn % 16u) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( LmHcSiteNorm<G5N_HIDDEN, Glm5NextHcPolicy>((const uint16_t *)b->hidden_bf16, (const float *)fn, (const float *)scale, (const float *)base,
			b->hc_mixes_f32, b->hc_pre_f32, b->hc_post_f32, b->hc_comb_f32, b->hc_collapsed_bf16, b->hc_snapshot_bf16, (const uint16_t *)norm_weight,
			b->normed_bf16, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextHcPostNorm(const Glm5NextLayerBuffers *b, const uint16_t *streams_in, const uint16_t *post_out, uint16_t *streams_out,
	const void *fn, const void *base, const void *scale, const void *norm_weight, uint32_t rows, SparkGpuStream stream)
{
	if ( fn == 0 || base == 0 || scale == 0 || norm_weight == 0 || ((uintptr_t)fn % 16u) != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( (rows >= 5u || b->prefill_unified != 0u) && LmIsAligned16(streams_in) && LmIsAligned16(b->hc_collapsed_bf16) && LmIsAligned16(norm_weight) && LmIsAligned16(b->normed_bf16) &&
		(post_out == 0 || (streams_out != streams_in && LmIsAligned16(post_out) && LmIsAligned16(streams_out))) )
	{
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
				if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_hc_multi_dot24_fuse_post, dim3(LM_HC_SITE_CLUSTER, row_tiles), 768u, 0u, stream,
					s_in, post_out + (uint64_t)r0 * G5N_HIDDEN, post_p, comb_p, s_out, (const float *)fn, (float *)b->hc_collapsed_bf16, chunk) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
			else
			{
				if ( post_out != 0 )
				{
					LM_LAUNCH_DEPENDENT((LmHcPostBf16VecKernel<G5N_HIDDEN>), chunk, G5N_THREADS, 0, stream, post_out + (uint64_t)r0 * G5N_HIDDEN,
						s_in, post_p, comb_p, s_out);
					if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
						SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				}
				if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_hc_multi_dot24_plain, dim3(LM_HC_SITE_CLUSTER, row_tiles), 768u, 0u, stream,
					active, (const uint16_t *)0, (const float *)0, (const float *)0, (uint16_t *)0, (const float *)fn, (float *)b->hc_collapsed_bf16, chunk) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
			LM_LAUNCH_DEPENDENT((LmHcSiteMultiFinishKernel<G5N_HIDDEN, Glm5NextHcPolicy, true, false, false>), chunk, G5N_THREADS, 0, stream,
				(float *)b->hc_collapsed_bf16, active, (const float *)scale, (const float *)base, (float *)0, (float *)0, post_p, comb_p,
				(uint16_t *)0, (uint16_t *)0, (const uint16_t *)norm_weight, b->normed_bf16 + (uint64_t)r0 * G5N_HIDDEN);
			if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		return Glm5NextLaunched();
	}
	if ( LmHcSitePostNorm<G5N_HIDDEN, Glm5NextHcPolicy>(streams_in, post_out, b->hc_post_f32, b->hc_comb_f32, streams_out, (const float *)fn,
			(const float *)scale, (const float *)base, (float *)b->hc_collapsed_bf16, b->hc_post_f32, b->hc_comb_f32, (const uint16_t *)norm_weight,
			b->normed_bf16, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextHcPostFrom(const Glm5NextLayerBuffers *b, const uint16_t *src_streams, uint16_t *dst_streams, uint32_t rows, SparkGpuStream stream)
{
	if ( LmIsAligned16(b->attention_out_bf16) && LmIsAligned16(src_streams) && LmIsAligned16(dst_streams) )
	{
		LM_LAUNCH_DEPENDENT((LmHcPostBf16VecKernel<G5N_HIDDEN>), rows, G5N_THREADS, 0, stream, b->attention_out_bf16, src_streams,
			b->hc_post_f32, b->hc_comb_f32, dst_streams);
		return Glm5NextLaunched();
	}
	LM_LAUNCH((LmHcPostBf16Kernel<G5N_HC>), dim3(rows, G5N_HIDDEN / G5N_THREADS), G5N_THREADS, 0, stream, b->attention_out_bf16, src_streams,
		b->hc_post_f32, b->hc_comb_f32, dst_streams, rows, G5N_HC, G5N_HIDDEN);
	return Glm5NextLaunched();
}

static int32_t Glm5NextHcPost(const Glm5NextLayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	return Glm5NextHcPostFrom(b, b->hc_snapshot_bf16, b->hidden_bf16, rows, stream);
}

#define G5N_KDA_WY_C 32u

static int32_t Glm5NextKdaWyLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t commit, SparkGpuStream stream)
{
	const uint32_t num_chunks = (rows + G5N_KDA_WY_C - 1u) / G5N_KDA_WY_C;
	float *workspace = (float *)b->expert_out_bf16;
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_wy_prepare_256, dim3(num_chunks, b->kda_heads), 256u, 87040u, stream,
		b->sequence_row_begin, b->sequence_row_indices, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16,
		b->kda_retention, b->kda_write_gate, workspace, b->kda_heads, num_chunks, rows) != SPARK_GPU_SUCCESS ||
		Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_wy_state_256, dim3(b->kda_heads, G5N_KDA_VALUE / 16u), 256u, 66048u, stream,
		b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices,
		workspace, b->attention_out_bf16, b->kda_heads, num_chunks, rows, commit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextKdaProjMmaLaunch(const Glm5NextLayerBuffers *b, uint16_t *out_q, uint16_t *out_k, uint16_t *out_v,
	uint16_t *out_beta, uint32_t rows, SparkGpuStream stream)
{
	const uint16_t *wq = (const uint16_t *)b->w->kda_qkv_beta;
	const uint32_t wide = rows >= 128u ? 1u : 0u;
	Glm5NextMultipartDesc desc = {
		{ wq, wq + (uint64_t)512u * G5N_HIDDEN, wq + (uint64_t)1024u * G5N_HIDDEN, b->w->kda_decay_gate_down, wq + (uint64_t)1536u * G5N_HIDDEN },
		{ out_q, out_k, out_v, b->fused_decay_gate_bf16, out_beta },
		{ 512u, 512u, 512u, 2u * G5N_KDA_LOW_RANK, 4u },
		{ wide != 0u ? 4u : 8u, wide != 0u ? 8u : 16u, wide != 0u ? 12u : 24u, wide != 0u ? 14u : 28u },
		0u
	};
	const uint32_t id = wide != 0u ? GLM5NEXTSKL2_g5n_multipart_mma_64x128 : GLM5NEXTSKL2_g5n_multipart_mma_32x64;
	const dim3 grid = wide != 0u ? dim3(15u, (rows + 63u) / 64u) : dim3(29u, (rows + 31u) / 32u);
	const uint32_t sh = wide != 0u ? 3u * (64u + 128u) * 128u : 3u * (32u + 64u) * 128u;
	if ( Glm5NextSkl2Launch(id, grid, 256u, sh, stream, desc, b->normed_bf16, rows, (uint32_t)G5N_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextKdaRecur(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sequences, const uint32_t *kept, uint32_t commit,
	SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t heads = b->kda_heads, rank_qk = heads * G5N_KDA_KEY, rank_v = heads * G5N_KDA_VALUE;
	if ( b->prefill_unified != 0u && kept == 0 && commit != 0u && sequences == 1u && heads == 4u && b->expert_out_bf16 != 0 )
	{
		const uint32_t has_sb = b->sequence_row_begin != 0 ? 1u : 0u;
		const uint32_t has_si = b->sequence_row_indices != 0 ? 1u : 0u;
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_causal_conv_prefill_128, dim3((rows + 7u) / 8u, 3u * (rank_qk / 128u)), 128u, 0u, stream,
			b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices,
			b->kda_q_input, b->kda_k_input, b->kda_v_input, (const uint16_t *)w->kda_q_conv, (const uint16_t *)w->kda_k_conv,
			(const uint16_t *)w->kda_v_conv, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, rank_qk, rows, has_sb, has_si) != SPARK_GPU_SUCCESS ||
			Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_conv_window_commit_128, 3u * (rank_qk / 128u), 128u, 0u, stream,
			b->kda_q_window, b->kda_k_window, b->kda_v_window, b->kda_state_index, b->sequence_row_begin, b->sequence_row_indices,
			b->kda_q_input, b->kda_k_input, b->kda_v_input, rank_qk, rows, has_sb, has_si) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return Glm5NextKdaWyLaunch(b, rows, commit, stream);
	}
	LmCausalConvStreams<uint16_t> conv;
	conv.window[0] = b->kda_q_window;
	conv.window[1] = b->kda_k_window;
	conv.window[2] = b->kda_v_window;
	conv.input_bf16[0] = b->kda_q_input;
	conv.input_bf16[1] = b->kda_k_input;
	conv.input_bf16[2] = b->kda_v_input;
	conv.output_bf16[0] = b->q_bf16;
	conv.output_bf16[1] = b->kv_slot_bf16;
	conv.output_bf16[2] = b->gate_up_bf16;
	conv.weight[0] = (const uint16_t *)w->kda_q_conv;
	conv.weight[1] = (const uint16_t *)w->kda_k_conv;
	conv.weight[2] = (const uint16_t *)w->kda_v_conv;
	conv.channels[0] = conv.channels[1] = rank_qk;
	conv.channels[2] = rank_v;
	if ( LmCausalConvStreamsLaunch<G5N_KDA_CONV, LM_CONV_SWISH, uint16_t>(conv, b->kda_state_index, b->sequence_row_begin, kept, sequences, commit,
		b->sequence_row_indices, rows, stream, commit == 0u ? b->parent_rows : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if constexpr ( LM_WARP_LANES == 32u )
	{
		if ( b->prefill_unified != 0u && kept == 0 && commit != 0u )
		{
			if ( LmDeltaRuleChunkLaunch<G5N_THREADS, G5N_KDA_KEY, G5N_KDA_VALUE, float>(b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
					b->sequence_row_begin, (const uint32_t *)0, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate,
					b->attention_out_bf16, heads, 1u, sequences, commit, b->sequence_row_indices, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		else if ( LmDeltaRuleLaunch<G5N_THREADS, G5N_KDA_KEY, G5N_KDA_VALUE, float>(rows, b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index,
				b->sequence_row_begin, kept, b->q_bf16, b->kv_slot_bf16, b->gate_up_bf16, b->kda_retention, b->kda_write_gate, b->attention_out_bf16, heads, 1u,
				sequences, commit, b->sequence_row_indices, stream, commit == 0u ? b->state_loads : (const uint32_t *)0,
				commit == 0u ? b->state_saves : (const uint32_t *)0, commit == 0u ? b->kda_snapshots : (float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		LM_LAUNCH((LmDeltaRuleKernel<G5N_THREADS, G5N_KDA_KEY, G5N_KDA_VALUE, float, G5N_KDA_DELTA_COLUMNS>),
			dim3(sequences, heads, G5N_KDA_VALUE / G5N_KDA_DELTA_COLUMNS), G5N_THREADS, G5N_KDA_KEY * G5N_KDA_DELTA_COLUMNS * sizeof(float), stream,
			b->kda_state_pool, b->kda_state_slot_bytes, b->kda_state_index, b->sequence_row_begin, kept, b->q_bf16, b->kv_slot_bf16,
			b->gate_up_bf16, b->kda_retention, b->kda_write_gate, b->attention_out_bf16, heads, 1u, sequences, commit, b->sequence_row_indices);
	return Glm5NextLaunched();
}

static int32_t Glm5NextKdaUpDecayBetaMmaLaunch(const uint16_t *fused_dg, const uint16_t *decay_up_w, const uint16_t *gate_up_w,
	const float *decay_bias, const float *head_log_scale, const uint16_t *beta_src, uint32_t beta_stride, uint32_t beta_offset,
	float *retention, uint16_t *gate_out, float *write_gate, uint32_t rank_qk, uint32_t heads, uint32_t rows, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_up_decay_beta_mma_256, dim3((rank_qk + 63u) / 64u, (rows + 63u) / 64u), 256u, 0u, stream,
		fused_dg, decay_up_w, gate_up_w, decay_bias, head_log_scale, beta_src, beta_stride, beta_offset, retention, gate_out, write_gate,
		rank_qk, heads, rows, (float)G5N_KDA_GATE_LOWER) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextKdaNormGateOutLaunch(const uint16_t *mixed, const uint16_t *gate, const float *norm_weight, const uint16_t *out_w,
	uint16_t *output, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t id = rows == 1u ? GLM5NEXTSKL2_g5n_kda_norm_gate_out_r1 :
		(rows <= 4u ? GLM5NEXTSKL2_g5n_kda_norm_gate_out_r4 : GLM5NEXTSKL2_g5n_kda_norm_gate_out_r8);
	const uint32_t gy = rows <= 4u ? 1u : (rows + 7u) / 8u;
	if ( Glm5NextSkl2Launch(id, dim3((G5N_HIDDEN + 31u) / 32u, gy), G5N_THREADS, 0u, stream,
		mixed, gate, norm_weight, out_w, output, rows, (uint32_t)G5N_HIDDEN, (float)G5N_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextKdaNormGatePrefillLaunch(const uint16_t *mixed, const uint16_t *gate, const float *norm_weight, uint16_t *output,
	uint32_t total_heads, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_norm_gate_prefill_256, (total_heads + 15u) / 16u, 256u, 0u, stream,
		mixed, gate, norm_weight, output, (float)G5N_EPS, total_heads) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextKda(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t heads = b->kda_heads, rank_qk = heads * G5N_KDA_KEY, rank_v = heads * G5N_KDA_VALUE;
	const uint32_t fused = rank_qk * 2u + rank_v + heads;
	int32_t status;
	if ( b->kda_state_pool == 0 || b->kda_state_slot_bytes != rank_qk * G5N_KDA_VALUE * sizeof(float) || w->kda_qkv_beta == 0 ||
		w->kda_decay_gate_down == 0 || w->kda_decay_up == 0 || w->kda_gate_up == 0 || w->kda_q_conv == 0 || w->kda_k_conv == 0 ||
		w->kda_v_conv == 0 || w->kda_decay_bias == 0 || w->kda_head_log_scale == 0 || w->kda_out_norm == 0 || w->kda_out == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		LM_LAUNCH((LmBf16RmsNormKernel<G5N_THREADS>), rows, G5N_THREADS, (G5N_HIDDEN + 8u) * sizeof(float), stream, b->hc_collapsed_bf16,
			(const uint16_t *)w->attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, G5N_EPS);
	const uint32_t skinny_kda = b->prefill_unified == 0u && (rows <= 8u || b->row_invariant != 0u) ? 1u : 0u;
	const uint32_t fused_kda_proj = skinny_kda == 0u && heads == 4u && (b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u)) &&
		b->fused_qkvb_bf16 != 0 && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->kda_qkv_beta) && LmIsAligned16(w->kda_decay_gate_down) ? 1u : 0u;
	uint16_t *proj_q = b->fused_qkvb_bf16;
	uint16_t *proj_k = b->fused_qkvb_bf16 + (uint64_t)rows * rank_qk;
	uint16_t *proj_v = b->fused_qkvb_bf16 + (uint64_t)rows * 2u * rank_qk;
	if ( skinny_kda != 0u )
	{
		const LmSkinnyDenseTarget targets[2] = {
			{w->kda_qkv_beta, b->fused_qkvb_bf16, 0, fused, fused, 0u, LmScaleTensorNone()},
			{w->kda_decay_gate_down, b->fused_decay_gate_bf16, 0, 2u * G5N_KDA_LOW_RANK, 2u * G5N_KDA_LOW_RANK, 0u, LmScaleTensorNone()}};
		status = Glm5NextSkinnyMulti(b, targets, 2u, b->normed_bf16, rows, G5N_HIDDEN, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("glm5 kda: the fused qkv-beta and decay-gate launch refused %u rows (%u + %u outputs over %u inputs); waves of up to %u "
				"rows and row-invariant waves run on it, so both weights and the normed rows need 16-byte alignment\n", rows, fused,
				2u * G5N_KDA_LOW_RANK, G5N_HIDDEN, LM_SKINNY_ROWS_WIDE);
	}
	else if ( fused_kda_proj != 0u )
		status = Glm5NextKdaProjMmaLaunch(b, proj_q, proj_k, proj_v, b->kda_beta_logit, rows, stream);
	else
	{
		status = Glm5NextLinear(b, b->normed_bf16, w->kda_qkv_beta, b->fused_qkvb_bf16, rows, G5N_HIDDEN, fused, sms, stream);
		if ( status == LM_LAUNCH_OK )
			status = Glm5NextLinear(b, b->normed_bf16, w->kda_decay_gate_down, b->fused_decay_gate_bf16, rows, G5N_HIDDEN, 2u * G5N_KDA_LOW_RANK, sms, stream);
	}
	if ( status != LM_LAUNCH_OK )
		return status;
	Glm5NextLayerBuffers kda_b = *b;
	if ( fused_kda_proj != 0u )
	{
		kda_b.kda_q_input = proj_q;
		kda_b.kda_k_input = proj_k;
		kda_b.kda_v_input = proj_v;
		kda_b.kda_beta_logit = b->kda_beta_logit;
	}
	else if ( rows == 1u && commit != 0u )
	{
		kda_b.kda_q_input = b->fused_qkvb_bf16;
		kda_b.kda_k_input = b->fused_qkvb_bf16 + rank_qk;
		kda_b.kda_v_input = b->fused_qkvb_bf16 + 2u * rank_qk;
		kda_b.kda_beta_logit = b->fused_qkvb_bf16 + 2u * rank_qk + rank_v;
	}
	else
		LM_LAUNCH((LmSplitQkvbKernel<G5N_THREADS>), rows, G5N_THREADS, 0, stream, b->fused_qkvb_bf16, b->kda_q_input, b->kda_k_input,
			b->kda_v_input, b->kda_beta_logit, rows, rank_qk, rank_v, heads, fused);
	const uint16_t *beta_src = fused_kda_proj != 0u ? b->kda_beta_logit : b->fused_qkvb_bf16;
	const uint32_t beta_stride = fused_kda_proj != 0u ? heads : fused;
	const uint32_t beta_offset = fused_kda_proj != 0u ? 0u : (2u * rank_qk + rank_v);
	if ( (b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u)) &&
		LmIsAligned16(b->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) && LmIsAligned16(w->kda_gate_up) )
	{
		status = Glm5NextKdaUpDecayBetaMmaLaunch(b->fused_decay_gate_bf16, (const uint16_t *)w->kda_decay_up, (const uint16_t *)w->kda_gate_up,
			w->kda_decay_bias, w->kda_head_log_scale, beta_src, beta_stride, beta_offset, b->kda_retention, b->kda_gate_bf16,
			b->kda_write_gate, rank_qk, heads, rows, stream);
		if ( status != LM_LAUNCH_OK )
			return status;
	}
	else if ( b->prefill_unified == 0u && (rows <= 64u || b->row_invariant != 0u) && LmIsAligned16(b->fused_decay_gate_bf16) && LmIsAligned16(w->kda_decay_up) && LmIsAligned16(w->kda_gate_up) )
	{
		const uint32_t tile_r = rows == 1u ? 1u : (rows <= 4u ? 4u : 8u);
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_up_decay_beta_128, dim3((rank_qk + 7u) / 8u, (rows + tile_r - 1u) / tile_r), 128u, 0u, stream,
			b->fused_decay_gate_bf16, (const uint16_t *)w->kda_decay_up, (const uint16_t *)w->kda_gate_up, w->kda_decay_bias, w->kda_head_log_scale,
			beta_src, beta_stride, beta_offset, b->kda_retention, b->kda_gate_bf16, b->kda_write_gate, rank_qk, heads, rows, tile_r,
			(float)G5N_KDA_GATE_LOWER) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		LM_LAUNCH((LmSplit2RowsKernel<G5N_THREADS>), rows, G5N_THREADS, 0, stream, b->fused_decay_gate_bf16,
			b->kda_decay_latent_bf16, b->kda_gate_latent_bf16, rows, G5N_KDA_LOW_RANK);
		status = Glm5NextLinear(b, b->kda_decay_latent_bf16, w->kda_decay_up, b->kda_decay_logit_bf16, rows, G5N_KDA_LOW_RANK, rank_qk, sms, stream);
		if ( status == LM_LAUNCH_OK )
			status = Glm5NextLinear(b, b->kda_gate_latent_bf16, w->kda_gate_up, b->kda_gate_bf16, rows, G5N_KDA_LOW_RANK, rank_v, sms, stream);
		if ( status != LM_LAUNCH_OK )
			return status;
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_kda_decay_beta_256, rows, G5N_THREADS, 0u, stream, b->kda_decay_logit_bf16,
			w->kda_decay_bias, w->kda_head_log_scale, kda_b.kda_beta_logit, b->kda_retention, b->kda_write_gate, heads, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	const bool fuse_out = b->prefill_unified == 0u && heads == 4u && (rows <= 8u || b->row_invariant != 0u) &&
		b->attention_latent_bf16 != 0 && LmIsAligned16(w->kda_out);
	if ( fuse_out )
		kda_b.attention_out_bf16 = b->attention_latent_bf16;
	status = Glm5NextKdaRecur(&kda_b, rows, sequences, (const uint32_t *)0, commit, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( fuse_out )
		return Glm5NextKdaNormGateOutLaunch(b->attention_latent_bf16, b->kda_gate_bf16, (const float *)w->kda_out_norm,
			(const uint16_t *)w->kda_out, b->attention_out_bf16, rows, stream);
	if ( LmIsAligned16(b->attention_out_bf16) && LmIsAligned16(b->kda_gate_bf16) && LmIsAligned16(w->kda_out_norm) && LmIsAligned16(b->kv_slot_bf16) )
	{
		status = Glm5NextKdaNormGatePrefillLaunch(b->attention_out_bf16, b->kda_gate_bf16, (const float *)w->kda_out_norm,
			b->kv_slot_bf16, rows * heads, stream);
		if ( status != LM_LAUNCH_OK )
			return status;
	}
	else
		LM_LAUNCH((LmRmsNormSigmoidGateKernel<G5N_THREADS>), dim3((uint64_t)rows * heads), G5N_THREADS, 0, stream, b->attention_out_bf16,
			b->kda_gate_bf16, (const float *)w->kda_out_norm, b->kv_slot_bf16, G5N_KDA_VALUE, G5N_EPS);
	return Glm5NextLinear(b, b->kv_slot_bf16, w->kda_out, b->attention_out_bf16, rows, rank_v, G5N_HIDDEN, sms, stream);
}

static int32_t Glm5NextIndexHeadSkipLaunch(const uint16_t *weight, const uint16_t *activation, uint16_t *output,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *positions, uint32_t rows,
	uint32_t dense_limit, SparkGpuStream stream)
{
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_index_head_skip_32, dim3(G5N_INDEX_HEADS, (rows + 7u) / 8u), 32u, 0u, stream,
		weight, activation, output, sequence_of_row, context_length, positions, rows, (uint32_t)G5N_HIDDEN, (uint32_t)G5N_INDEX_HEADS,
		dense_limit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextIndexQMmaSkipLaunch(const uint16_t *weight, const uint16_t *activation, uint16_t *output,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *positions, uint32_t rows,
	uint32_t dense_limit, uint32_t wide, SparkGpuStream stream)
{
	const uint32_t id = wide != 0u ? GLM5NEXTSKL2_g5n_index_q_mma_skip_64x128 : GLM5NEXTSKL2_g5n_index_q_mma_skip_32x64;
	const dim3 grid = wide != 0u ? dim3(G5N_INDEX_QUERY / 128u, (rows + 63u) / 64u) : dim3(G5N_INDEX_QUERY / 64u, (rows + 31u) / 32u);
	const uint32_t sh = wide != 0u ? 3u * (64u * 128u + 128u * 128u) : 0u;
	if ( Glm5NextSkl2Launch(id, grid, 256u, sh, stream, weight, activation, output, sequence_of_row, context_length, positions,
		rows, (uint32_t)G5N_QA, (uint32_t)G5N_INDEX_QUERY, dense_limit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextDsaIndexProjMmaLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t emit_head, SparkGpuStream stream)
{
	Glm5NextMultipartDesc desc = {
		{ b->w->index_k, b->w->index_compress_gate, b->w->index_head, 0, 0 },
		{ b->index_key_bf16, b->index_gate_bf16, b->index_head_weight_bf16, 0, 0 },
		{ G5N_INDEX_DIM, G5N_INDEX_DIM, emit_head != 0u ? G5N_INDEX_HEADS : 0u, 0u, 0u },
		{ 2u, 4u, 5u, 5u },
		0u
	};
	constexpr uint32_t sh = 3u * (64u + 64u) * 128u;
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_multipart_mma_64x64, dim3(emit_head != 0u ? 5u : 4u, (rows + 63u) / 64u), 256u, sh, stream,
		desc, b->normed_bf16, rows, (uint32_t)G5N_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextDsaHeadProjMmaLaunch(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t emit_head, SparkGpuStream stream)
{
	const uint32_t wide = rows >= 128u ? 1u : 0u;
	Glm5NextMultipartDesc desc = {
		{ b->w->q_a, b->w->kv_a, b->w->index_k, b->w->index_compress_gate, b->w->index_head },
		{ b->q_compressed_bf16, b->kv_slot_bf16, b->index_key_bf16, b->index_gate_bf16, b->index_head_weight_bf16 },
		{ G5N_QA, G5N_LATENT, G5N_INDEX_DIM, G5N_INDEX_DIM, emit_head != 0u ? G5N_INDEX_HEADS : 0u },
		{ wide != 0u ? 12u : 24u, wide != 0u ? 16u : 32u, wide != 0u ? 17u : 34u, wide != 0u ? 18u : 36u },
		0u
	};
	const uint32_t id = wide != 0u ? GLM5NEXTSKL2_g5n_multipart_mma_64x128 : GLM5NEXTSKL2_g5n_multipart_mma_32x64;
	const uint32_t gx = wide != 0u ? (emit_head != 0u ? 19u : 18u) : (emit_head != 0u ? 37u : 36u);
	const uint32_t gy = wide != 0u ? (rows + 63u) / 64u : (rows + 31u) / 32u;
	const uint32_t sh = wide != 0u ? 3u * (64u + 128u) * 128u : 3u * (32u + 64u) * 128u;
	if ( Glm5NextSkl2Launch(id, dim3(gx, gy), 256u, sh, stream, desc, b->normed_bf16, rows, (uint32_t)G5N_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextIndexScore(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, uint32_t sms, uint32_t projected, SparkGpuStream stream,
	uint32_t dense_limit = 0u, uint32_t prestored = 0u, float *local_scores_out = 0)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t degree = b->index_owner_degree, pools = SparkGlm5NextIndexCpPools(context);
	const uint32_t local_stride = SparkGlm5NextIndexCpLocalStride(pools, degree);
	float *scores_dst = local_scores_out != 0 ? local_scores_out : b->index_local_scores;
	int32_t status;
	if ( w->index_q == 0 || w->index_k == 0 || w->index_head == 0 || w->index_norm_weight == 0 || w->index_norm_bias == 0 ||
		w->index_compress_gate == 0 || w->index_compress_ape == 0 || degree < 2u || b->index_owner_rank >= degree ||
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
			if ( status != LM_LAUNCH_OK )
				return status;
		}
		LM_LAUNCH((LmLayerNormKernel<G5N_THREADS, uint16_t>), rows, G5N_THREADS, (G5N_INDEX_DIM + 8u) * sizeof(float), stream, b->index_key_bf16,
			(const uint16_t *)w->index_norm_weight, (const uint16_t *)w->index_norm_bias, b->index_key_bf16, G5N_INDEX_DIM, G5N_INDEX_DIM,
			SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON);
		if ( projected == 0u && skip_dense == 0u )
		{
			if ( dense_limit != 0u && LmIsAligned16(w->index_head) && LmIsAligned16(b->normed_bf16) )
				status = Glm5NextIndexHeadSkipLaunch((const uint16_t *)w->index_head, b->normed_bf16, b->index_head_weight_bf16,
					b->sequence_of_row, b->context_length, b->positions, rows, dense_limit, stream);
			else
				status = Glm5NextLinear(b, b->normed_bf16, w->index_head, b->index_head_weight_bf16, rows, G5N_HIDDEN, G5N_INDEX_HEADS, sms, stream);
			if ( status != LM_LAUNCH_OK )
				return status;
		}
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_index_pack_256, rows, G5N_THREADS, 0u, stream, b->index_key_bf16, b->index_gate_bf16,
			b->index_packed_bf16, (uint32_t)G5N_INDEX_DIM) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		LM_LAUNCH((LmKvShardStoreKernel<Glm5NextIndexKv, G5N_THREADS>), rows, G5N_THREADS, 0, stream, b->index_cache, b->index_packed_bf16,
			b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, rows, G5N_INDEX_PACKED);
	}
	if ( skip_dense != 0u )
		return Glm5NextLaunched();
	if ( dense_limit != 0u && rows == 1u )
	{
		LmSkinnyArguments args;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)w->index_q;
		args.activation = b->q_compressed_bf16;
		args.output_bf16 = b->index_query_bf16;
		args.scale = LmScaleTensorNone();
		args.rows = rows;
		args.input_dimension = G5N_QA;
		args.output_dimension = G5N_INDEX_QUERY;
		args.output_row_stride = G5N_INDEX_QUERY;
		args.skip_sequence_of_row = b->sequence_of_row;
		args.skip_context_length = b->context_length;
		args.skip_row_position = b->positions;
		args.skip_max_context = dense_limit;
		status = LmSkinnyLaunch<LmBf16Format>(&args, stream, 1u);
	}
	else if ( dense_limit != 0u && LmIsAligned16(w->index_q) && LmIsAligned16(b->q_compressed_bf16) )
	{
		if ( b->prefill_unified == 0u && (rows <= 16u || b->row_invariant != 0u) )
		{
			if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_index_q_exact_skip_128, dim3(G5N_INDEX_QUERY / 8u, (rows + 7u) / 8u), 128u, 0u, stream,
				(const uint16_t *)w->index_q, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->positions,
				rows, (uint32_t)G5N_QA, (uint32_t)G5N_INDEX_QUERY, dense_limit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			status = LM_LAUNCH_OK;
		}
		else
			status = Glm5NextIndexQMmaSkipLaunch((const uint16_t *)w->index_q, b->q_compressed_bf16, b->index_query_bf16,
				b->sequence_of_row, b->context_length, b->positions, rows, dense_limit, rows > 64u ? 1u : 0u, stream);
	}
	else
		status = Glm5NextLinear(b, b->q_compressed_bf16, w->index_q, b->index_query_bf16, rows, G5N_QA, G5N_INDEX_QUERY, sms, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( b->single_sequence != 0u && rows >= 64u && b->fork_positions == 0 && degree >= 8u && b->selection_scores != 0 )
	{
		float *pool_keys = b->selection_scores;
		uint32_t *pool_ready = (uint32_t *)(pool_keys + (uint64_t)local_stride * G5N_INDEX_DIM);
		status = Glm5NextPoolKeyBuildLaunch(b->index_cache, b->sequence_of_row, b->context_length, (const float *)w->index_compress_ape,
			pools, b->index_owner_rank, degree, local_stride, pool_keys, pool_ready, stream);
		if ( status != LM_LAUNCH_OK )
			return status;
		if ( b->prefill_unified != 0u )
			return Glm5NextPoolScoreMmaLaunch(b->index_query_bf16, b->index_head_weight_bf16, pool_keys, pool_ready, b->sequence_of_row,
				b->context_length, b->positions, pools, b->index_owner_rank, degree, local_stride, SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE,
				SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, stream);
		return Glm5NextPoolScoreCachedLaunch(b->index_query_bf16, b->index_head_weight_bf16, pool_keys, pool_ready, b->sequence_of_row,
			b->context_length, b->positions, pools, b->index_owner_rank, degree, local_stride, SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE,
			SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, stream);
	}
	if ( rows >= 128u && b->fork_positions == 0 )
		return Glm5NextPoolScoreRowsLaunch(b->index_query_bf16, b->index_head_weight_bf16, b->index_cache, b->sequence_of_row,
			b->context_length, b->positions, (const float *)w->index_compress_ape, pools, b->index_owner_rank, degree, local_stride,
			SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows, stream);
	return Glm5NextPoolScoreLaunch(b->index_query_bf16, b->index_head_weight_bf16, b->index_cache, b->sequence_of_row, b->context_length,
		b->positions, (const float *)w->index_compress_ape, pools, b->index_owner_rank, degree, local_stride,
		SPARK_GLM5_NEXT_MODEL_INDEX_SOFTMAX_SCALE, SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_WEIGHT_SCALE, scores_dst, rows,
		b->fork_positions, b->slot_offsets, dense_limit, dense_limit != 0u && local_stride > 128u ? 128u : 0u, stream);
}

static uint32_t Glm5NextIndexKeep(void)
{
	return G5N_SELECTED / G5N_KPOOL;
}

static uint32_t Glm5NextIndexCandidates(uint32_t rows, uint32_t local_stride)
{
	return rows >= G5N_POOL_ROWS_MIN && local_stride > 2u * Glm5NextIndexKeep() ? 1u : 0u;
}

static int32_t Glm5NextIndexCandidatePack(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, SparkGpuStream stream,
	uint2 *candidates_out = 0)
{
	const uint32_t degree = b->index_owner_degree, local_stride = SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(context), degree);
	SparkKvShard shard;
	if ( context <= G5N_SELECTED || Glm5NextIndexCandidates(rows, local_stride) == 0u )
		return LM_LAUNCH_OK;
	shard.degree = degree;
	shard.rank = b->index_owner_rank;
	shard.grain = 1u;
	LmTopkExactRowsLaunch<G5N_THREADS>(b->index_local_scores, rows, local_stride, Glm5NextIndexKeep(), b->selected_pools, stream);
	if ( LmIndexShardCandidatePackLaunch<G5N_THREADS>(shard, b->index_local_scores, local_stride, b->selected_pools, Glm5NextIndexKeep(), rows,
		candidates_out != 0 ? candidates_out : (uint2 *)b->selection_scores, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static int32_t Glm5NextAttentionQueryProject(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const int32_t status = Glm5NextLinear(b, b->q_compressed_bf16, b->w->q_b, b->q_bf16, rows, G5N_QA, b->q_b_rows, sms, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( LmPerHeadProjectChainLaunch<G5N_THREADS, G5N_NOPE, G5N_LATENT, G5N_NOPE, 0u>(b->q_bf16, (const uint16_t *)b->kv_b_key, b->query_latent_bf16,
		b->attn_heads, rows, stream, b->row_invariant, b->prefill_unified) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static int32_t Glm5NextAttentionHead(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, uint32_t sms, SparkGpuStream stream,
	uint32_t project_query = 0u, float *index_send_out = 0, uint16_t *kv_all = 0, uint32_t total_ctx = 0u)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t local_stride = SparkGlm5NextIndexCpLocalStride(SparkGlm5NextIndexCpPools(context), b->index_owner_degree);
	const uint32_t use_cand = Glm5NextIndexCandidates(rows, local_stride);
	uint32_t projected;
	int32_t status;
	if ( w->attn_norm == 0 || w->q_a == 0 || w->q_a_norm == 0 || w->q_b == 0 || w->kv_a == 0 || w->kv_a_norm == 0 || b->kv_b_key == 0 ||
		b->kv_b_value == 0 || w->attn_output == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		LM_LAUNCH((LmBf16RmsNormKernel<G5N_THREADS>), rows, G5N_THREADS, (G5N_HIDDEN + 8u) * sizeof(float), stream, b->hc_collapsed_bf16,
			(const uint16_t *)w->attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, G5N_EPS);
	projected = b->prefill_unified == 0u && (rows <= 8u || b->row_invariant != 0u) ? 1u : 0u;
	const uint32_t fused_dsa_head = projected == 0u && (b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u)) &&
		LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->q_a) && LmIsAligned16(w->kv_a) &&
		LmIsAligned16(w->index_k) && LmIsAligned16(w->index_compress_gate) && LmIsAligned16(w->index_head) ? 1u : 0u;
	const uint32_t fused_dsa_idx = fused_dsa_head;
	if ( projected != 0u )
	{
		const LmSkinnyDenseTarget targets[4] = {
			{w->q_a, b->q_compressed_bf16, 0, G5N_QA, G5N_QA, 0u, LmScaleTensorNone()},
			{w->kv_a, b->kv_slot_bf16, 0, G5N_LATENT, G5N_LATENT, 0u, LmScaleTensorNone()},
			{w->index_k, b->index_key_bf16, 0, G5N_INDEX_DIM, G5N_INDEX_DIM, 0u, LmScaleTensorNone()},
			{w->index_compress_gate, b->index_gate_bf16, 0, G5N_INDEX_DIM, G5N_INDEX_DIM, 0u, LmScaleTensorNone()}};
		status = Glm5NextSkinnyMulti(b, targets, 4u, b->normed_bf16, rows, G5N_HIDDEN, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("glm5 mla: the fused q_a and index launch refused %u rows (%u + %u + %u + %u outputs over %u inputs); waves of up to %u "
				"rows and row-invariant waves run on it, so the four weights and the normed rows need 16-byte alignment\n", rows, G5N_QA, G5N_LATENT,
				G5N_INDEX_DIM, G5N_INDEX_DIM, G5N_HIDDEN, LM_SKINNY_ROWS_WIDE);
	}
	else if ( fused_dsa_head != 0u )
		status = Glm5NextDsaHeadProjMmaLaunch(b, rows, context > G5N_SELECTED ? 1u : 0u, stream);
	else
	{
		status = Glm5NextLinear(b, b->normed_bf16, w->q_a, b->q_compressed_bf16, rows, G5N_HIDDEN, G5N_QA, sms, stream);
		if ( status == LM_LAUNCH_OK )
			status = Glm5NextLinear(b, b->normed_bf16, w->kv_a, b->kv_slot_bf16, rows, G5N_HIDDEN, G5N_LATENT, sms, stream);
		if ( status == LM_LAUNCH_OK )
		{
			status = Glm5NextLinear(b, b->normed_bf16, w->index_k, b->index_key_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
			if ( status == LM_LAUNCH_OK )
				status = Glm5NextLinear(b, b->normed_bf16, w->index_compress_gate, b->index_gate_bf16, rows, G5N_HIDDEN, G5N_INDEX_DIM, sms, stream);
		}
	}
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( context > G5N_SELECTED && fused_dsa_idx == 0u )
	{
		if ( LmIsAligned16(w->index_head) && LmIsAligned16(b->normed_bf16) )
			status = Glm5NextIndexHeadSkipLaunch((const uint16_t *)w->index_head, b->normed_bf16, b->index_head_weight_bf16,
				b->sequence_of_row, b->context_length, b->positions, rows, G5N_SELECTED, stream);
		else
			status = Glm5NextLinear(b, b->normed_bf16, w->index_head, b->index_head_weight_bf16, rows, G5N_HIDDEN, G5N_INDEX_HEADS, sms, stream);
		if ( status != LM_LAUNCH_OK )
			return status;
	}
	if ( LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->index_gate_bf16) && LmIsAligned16(w->index_norm_weight) && LmIsAligned16(w->index_norm_bias) )
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_dsa_pre_store_256, dim3(rows, 3u), G5N_THREADS, 0u, stream, b->q_compressed_bf16,
			(const uint16_t *)w->q_a_norm, b->kv_slot_bf16, (const uint16_t *)w->kv_a_norm, b->index_key_bf16, (const uint16_t *)w->index_norm_weight,
			(const uint16_t *)w->index_norm_bias, b->index_gate_bf16, b->cache, b->index_cache, b->sequence_of_row,
			b->slots != 0 ? b->slots : b->positions, rows, kv_all, total_ctx, (uint32_t)G5N_QA, (float)G5N_EPS,
			(float)SPARK_GLM5_NEXT_MODEL_INDEX_NORM_EPSILON, (uint32_t)G5N_PAGE_SLOTS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		status = Glm5NextIndexScore(b, rows, context, sms, 1u, stream, G5N_SELECTED, 1u, use_cand == 0u ? index_send_out : (float *)0);
	}
	else
	{
		LM_LAUNCH((LmBf16RmsNormKernel<G5N_THREADS>), rows, G5N_THREADS, (G5N_QA + 8u) * sizeof(float), stream, b->q_compressed_bf16,
			(const uint16_t *)w->q_a_norm, b->q_compressed_bf16, G5N_QA, G5N_QA, G5N_EPS);
		LM_LAUNCH((LmBf16RmsNormKernel<G5N_THREADS>), rows, G5N_THREADS, (G5N_LATENT + 8u) * sizeof(float), stream, b->kv_slot_bf16,
			(const uint16_t *)w->kv_a_norm, b->kv_slot_bf16, G5N_LATENT, G5N_LATENT, G5N_EPS);
		LM_LAUNCH((LmKvShardStoreKernel<Glm5NextKv, G5N_THREADS>), rows, G5N_THREADS, 0, stream, b->cache, b->kv_slot_bf16, b->sequence_of_row,
			b->slots != 0 ? b->slots : b->positions, rows, G5N_LATENT);
		if ( kv_all != 0 && total_ctx != 0u )
			if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_copy_new_kv_256, rows, G5N_THREADS, 0u, stream, b->kv_slot_bf16,
				b->slots != 0 ? b->slots : b->positions, kv_all, rows, total_ctx) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		status = Glm5NextIndexScore(b, rows, context, sms, 1u, stream, G5N_SELECTED, 0u, use_cand == 0u ? index_send_out : (float *)0);
	}
	if ( status == LM_LAUNCH_OK )
		status = Glm5NextIndexCandidatePack(b, rows, context, stream, use_cand != 0u ? (uint2 *)index_send_out : (uint2 *)0);
	if ( status == LM_LAUNCH_OK && project_query != 0u )
		status = Glm5NextAttentionQueryProject(b, rows, sms, stream);
	return status;
}

static int32_t Glm5NextIndexSelect(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, SparkGpuStream stream,
	const float *gathered_override = 0, uint64_t peer_stride_floats = 0u, uint32_t fill_dense = 0u)
{
	const uint32_t degree = b->index_owner_degree, pools = SparkGlm5NextIndexCpPools(context);
	const uint32_t local_stride = SparkGlm5NextIndexCpLocalStride(pools, degree);
	const float *gathered = gathered_override != 0 ? gathered_override : b->index_gathered_scores;
	if ( context <= G5N_SELECTED )
		return LM_LAUNCH_OK;
	if ( Glm5NextIndexCandidates(rows, local_stride) != 0u )
	{
		const uint64_t peer_stride = peer_stride_floats != 0u ? peer_stride_floats / 2u :
			(uint64_t)SparkGlm5NextIndexCpGatherSequences(rows, 2u * Glm5NextIndexKeep()) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS / 2u;
		if ( LmIndexShardCandidateScatterLaunch<G5N_THREADS>((const uint2 *)gathered, peer_stride, degree, Glm5NextIndexKeep(), rows, pools,
			b->selection_scores, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint64_t peer_stride = peer_stride_floats != 0u ? peer_stride_floats :
			(uint64_t)SparkGlm5NextIndexCpGatherSequences(rows, local_stride) * SPARK_GLM5_NEXT_INDEX_CP_SEQUENCE_FLOATS;
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_pool_permute_256, rows, G5N_THREADS, 0u, stream, gathered, b->selection_scores, pools,
			local_stride, (uint64_t)(peer_stride * sizeof(float)), degree, b->sequence_of_row, b->context_length, b->positions,
			(uint32_t)G5N_SELECTED, (uint32_t)((b->sequence_of_row != 0 && b->context_length != 0) ? 1u : 0u),
			(uint32_t)(b->positions != 0 ? 1u : 0u)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	LmTopkExactRowsLaunch<G5N_THREADS>(b->selection_scores, rows, pools, G5N_SELECTED / G5N_KPOOL, b->selected_pools, stream,
		b->sequence_of_row, b->context_length, b->positions, G5N_SELECTED, G5N_KPOOL);
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_pool_expand_256, rows, G5N_THREADS, 0u, stream, b->selected_pools,
		b->sequence_of_row, b->context_length, b->positions, b->selected_positions, rows, (uint32_t)G5N_SELECTED, fill_dense) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLaunched();
}

static int32_t Glm5NextAttentionTail(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t context, uint32_t sms, SparkGpuStream stream)
{
	int32_t status = Glm5NextIndexSelect(b, rows, context, stream);
	if ( status == LM_LAUNCH_OK )
		status = Glm5NextAttentionQueryProject(b, rows, sms, stream);
	return status;
}

static int32_t Glm5NextAttentionPartial(const Glm5NextLayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( !(LmLatentShardAttendLaunch<Glm5NextKv, LmKvShardView, G5N_LATENT, 0u>(b->cache, b->shard_query_gathered_bf16, b->shard_query_stride, b->attn_heads, b->sequence_of_row, b->context_length, b->positions, b->selected_positions, G5N_INDEX_WIDTH, G5N_SELECTED, G5N_QK_SCALE, b->shard_partials_f32, b->shard_partial_stride, rows, stream, b->fork_positions, b->slot_offsets) == SPARK_GPU_SUCCESS) )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static int32_t Glm5NextMlaGatherPrefillLaunch(const Glm5NextLayerBuffers *b, const uint16_t *kv_all, uint32_t rows, uint32_t total_ctx,
	uint32_t sparse, uint32_t *union_positions, uint8_t *union_masks, uint32_t *union_counts, uint32_t union_capacity, SparkGpuStream stream)
{
	constexpr uint32_t ROWS_PER_BLOCK = 8u;
	constexpr uint32_t SHARED_BYTES = 79264u;
	const uint32_t blocks = (rows + ROWS_PER_BLOCK - 1u) / ROWS_PER_BLOCK;
	if ( b->attn_heads != 4u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( sparse != 0u )
	{
		LM_LAUNCH_DEPENDENT((LmPrefillSparseUnionKernel<ROWS_PER_BLOCK, G5N_INDEX_WIDTH>), blocks, LM_PREFILL_UNION_THREADS, 0, stream,
			b->selected_positions, b->positions, rows, (const uint32_t *)0, union_capacity, union_positions, union_masks, union_counts);
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_mla_gather_prefill_sparse_256, blocks, LM_PREFILL_ATTN_THREADS, SHARED_BYTES, stream,
			b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions, (float)G5N_QK_SCALE, b->attention_latent_bf16,
			rows, total_ctx, union_positions, union_masks, union_counts, union_capacity) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_mla_gather_prefill_dense_256, blocks, LM_PREFILL_ATTN_THREADS, SHARED_BYTES, stream,
			b->query_latent_bf16, kv_all, b->sequence_of_row, b->context_length, b->positions, (float)G5N_QK_SCALE, b->attention_latent_bf16,
			rows, total_ctx, (const uint32_t *)0, (const uint8_t *)0, (const uint32_t *)0, 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return Glm5NextLaunched();
}

static int32_t Glm5NextAttentionOutput(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( LmPerHeadProjectChainLaunch<G5N_THREADS, G5N_LATENT, G5N_VALUE>(b->attention_latent_bf16, (const uint16_t *)b->kv_b_value,
		b->attention_value_bf16, b->attn_heads, rows, stream, b->row_invariant, b->prefill_unified) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextLinear(b, b->attention_value_bf16, b->w->attn_output, b->attention_out_bf16, rows, b->attn_output_columns, G5N_HIDDEN, sms, stream);
}

static int32_t Glm5NextAttentionMerge(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( LmLatentShardMergeLaunch<G5N_LATENT>(b->shard_partials_received_f32, b->shard_partial_stride, b->cache.shard.degree, b->attn_heads,
		b->attention_latent_bf16, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return Glm5NextAttentionOutput(b, rows, sms, stream);
}

static int32_t Glm5NextDenseMlp(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	int32_t status;
	if ( w->post_attn_norm == 0 || w->dense_gate_up == 0 || w->dense_down == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		LM_LAUNCH((LmBf16RmsNormKernel<G5N_THREADS>), rows, G5N_THREADS, (G5N_HIDDEN + 8u) * sizeof(float), stream, b->hc_collapsed_bf16,
			(const uint16_t *)w->post_attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, G5N_EPS);
	status = Glm5NextLinear(b, b->normed_bf16, w->dense_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->dense_gate_up_rows, sms, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	LM_LAUNCH((LmClampedUpGateKernel<G5N_THREADS>), rows, G5N_THREADS, 0, stream, b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate,
		G5N_SWIGLU_LIMIT);
	return Glm5NextLinear(b, b->intermediate_bf16, w->dense_down, b->attention_out_bf16, rows, b->dense_intermediate, G5N_HIDDEN, sms, stream);
}

static int32_t Glm5NextMoeRoute(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const Glm5NextLayerWeights *w = b->w;
	const uint32_t packed_rows = rows * G5N_TOP_K;
	int32_t status;
	if ( w->post_attn_norm == 0 || w->router == 0 || w->router_correction == 0 || w->shared_gate_up == 0 || w->shared_down == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->prenormed == 0u )
		LM_LAUNCH((LmBf16RmsNormKernel<G5N_THREADS>), rows, G5N_THREADS, (G5N_HIDDEN + 8u) * sizeof(float), stream, b->hc_collapsed_bf16,
			(const uint16_t *)w->post_attn_norm, b->normed_bf16, G5N_HIDDEN, G5N_HIDDEN, G5N_EPS);
	if ( b->prefill_unified != 0u )
		status = LmStreamGemmDense<LmBf16Format>(w->router, LmScaleTensorNone(), b->normed_bf16, (uint16_t *)0, b->router_logits, rows, G5N_HIDDEN,
			G5N_EXPERTS, G5N_EXPERTS, 0u, sms, stream);
	else if ( b->row_invariant != 0u && rows > LM_SKINNY_ROWS_WIDE && LmIsAligned16(b->normed_bf16) && LmIsAligned16(w->router) )
		status = Glm5NextExactLinearLaunch(b->normed_bf16, w->router, (uint16_t *)0, b->router_logits, rows, G5N_HIDDEN, G5N_EXPERTS, 1u, stream);
	else
		status = LmDenseRows<LmBf16Format>(w->router, LmScaleTensorNone(), b->normed_bf16, (uint16_t *)0, b->router_logits, rows, G5N_HIDDEN,
			G5N_EXPERTS, b->row_invariant, sms, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	status = LmTopkRouteBuild<G5N_THREADS, G5N_EXPERTS, G5N_TOP_K, true, LM_TOPK_SCORE_SIGMOID>(b->router_logits, w->router_correction,
		(const uint16_t *)0, G5N_ROUTED_SCALE, b->route_fault, rows, packed_rows, b->route_expert, b->route_weight, b->group_row_offset,
		b->route_packed_row, b->route_source_token, b->expert_w1_rows, G5N_HIDDEN, G5N_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	return Glm5NextLaunched();
}

template<class Format>
static uint32_t Glm5NextStreamExperts(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t threshold = G5N_STREAM_EXPERT_ROWS)
{
	if constexpr ( LmStreamWeight<Format>::kSupported )
		return b->prefill_unified != 0u || (rows >= threshold && b->row_invariant == 0u) ? 1u : 0u;
	else
		return 0u;
}

#define G5N_EXPERTS_REFUSE(kernel, weight, rows, pairs, output_dimension, input_dimension) \
	LM_LAUNCH_REFUSE("glm5 experts: the %s refused %s for %u rows (%u routed pairs over %u experts, %u x %u); waves of %u rows or more that are " \
		"not row-invariant run on the grouped stream GEMM and all others on the skinny kernels, so the expert weights need 16-byte alignment, an " \
		"input that is a multiple of the codec's elements and scales that cover every expert\n", kernel, weight, rows, pairs, G5N_EXPERTS, \
		output_dimension, input_dimension, G5N_STREAM_EXPERT_ROWS)

#include "glm5_next_moe.cuh"

template<uint32_t ExpertCodec>
static int32_t Glm5NextMoeExperts(const Glm5NextLayerBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	using ExpertFormat = typename LmWeightCodec<ExpertCodec>::Format;
	static_assert((G5N_STREAM_EXPERT_ROWS - 1u) * G5N_TOP_K <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * G5N_EXPERTS,
		"every wave below the stream threshold fits the grouped skinny expert kernel, whose mean rows per expert are bounded");
	static_assert(ExpertFormat::kScaleGroup == 0u || (G5N_HIDDEN % ExpertFormat::kScaleGroup == 0u && G5N_EXPERT_INTER % ExpertFormat::kScaleGroup == 0u),
		"routed expert dimensions hold whole codec scale groups");
	static_assert(G5N_HIDDEN % LM_MOE_FINALIZE_ADD_ELEMENTS == 0u, "the expert combine reads whole 16-byte words of a row");
	const uint32_t packed_rows = rows * G5N_TOP_K;
	const uint32_t pairwise = rows == 1u ? 1u : 0u;
	LmScaleTensor scale_b;
	int32_t status;
	if ( b->expert_w1_weight == 0 || b->expert_w2_weight == 0 ||
		(LmWeightCodec<ExpertCodec>::kScaleEncoding != LM_SCALE_ENCODING_NONE && (b->expert_w1_scale == 0 || b->expert_w2_scale == 0)) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if constexpr ( ExpertCodec == SPARK_WEIGHT_CODEC_FP8_E4M3 || ExpertCodec == SPARK_WEIGHT_CODEC_BF16 )
	{
		constexpr bool is_fp8 = ExpertCodec == SPARK_WEIGHT_CODEC_FP8_E4M3;
		const bool fast_aligned = b->expert_intermediate == 128u && b->shared_intermediate == 128u &&
			LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->expert_w2_weight) &&
			LmIsAligned16(b->w->shared_gate_up) && LmIsAligned16(b->w->shared_down) && LmIsAligned16(b->normed_bf16);
		if ( b->prefill_unified == 0u && rows == 1u && fast_aligned )
		{
			const uint32_t w1_blocks = G5N_TOP_K * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
			if ( Glm5NextSkl2Launch(is_fp8 ? GLM5NEXTSKL2_g5n_moe_b1_w1_act_fp8 : GLM5NEXTSKL2_g5n_moe_b1_w1_act_bf16,
				w1_blocks, LM_SKINNY_THREADS, 0u, stream, (const uint8_t *)b->expert_w1_weight, (const float *)b->expert_w1_scale,
				(const uint16_t *)b->w->shared_gate_up, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16,
				b->expert_intermediate) != SPARK_GPU_SUCCESS ||
				Glm5NextSkl2Launch(is_fp8 ? GLM5NEXTSKL2_g5n_moe_b1_w2_finalize_fp8 : GLM5NEXTSKL2_g5n_moe_b1_w2_finalize_bf16,
				G5N_HIDDEN / (is_fp8 ? 32u : 16u), 256u, 0u, stream, (const uint8_t *)b->expert_w2_weight, (const float *)b->expert_w2_scale,
				(const uint16_t *)b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight,
				b->attention_out_bf16) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( b->prefill_unified == 0u && rows >= 2u && rows <= 4u && fast_aligned )
		{
			constexpr uint32_t w2_cols = is_fp8 ? 32u : 16u;
			if ( Glm5NextSkl2Launch(is_fp8 ? GLM5NEXTSKL2_g5n_moe_exact_w1_act_fp8 : GLM5NEXTSKL2_g5n_moe_exact_w1_act_bf16,
				dim3(b->expert_intermediate / 4u, G5N_EXPERTS), 128u, 0u, stream, (const uint8_t *)b->expert_w1_weight,
				(const float *)b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16) != SPARK_GPU_SUCCESS ||
				Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_shared_w1_act_tile_r4, dim3(b->shared_intermediate / 2u, 1u), LM_SKINNY_THREADS, 0u, stream,
				(const uint16_t *)b->w->shared_gate_up, b->normed_bf16, b->gate_up_bf16, rows) != SPARK_GPU_SUCCESS ||
				Glm5NextSkl2Launch(is_fp8 ? GLM5NEXTSKL2_g5n_moe_small_w2_finalize_fp8 : GLM5NEXTSKL2_g5n_moe_small_w2_finalize_bf16,
				dim3(G5N_HIDDEN / w2_cols, rows), 256u, 0u, stream, (const uint8_t *)b->expert_w2_weight, (const float *)b->expert_w2_scale,
				(const uint16_t *)b->w->shared_down, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight,
				b->attention_out_bf16) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( (rows > 4u || b->prefill_unified != 0u) && fast_aligned && LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->expert_out_bf16) )
		{
			if ( Glm5NextStreamExperts<ExpertFormat>(b, rows) != 0u )
				status = Glm5NextMoeMmaW1ActLaunch<ExpertCodec>(b, packed_rows, sms, stream);
			else if constexpr ( is_fp8 )
			{
				if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_moe_exact_w1_act_fp8, dim3(b->expert_intermediate / 4u, G5N_EXPERTS), 128u, 0u, stream,
					(const uint8_t *)b->expert_w1_weight, (const float *)b->expert_w1_scale, b->normed_bf16,
					b->group_row_offset, b->route_source_token, b->intermediate_bf16) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				status = LM_LAUNCH_OK;
			}
			else
			{
				status = LmSkinnyGroupedExperts<LmBf16Format>(b->expert_w1_weight, LmScaleTensorNone(), b->normed_bf16, b->gate_up_bf16,
					b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 0u, G5N_HIDDEN, b->expert_w1_rows, stream, b->row_invariant);
				if ( status == LM_LAUNCH_OK )
				{
					if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_clamped_up_gate_packed128_256, (packed_rows + 15u) / 16u, 256u, 0u, stream,
						b->gate_up_bf16, b->intermediate_bf16, packed_rows) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
					status = LM_LAUNCH_OK;
				}
			}
			if ( status != LM_LAUNCH_OK )
				return status;
			if ( b->prefill_unified != 0u && rows >= 512u && b->gate_up_bf16 != 0 && LmIsAligned16(b->gate_up_bf16) )
			{
				status = Glm5NextSharedMmaW1ActLaunch(b, rows, sms, stream, b->gate_up_bf16);
				if ( status != LM_LAUNCH_OK )
					return status;
				return Glm5NextMoeMmaW2SharedSlicedLaunch<ExpertCodec, 2u>(b, rows, packed_rows, sms, stream);
			}
			if ( Glm5NextStreamExperts<ExpertFormat>(b, rows, G5N_STREAM_EXPERT_W2_ROWS) != 0u )
				status = Glm5NextMoeMmaW2K128Launch<ExpertCodec>(b, packed_rows, sms, stream);
			else if ( rows <= 12u )
			{
				scale_b = LmWeightCodecScaleTensor<ExpertCodec>(b->expert_w2_scale, G5N_EXPERTS, G5N_HIDDEN, b->expert_intermediate);
				status = LmSkinnyGroupedExperts<ExpertFormat>(b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16,
					b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 1u, b->expert_intermediate, G5N_HIDDEN, stream,
					b->row_invariant);
			}
			else
			{
				constexpr uint32_t w2_cols = (is_fp8 ? 32u : 16u) * 2u;
				if ( Glm5NextSkl2Launch(is_fp8 ? GLM5NEXTSKL2_g5n_moe_exact_w2_fp8 : GLM5NEXTSKL2_g5n_moe_exact_w2_bf16,
					dim3(G5N_HIDDEN / w2_cols, G5N_EXPERTS), 256u, 0u, stream, (const uint8_t *)b->expert_w2_weight,
					(const float *)b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				status = LM_LAUNCH_OK;
			}
			if ( status != LM_LAUNCH_OK )
				return status;
			if ( b->prefill_unified == 0u && (rows <= 16u || b->row_invariant != 0u) )
			{
				if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_shared_w1_act_tile_r8, dim3(b->shared_intermediate / 2u, (rows + 7u) / 8u),
					LM_SKINNY_THREADS, 0u, stream, (const uint16_t *)b->w->shared_gate_up, b->normed_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS ||
					Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_shared_down_finalize_exact_r8, dim3(G5N_HIDDEN / 16u, (rows + 7u) / 8u), 256u, 0u, stream,
					(const uint16_t *)b->w->shared_down, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight,
					b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
				return LM_LAUNCH_OK;
			}
			if ( b->prefill_unified != 0u || (b->row_invariant == 0u && rows >= 32u) )
			{
				status = Glm5NextSharedMmaW1ActLaunch(b, rows, sms, stream);
				if ( status != LM_LAUNCH_OK )
					return status;
				return Glm5NextSharedDownFinalizeAddLaunch(b, rows, sms, stream);
			}
			status = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->shared_gate_up_rows, sms, stream);
			if ( status != LM_LAUNCH_OK )
				return status;
			if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_clamped_up_gate_packed128_256, (rows + 15u) / 16u, 256u, 0u, stream,
				b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			status = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, G5N_HIDDEN, sms, stream);
			if ( status != LM_LAUNCH_OK )
				return status;
			if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_moe_finalize_add_256, dim3((G5N_HIDDEN / 8u + 255u) / 256u, rows), 256u, 0u, stream,
				b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
	}
	scale_b = LmWeightCodecScaleTensor<ExpertCodec>(b->expert_w1_scale, G5N_EXPERTS, b->expert_w1_rows, G5N_HIDDEN);
	if ( Glm5NextStreamExperts<ExpertFormat>(b, rows) != 0u )
	{
		status = LmStreamGemmGrouped<ExpertFormat>(b->expert_w1_weight, scale_b, b->normed_bf16, b->gate_up_bf16, b->group_row_offset,
			b->route_source_token, G5N_EXPERTS, packed_rows, G5N_HIDDEN, b->expert_w1_rows, sms, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			G5N_EXPERTS_REFUSE("grouped stream GEMM", "w1", rows, packed_rows, b->expert_w1_rows, G5N_HIDDEN);
	}
	else
	{
		if ( pairwise != 0u )
			status = LmSkinnyExperts<ExpertFormat>(b->expert_w1_weight, scale_b, b->normed_bf16, b->gate_up_bf16, b->route_expert,
				b->route_packed_row, packed_rows, G5N_TOP_K, 0u, G5N_HIDDEN, b->expert_w1_rows, stream);
		else
			status = LmSkinnyGroupedExperts<ExpertFormat>(b->expert_w1_weight, scale_b, b->normed_bf16, b->gate_up_bf16, b->group_row_offset,
				b->route_source_token, G5N_EXPERTS, packed_rows, 0u, G5N_HIDDEN, b->expert_w1_rows, stream, b->row_invariant);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			G5N_EXPERTS_REFUSE(pairwise != 0u ? "per-pair skinny kernel" : "grouped skinny kernel", "w1", rows, packed_rows, b->expert_w1_rows,
				G5N_HIDDEN);
	}
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( b->expert_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_clamped_up_gate_packed128_256, (packed_rows + 15u) / 16u, 256u, 0u, stream,
			b->gate_up_bf16, b->intermediate_bf16, packed_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		LM_LAUNCH((LmClampedUpGateKernel<G5N_THREADS>), packed_rows, G5N_THREADS, 0, stream, b->gate_up_bf16, b->intermediate_bf16,
			b->expert_intermediate, G5N_SWIGLU_LIMIT);
	scale_b = LmWeightCodecScaleTensor<ExpertCodec>(b->expert_w2_scale, G5N_EXPERTS, G5N_HIDDEN, b->expert_intermediate);
	if ( Glm5NextStreamExperts<ExpertFormat>(b, rows, G5N_STREAM_EXPERT_W2_ROWS) != 0u )
	{
		status = LmStreamGemmGrouped<ExpertFormat>(b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16,
			b->group_row_offset, 0, G5N_EXPERTS, packed_rows, b->expert_intermediate, G5N_HIDDEN, sms, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			G5N_EXPERTS_REFUSE("grouped stream GEMM", "w2", rows, packed_rows, G5N_HIDDEN, b->expert_intermediate);
	}
	else
	{
		if ( pairwise != 0u )
			status = LmSkinnyExperts<ExpertFormat>(b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16, b->route_expert,
				b->route_packed_row, packed_rows, G5N_TOP_K, 1u, b->expert_intermediate, G5N_HIDDEN, stream);
		else
			status = LmSkinnyGroupedExperts<ExpertFormat>(b->expert_w2_weight, scale_b, b->intermediate_bf16, b->expert_out_bf16,
				b->group_row_offset, b->route_source_token, G5N_EXPERTS, packed_rows, 1u, b->expert_intermediate, G5N_HIDDEN, stream, b->row_invariant);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			G5N_EXPERTS_REFUSE(pairwise != 0u ? "per-pair skinny kernel" : "grouped skinny kernel", "w2", rows, packed_rows, G5N_HIDDEN,
				b->expert_intermediate);
	}
	if ( status != LM_LAUNCH_OK )
		return status;
	status = Glm5NextLinear(b, b->normed_bf16, b->w->shared_gate_up, b->gate_up_bf16, rows, G5N_HIDDEN, b->shared_gate_up_rows, sms, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( b->shared_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_clamped_up_gate_packed128_256, (rows + 15u) / 16u, 256u, 0u, stream,
			b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		LM_LAUNCH((LmClampedUpGateKernel<G5N_THREADS>), rows, G5N_THREADS, 0, stream, b->gate_up_bf16, b->intermediate_bf16, b->shared_intermediate,
			G5N_SWIGLU_LIMIT);
	status = Glm5NextLinear(b, b->intermediate_bf16, b->w->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, G5N_HIDDEN, sms, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( Glm5NextSkl2Launch(GLM5NEXTSKL2_g5n_moe_finalize_add_256, dim3((G5N_HIDDEN / 8u + 255u) / 256u, rows), 256u, 0u, stream,
		b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->attention_out_bf16, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

#include "glm5_next_stage_model.cuh"
