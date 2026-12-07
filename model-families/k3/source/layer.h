#pragma once
#define SPARKPIPE_K3_LAYER_H 1

#include <math.h>
#include <assert.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "runtime/gemm.h"
#include "runtime/launch.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/route.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/cell_mma.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/attn.h"
#include "inference/kernels/linear_attn.h"
#include "inference/kernels/head.h"
#include "sparkpipe/spark_head_screen.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/gqa_shard.h"
#include "model-families/k3/source/config.h"
#include "model-families/k3/source/generated_config.h"
#include "sparkpipe/spark_gpu.h"
#if defined(LM_GPU_LAUNCH_ACTIVE)
#include "inference/kernels/attn_prefill.h"
#include "model-families/k3/source/k3_fast.h"
#endif
#include "model-families/k3/source/launch_shape.h"

#define K3_LAYER_ASSERT static_assert

typedef struct K3IndexCandidate { uint32_t x; uint32_t y; } K3IndexCandidate;

#define K3_GLOBAL_KV_SLOT_BYTES ((K3_KV_LORA_RANK + K3_QK_UNROTATED_DIM) * 2u)
#define K3_GLOBAL_KV_PAGE_SLOTS K3_KV_PAGE_SLOTS
#define K3_GLOBAL_KV_PAGE_BYTES (K3_GLOBAL_KV_SLOT_BYTES * K3_GLOBAL_KV_PAGE_SLOTS)
#define K3_INDEX_KV_SLOT_BYTES (K3_INDEX_DIM * 2u)
#define K3_INDEX_KV_PAGE_SLOTS K3_KV_PAGE_SLOTS
#define K3_INDEX_KV_PAGE_BYTES (K3_INDEX_KV_SLOT_BYTES * K3_INDEX_KV_PAGE_SLOTS)

#define K3_KDA_QK_DIM (K3_KDA_HEADS * K3_KDA_KEY_DIM)
#define K3_KDA_V_DIM (K3_KDA_HEADS * K3_KDA_VALUE_DIM)
#define K3_KDA_QKVB_K_OFFSET K3_KDA_QK_DIM
#define K3_KDA_QKVB_V_OFFSET (2u * K3_KDA_QK_DIM)
#define K3_KDA_QKVB_BETA_OFFSET (2u * K3_KDA_QK_DIM + K3_KDA_V_DIM)
#define K3_KDA_GATE_DOWN_OFFSET K3_KDA_KEY_DIM
#define K3_KDA_DELTA_COLUMNS 32u

#define K3_MLA_Q_DIM (K3_MLA_HEADS * (K3_KV_LORA_RANK + K3_QK_UNROTATED_DIM))
#define K3_MLA_KV_A_DIM (K3_KV_LORA_RANK + K3_QK_UNROTATED_DIM)
#define K3_MLA_KV_B_DIM (K3_MLA_HEADS * (K3_QK_NOPE_DIM + K3_V_HEAD_DIM))
#define K3_MLA_LATENT_OUT_DIM (K3_MLA_HEADS * K3_KV_LORA_RANK)
#define K3_MLA_OUT_DIM (K3_MLA_HEADS * K3_V_HEAD_DIM)
#define K3_SHARED_INTERMEDIATE (K3_EXPERT_INTERMEDIATE * K3_SHARED_EXPERTS)
#define K3_STREAM_INPUT_MULTIPLE 8u
#define K3_TILED_INPUT_MULTIPLE 32u
#define K3_PREFILL_6HEAD_SHARED_BYTES 100736u
#define K3_MHA_QK (K3_QK_NOPE_DIM + K3_QK_UNROTATED_DIM)
#define K3_MHA_KEY_ELEMENTS ((uint64_t)K3_MLA_HEADS * (K3_MHA_QK + K3_V_HEAD_DIM))
#define K3_MHA_KV_SLOT_BYTES (K3_MLA_HEADS * (K3_MHA_QK + K3_V_HEAD_DIM) * 2u)
#define K3_MHA_KV_PAGE_BYTES (K3_MHA_KV_SLOT_BYTES * K3_GLOBAL_KV_PAGE_SLOTS)
#define K3_MHA_PARTIAL_UNIT_FLOATS ((uint64_t)K3_HIDDEN * sizeof(uint16_t) / sizeof(float))

K3_LAYER_ASSERT(K3_KDA_QK_L2NORM == 1u && K3_KDA_A_LOG_SOURCE_HEADS == 128u && K3_KDA_HEADS == 96u, "kda kernel contract");
K3_LAYER_ASSERT(K3_KDA_QKVB_BETA_OFFSET + K3_KDA_HEADS == K3_KDA_QKVB_FUSED_ROWS &&
	K3_KDA_GATE_DOWN_OFFSET + K3_KDA_KEY_DIM == K3_KDA_DECAY_GATE_DOWN_FUSED_ROWS, "fused kda offsets");
K3_LAYER_ASSERT(K3_KDA_HEADS == K3_MLA_HEADS && K3_LAYERS % 4u == 1u &&
	K3_HIDDEN % 256u == 0u && K3_KDA_KEY_DIM % 128u == 0u && K3_KDA_V_DIM % 256u == 0u &&
	K3_Q_LORA_RANK % 256u == 0u && K3_MLA_OUT_DIM % 256u == 0u && K3_ROUTED_EXPERT_HIDDEN % 256u == 0u &&
	K3_EXPERT_INTERMEDIATE % 256u == 0u && K3_SHARED_INTERMEDIATE % 256u == 0u && K3_DENSE_INTERMEDIATE % 256u == 0u,
	"k3 projection dimensions");
K3_LAYER_ASSERT(sizeof(LmKvShardView) == 56u && alignof(LmKvShardView) == 8u, "LmKvShardView layout matches skl2 blob[56, 8]");

typedef struct K3LayerBuffers
{
	const void *attn_norm_weight, *mlp_norm_weight;
	const void *kda_qkv_beta_weight, *kda_decay_down_weight;
	const float *kda_q_conv_weight, *kda_k_conv_weight, *kda_v_conv_weight;
	const void *kda_decay_up_weight;
	const float *kda_decay_bias, *kda_head_log_scale;
	const void *kda_gate_weight;
	const float *kda_out_norm_weight;
	const void *kda_out_weight, *kda_out_scale;
	const void *mla_q_down_weight, *mla_q_down_scale, *mla_q_norm_weight, *mla_q_up_weight, *mla_q_up_scale;
	const void *mla_kv_a_weight, *mla_kv_a_scale, *mla_kv_a_norm_weight, *mla_kv_b_value_weight;
	const void *mla_q_b_weight, *mla_kv_b_key_full_weight, *mla_kv_b_value_full_weight, *mla_kv_b_scale;
	const void *mla_gate_weight, *mla_out_weight, *mla_out_scale;
	const void *mla_index_query_weight, *mla_index_key_weight, *mla_index_head_weight, *mla_index_norm_weight, *mla_index_norm_bias;
	const void *router_weight;
	const float *router_bias;
	float *router_logits;
	const void *routed_down_weight, *routed_down_scale, *routed_up_weight, *routed_up_scale, *routed_norm_weight;
	const void *expert_w1_weight, *expert_w2_weight;
	uint32_t expert_interleave, expert_tile_k;
	const void *shared_w1_weight, *shared_w1_scale, *shared_w2_weight, *shared_w2_scale;
	const void *dense_gate_up_weight, *dense_gate_up_scale, *dense_down_weight, *dense_down_scale;
	uint16_t *hidden_bf16, *normed_bf16, *fused_qkvb_bf16, *query_bf16, *key_bf16, *value_bf16, *gate_bf16;
	uint16_t *decay_logit_bf16, *latent_bf16, *kv_slot_bf16, *attention_out_bf16, *shared_out_bf16;
	uint16_t *latent_full_bf16, *shared_mid_bf16, *attnres_bank_bf16, *attnres_partial_bf16;
	float *attnres_score_f32;
	const void *attnres_attn_weight, *attnres_mlp_weight, *attnres_out_weight, *attnres_next_weight;
	uint16_t *kda_beta_logit;
	float *kda_write_gate_out;
	uint16_t *gate_up_bf16, *intermediate_bf16;
	const uint32_t *sequence_row_begin, *sequence_row_indices;
	uint16_t *replay_conv_q, *replay_conv_k, *replay_conv_v;
	float *replay_retention;
	float *replay_write_gate;
	uint32_t tp_sharded, tp_rank, kda_qkvb_rows, kda_gate_rows, kda_decay_up_rows, kda_out_input;
	uint32_t mla_q_up_rows, mla_kv_b_value_rows, mla_gate_rows, mla_out_input, routed_down_rows, routed_up_input;
	uint32_t expert_w1_output, expert_w2_input, shared_w1_rows, shared_w2_input, dense_gate_up_rows, dense_down_input;
	uint32_t kda_heads_rank, mla_heads_rank;
#define K3_RANK_DIM(b, field, constant) ((b)->field != 0u ? (b)->field : (constant))
	uint8_t *kda_state_pool;
	uint32_t kda_state_bf16;
	uint16_t *kda_q_window, *kda_k_window, *kda_v_window;
	const uint32_t *kda_state_index;
	float *kda_retention;
	LmKvView cache;
	SparkKvShard kv_shard;
	LmKvShardView cache_shard;
	LmKvView index_cache;
	LmKvShardView index_shard;
	uint16_t *index_query_bf16, *index_key_bf16, *index_head_bf16;
	float *index_scores;
	uint64_t index_score_floats;
	uint32_t index_score_stride;
	K3IndexCandidate *index_send, *index_received;
	uint32_t *index_bitmaps;
	uint32_t index_bitmap_words;
	uint32_t *index_selected, *index_selected_own;
	LmFrameError *index_error;
	uint32_t index_chunk_rows, index_chunk, index_keep, index_active;
	uint16_t *shard_query_gathered_bf16;
	float *shard_partials_f32, *shard_partials_received_f32;
	uint64_t shard_received_floats, shard_query_rank_stride, shard_partial_rank_stride;
	uint32_t *shard_split_done;
	uint32_t shard_split_done_count, shard_gather, shard_gather_most_keys;
	const uint32_t *shard_gather_list, *shard_gather_offset, *shard_gather_context;
	uint8_t *shard_gather_send;
	const uint8_t *shard_gather_keys;
	uint64_t shard_gather_stride;
	uint32_t shard_gather_windows, shard_gather_window_keys, shard_gather_window;
	uint64_t shard_gather_buffer_bytes;
	float *shard_gather_running;
	uint8_t *shard_gather_values;
	uint64_t shard_gather_values_bytes;
	uint32_t shard_gather_expanded, shard_gather_passes, shard_gather_value_keys, shard_gather_history;
	uint32_t shard_gather_prefetched, shard_gather_prior_ctx, shard_gather_total_ctx, shard_gather_direct, shard_mha;
	uint8_t *shard_mha_keys;
	uint64_t shard_mha_keys_bytes;
	uint16_t *shard_mha_query_bf16;
	uint32_t row_invariant, prefill_wave;
	const uint32_t *sequence_of_row, *context_length, *positions, *slots, *fork_positions, *slot_offsets;
	const uint32_t *parent_rows, *state_loads, *state_saves;
	float *kda_snapshots;
	const uint32_t *dense_row_offset;
	uint32_t *dense_tile_prefix, *route_expert, *route_fault, *route_packed_row, *route_source_token;
	float *route_weight;
	uint32_t *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
	float *head_candidate_score;
	uint32_t *head_candidate_token, *output_token;
	float *output_score;
	uint32_t normed_ready, defer_partial_add;
	const uint16_t *pending_partial_add;
	uint32_t fuse_shared_out;
} K3LayerBuffers;

#define K3_EXPERT_CELLS(b) ((b)->expert_w1_output != 0u && (b)->expert_w1_output < K3_EXPERT_INTERMEDIATE * 2u)
#define K3_ROUTER_SLICE(b, rows) ((float *)((b)->latent_bf16 + (uint64_t)(rows) * K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN)))
#define K3_EXPERT_CELL_REFUSE(name, rows, pairs, outputs, inputs) \
	LM_LAUNCH_REFUSE("k3 experts: the cell kernel refused " name " for %u rows (%u routed pairs, %u x %u); a pack interleaved in %u-deep tiles runs its " \
		"experts on it when the input is a multiple of %u and the output of %u, so the weights and activation need 16-byte alignment and the route " \
		"tables must be bound\n", (rows), (pairs), (outputs), (inputs), LM_SKINNY_CELL_TILE_K, LM_SKINNY_CELL_TILE_K, LM_SKINNY_CELL_NEURONS)

static inline int32_t K3RmsNorm(const uint16_t *src, const void *w, uint16_t *dst, uint32_t rows, uint32_t dim, uint32_t stride, double eps, SparkGpuStream stream)
{
	return NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream,
		src, (const uint16_t *)0, w, (uint16_t *)0, dst, dim, stride, (float)eps) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3EnsureNormed(const K3LayerBuffers *b, const void *norm_w, uint32_t rows, SparkGpuStream stream)
{
	if ( b->normed_ready != 0u ) return LM_LAUNCH_OK;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, norm_w, (uint64_t)K3_HIDDEN * sizeof(uint16_t));
#endif
	return K3RmsNorm(b->hidden_bf16, norm_w, b->normed_bf16, rows, K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, stream);
}

static inline void K3SkinnyTargetSet(LmSkinnyDenseTarget *t, const void *w, uint16_t *bf16, float *f32, uint32_t dim, uint32_t stride, uint32_t col_off)
{
	memset(t, 0, sizeof(*t));
	t->weight = w; t->output_bf16 = bf16; t->output_f32 = f32;
	t->output_dimension = dim; t->output_row_stride = stride; t->output_column_offset = col_off;
	t->scale = LmScaleTensorNone();
}

static inline uint32_t K3CanFuseRoutedUpShared(const K3LayerBuffers *b, uint32_t rows)
{
#if defined(LM_GPU_LAUNCH_ACTIVE)
	const uint32_t in_dim = K3_RANK_DIM(b, routed_up_input, K3_ROUTED_EXPERT_HIDDEN);
	return b->fuse_shared_out != 0u && b->expert_w1_output != 0u && b->expert_w1_output < K3_EXPERT_INTERMEDIATE * 2u &&
		b->tp_sharded != 0u && b->routed_up_scale == 0 && b->shared_out_bf16 != 0 && (rows > 64u || b->prefill_wave != 0u) && b->row_invariant == 0u &&
		(in_dim % 32u) == 0u && LmIsAligned16(b->latent_bf16) && LmIsAligned16(b->routed_up_weight) &&
		LmIsAligned16(b->shared_out_bf16) && LmIsAligned16(b->hidden_bf16) ? 1u : 0u;
#else
	(void)b; (void)rows; return 0u;
#endif
}

static inline uint32_t K3ExpertCellKernel(const K3LayerBuffers *b, uint32_t in_dim, uint32_t out_dim)
{
	return b->expert_interleave != 0u && LmSkinnyCellShapeFits(in_dim, out_dim, b->expert_tile_k) != 0u ? 1u : 0u;
}

static inline int32_t K3SkinnyRows(const void *weight, const uint16_t *source, uint16_t *dst_bf16, float *dst_f32,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t split, SparkGpuStream stream)
{
	return (split != 0u ? LmSkinnyDenseSplitC : LmSkinnyDenseC)(LM_FMT_BF16, weight, source, dst_bf16, dst_f32, rows, in_dim, out_dim, 0u, 0u, stream, 1u);
}

#if defined(LM_GPU_LAUNCH_ACTIVE)
typedef struct K3ExactSplitTarget
{
	const uint8_t *weight;
	uint16_t *out_bf16;
	float *out_f32;
	uint32_t out_dim, out_stride, col_offset, first_task;
} K3ExactSplitTarget;

typedef struct K3ExactSplitArgs
{
	K3ExactSplitTarget t[2];
	const uint16_t *activation;
	uint32_t rows, input_dim, count, pad[7];
} K3ExactSplitArgs;

K3_LAYER_ASSERT(sizeof(K3ExactSplitTarget) == 40u && sizeof(K3ExactSplitArgs) == 128u &&
	offsetof(K3ExactSplitArgs, activation) == 80u && offsetof(K3ExactSplitArgs, rows) == 88u &&
	offsetof(K3ExactSplitArgs, input_dim) == 92u && offsetof(K3ExactSplitArgs, count) == 96u,
	"K3ExactSplitArgs layout matches skl2 blob[128, 8]");

static inline int32_t K3ExactSplitMultiLaunch(const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *activation,
	uint32_t rows, uint32_t input_dimension, SparkGpuStream stream)
{
	K3ExactSplitArgs args;
	uint32_t total_tasks = 0u;
	memset(&args, 0, sizeof(args));
	if ( targets == 0 || activation == 0 || count == 0u || count > 2u || rows == 0u ||
		(input_dimension & 7u) != 0u || input_dimension / 8u < LM_SKINNY_SPLIT_WARPS * 32u || !LmIsAligned16(activation) )
		return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, activation, rows, input_dimension, stream, 1u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
	args.activation = activation; args.rows = rows; args.input_dim = input_dimension; args.count = count;
	for ( uint32_t p = 0u; p < count; ++p )
	{
		if ( targets[p].weight == 0 || !LmIsAligned16(targets[p].weight) || targets[p].output_dimension == 0u ||
			(targets[p].output_bf16 == 0 && targets[p].output_f32 == 0) )
			return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, activation, rows, input_dimension, stream, 1u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		args.t[p].weight = (const uint8_t *)targets[p].weight; args.t[p].out_bf16 = targets[p].output_bf16;
		args.t[p].out_f32 = targets[p].output_f32; args.t[p].out_dim = targets[p].output_dimension;
		args.t[p].out_stride = targets[p].output_row_stride != 0u ? targets[p].output_row_stride : targets[p].output_dimension;
		args.t[p].col_offset = targets[p].output_column_offset; args.t[p].first_task = total_tasks;
		total_tasks += (targets[p].output_dimension + 3u) / 4u;
		LmWeightPrefetchNote(stream, args.t[p].weight, (uint64_t)args.t[p].out_dim * input_dimension * sizeof(uint16_t));
	}
	return K3Skl2_k3_exact_split_8x4_256(total_tasks, (rows + 7u) / 8u, 1u, 0u, 1u, stream, &args) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3SplitKOne(const void *w, uint16_t *out, uint32_t n, const uint16_t *act, float *scratch,
	uint32_t rows, uint32_t k, uint32_t split_k, uint16_t *situ_out, SparkGpuStream stream)
{
	K3SplitKTarget st[1];
	memset(st, 0, sizeof(st));
	st[0].weight = (const uint8_t *)w; st[0].out_bf16 = out; st[0].n = n; st[0].stride = n;
	return K3SplitKMmaLaunch(st, 1u, act, scratch, rows, k, split_k, situ_out, stream);
}

#define K3_ROW_DISPATCH_4(rows, f1, f4, f8, f12, ...) \
	((rows) == 1u ? f1(__VA_ARGS__) : (rows) <= 4u ? f4(__VA_ARGS__) : (rows) <= 8u ? f8(__VA_ARGS__) : f12(__VA_ARGS__))
#endif

static inline uint32_t K3ProjectStreams(uint32_t in_dim, const uint16_t *acc) { return acc == 0 && in_dim % K3_STREAM_INPUT_MULTIPLE == 0u ? 1u : 0u; }

static inline int32_t K3ProjectAcc(const K3LayerBuffers *b, const uint16_t *source, const void *weight, const void *weight_scale,
	uint16_t *destination, uint16_t *accumulate, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	LmGemmArguments gemm;
	int32_t status;
	if ( weight_scale != 0 )
		LM_LAUNCH_REFUSE("k3 projection: a %u x %u projection came with a weight scale; K3 projections are unquantised and experts go weight-only\n",
			output_dimension, input_dimension);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( accumulate == 0 && b->prefill_wave == 0u && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && b->row_invariant == 0u &&
		output_dimension >= 2048u && (output_dimension & 1u) == 0u && (input_dimension & 7u) == 0u &&
		LmIsAligned16(source) && LmIsAligned16(weight) && LmIsAligned16(destination) )
		return K3WideMmaLaunch(weight, source, destination, rows, input_dimension, output_dimension, stream);
#endif
	if ( accumulate == 0 && ((rows <= LM_SKINNY_ROWS_WIDE && b->prefill_wave == 0u) || b->row_invariant != 0u) )
	{
		status = K3SkinnyRows(weight, source, destination, (float *)0, rows, input_dimension, output_dimension, 0u, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
		LM_LAUNCH_REFUSE("k3 projection: the skinny kernel refused %u rows of a %u x %u projection; waves of up to %u rows and row-invariant waves "
			"run on it, so the weight and activation need 16-byte alignment and an input that is a multiple of 8\n",
			rows, output_dimension, input_dimension, LM_SKINNY_ROWS_WIDE);
	}
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, weight, (uint64_t)output_dimension * input_dimension * sizeof(uint16_t));
#endif
	if ( K3ProjectStreams(input_dimension, accumulate) != 0u )
	{
		status = LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, (float *)0, rows, input_dimension, output_dimension, 0u, 0u, multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
		LM_LAUNCH_REFUSE("k3 projection: the stream GEMM refused %u rows of a %u x %u projection; prefill waves with an input that is a multiple "
			"of %u run on it, so the output must be even and the operands 16-byte aligned\n", rows, output_dimension, input_dimension, K3_STREAM_INPUT_MULTIPLE);
	}
	memset(&gemm, 0, sizeof(gemm));
	gemm.scale_a = LmScaleTensorNone(); gemm.scale_b = LmScaleTensorNone();
	gemm.group_row_offset = b->dense_row_offset; gemm.group_tile_prefix = b->dense_tile_prefix;
	gemm.output_bf16 = destination; gemm.accumulate_bf16 = accumulate;
	const uint32_t tk = LmGemmSelectTileK(64u, input_dimension);
	status = (tk != 64u && tk != 32u) ? LM_LAUNCH_ERR_SHAPE :
		LmGemmLaunchAsymmetricC(LM_FMT_BF16, LM_FMT_BF16, K3_LAYER_TILE_N, tk, K3_LAYER_STAGES, 0u, SPARK_ACTIVATION_CODEC_NONE, 0u,
			&gemm, source, weight, rows, rows, 1u, 1u, input_dimension, output_dimension, multiprocessors, 0u, stream);
	if ( status == LM_LAUNCH_ERR_SHAPE || status == LM_LAUNCH_ERR_TILE )
		LM_LAUNCH_REFUSE("k3 projection: the tiled GEMM refused %u rows of a %u x %u projection; accumulating prefill waves run on it, so the input "
			"must be a multiple of %u\n", rows, output_dimension, input_dimension, K3_TILED_INPUT_MULTIPLE);
	return status;
}

static inline int32_t K3ProjectC(const K3LayerBuffers *b, const uint16_t *src, const void *w, const void *ws, uint16_t *dst,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream stream)
{
	return K3ProjectAcc(b, src, w, ws, dst, (uint16_t *)0, rows, in_dim, out_dim, mps, stream);
}

static inline uint32_t K3VecGrid3(uint32_t dim, const void *a, const void *b, const void *c)
{
	if ( (dim & 7u) == 0u && ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & 15u) == 0u) )
		return LmVecBlocksC(dim, K3_LAYER_THREADS);
	return (dim + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS;
}

static inline uint32_t K3VecGrid2(uint32_t dim, const void *a, const void *b) { return K3VecGrid3(dim, a, b, 0); }

static inline int32_t K3AttnResRows(const K3LayerBuffers *b, const void *score_weight, uint32_t sources, uint32_t rows,
	uint32_t first, uint32_t count, uint16_t *output, SparkGpuStream stream)
{
	const uint64_t offset = (uint64_t)first * K3_HIDDEN;
	if ( sources > K3_ATTNRES_MAX_SOURCES ) sources = K3_ATTNRES_MAX_SOURCES;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_attnres_score_add_256(count, sources, 1u, 0u, 1u, stream, b->attnres_bank_bf16 + offset,
			b->attnres_partial_bf16 + offset, (const uint16_t *)0, score_weight,
			b->attnres_score_f32 + (uint64_t)first * K3_ATTNRES_MAX_SOURCES, sources, rows, K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
		K3Skl2_k3_attnres_mix_norm_256(count, 1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16 + offset,
			b->attnres_partial_bf16 + offset, b->attnres_score_f32 + (uint64_t)first * K3_ATTNRES_MAX_SOURCES,
			(const uint16_t *)0, output, (uint16_t *)0, sources, rows, K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
#else
	(void)b; (void)score_weight; (void)rows; (void)first; (void)count; (void)output; (void)stream; (void)offset;
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3AttnRes(const K3LayerBuffers *b, const void *score_weight, uint32_t sources, uint32_t rows, SparkGpuStream stream)
{
	if ( sources > K3_ATTNRES_MAX_SOURCES ) sources = K3_ATTNRES_MAX_SOURCES;
	if ( b->attnres_score_f32 != 0 ) return K3AttnResRows(b, score_weight, sources, rows, 0u, rows, b->hidden_bf16, stream);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	const uint32_t blocks = rows < K3_ATTNRES_PERSISTENT_BLOCKS ? rows : K3_ATTNRES_PERSISTENT_BLOCKS;
	return K3Skl2_k3_partial_add_attnres_norm_256(blocks, 1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16, b->attnres_partial_bf16,
		(const uint16_t *)0, score_weight, (const uint16_t *)0, b->hidden_bf16, (uint16_t *)0, sources, rows, K3_HIDDEN, (float)K3_RMS_EPSILON) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
#else
	(void)score_weight; (void)rows; (void)stream; return LM_LAUNCH_OK;
#endif
}

static inline int32_t K3AttnResWithNorm(K3LayerBuffers *b, const void *score_weight, const void *norm_weight, uint32_t sources, uint32_t rows, SparkGpuStream stream)
{
	const uint16_t *addend = b->pending_partial_add;
	b->pending_partial_add = 0; b->normed_ready = 0u;
	if ( sources > K3_ATTNRES_MAX_SOURCES ) sources = K3_ATTNRES_MAX_SOURCES;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3_LAYER_THREADS == 256u && LmIsAligned16(b->attnres_bank_bf16) && LmIsAligned16(b->attnres_partial_bf16) &&
		LmIsAligned16(score_weight) && LmIsAligned16(b->hidden_bf16) && (addend == 0 || LmIsAligned16(addend)) &&
		(norm_weight == 0 || (LmIsAligned16(norm_weight) && LmIsAligned16(b->normed_bf16))) )
	{
		const uint16_t *nw = (const uint16_t *)norm_weight;
		if ( nw != 0 ) LmWeightPrefetchNote(stream, nw, (uint64_t)K3_HIDDEN * sizeof(uint16_t));
		if ( b->prefill_wave == 0u && rows <= 64u && b->attnres_score_f32 != 0 )
		{
			if ( K3Skl2_k3_attnres_score_add_256(rows, sources, 1u, 0u, 1u, stream, b->attnres_bank_bf16, b->attnres_partial_bf16, addend,
					score_weight, b->attnres_score_f32, sources, rows, K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
				K3Skl2_k3_attnres_mix_norm_256(rows, 1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16, b->attnres_partial_bf16, b->attnres_score_f32,
					nw, b->hidden_bf16, b->normed_bf16, sources, rows, K3_HIDDEN, K3_ATTNRES_MAX_SOURCES, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		}
		else if ( K3Skl2_k3_partial_add_attnres_norm_256(rows < K3_ATTNRES_PERSISTENT_BLOCKS ? rows : K3_ATTNRES_PERSISTENT_BLOCKS,
				1u, 1u, 0u, 1u, stream, b->attnres_bank_bf16, b->attnres_partial_bf16, addend, score_weight, nw,
				b->hidden_bf16, b->normed_bf16, sources, rows, K3_HIDDEN, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		b->normed_ready = nw != 0 ? 1u : 0u;
		return LM_LAUNCH_OK;
	}
#endif
	if ( addend != 0 && NormSkl2_lm_add_rows_pdl_bf16x8(K3VecGrid2(K3_HIDDEN, b->attnres_partial_bf16, addend), LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
			b->attnres_partial_bf16, addend, b->attnres_partial_bf16, rows, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3AttnRes(b, score_weight, sources, rows, stream);
}

static inline int32_t K3PartialRows(const K3LayerBuffers *b, const uint16_t *value, uint32_t first, uint32_t count, uint32_t set, SparkGpuStream stream)
{
	uint16_t *partial = b->attnres_partial_bf16 + (uint64_t)first * K3_HIDDEN;
	const uint32_t gx = K3VecGrid2(K3_HIDDEN, value, partial), gy = LmLaunchGridRows(count);
	const SparkGpuError err = set != 0u ?
		NormSkl2_lm_copy_rows_pdl_bf16x8(gx, gy, 1u, 0u, 1u, stream, value, partial, count, K3_HIDDEN) :
		NormSkl2_lm_add_rows_pdl_bf16x8(gx, gy, 1u, 0u, 1u, stream, partial, value, partial, count, K3_HIDDEN);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3PartialSet(const K3LayerBuffers *b, const uint16_t *v, uint32_t rows, SparkGpuStream s) { return K3PartialRows(b, v, 0u, rows, 1u, s); }
static inline int32_t K3PartialAdd(const K3LayerBuffers *b, const uint16_t *v, uint32_t rows, SparkGpuStream s) { return K3PartialRows(b, v, 0u, rows, 0u, s); }

static inline int32_t K3BankStore(const K3LayerBuffers *b, uint32_t slot, uint32_t rows, SparkGpuStream stream)
{
	uint16_t *dst = b->attnres_bank_bf16 + ((uint64_t)slot * rows * K3_HIDDEN);
	return NormSkl2_lm_copy_rows_pdl_bf16x8(K3VecGrid2(K3_HIDDEN, b->attnres_partial_bf16, dst), LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
		b->attnres_partial_bf16, dst, rows, K3_HIDDEN) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerKdaProjectC(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream, uint32_t decay)
{
	int32_t status;
	const uint32_t rank_heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	const uint32_t rank_qk = rank_heads * K3_KDA_KEY_DIM, rank_v = rank_heads * K3_KDA_VALUE_DIM;
	const uint32_t qkvb_rows = K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS), gate_rows = K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM);
	if ( b->kda_state_bf16 != 0u || b->tp_rank * rank_heads + rank_heads > K3_KDA_HEADS ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( (rows > LM_SKINNY_ROWS_WIDE || b->prefill_wave != 0u) && b->row_invariant == 0u &&
		LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->kda_qkv_beta_weight) && LmIsAligned16(b->kda_gate_weight) &&
		(decay == 0u || LmIsAligned16(b->kda_decay_down_weight)) && (rank_qk & 1u) == 0u && (rank_v & 1u) == 0u && (rank_heads & 1u) == 0u )
	{
		const uint32_t decay_rows = decay != 0u ? K3_KDA_KEY_DIM : 0u;
		K3KdaProjMmaArgs mma = { (const uint8_t *)b->kda_qkv_beta_weight, (const uint8_t *)b->kda_gate_weight,
			(const uint8_t *)b->kda_decay_down_weight, b->normed_bf16, b->query_bf16, b->key_bf16, b->value_bf16,
			b->kda_beta_logit, b->gate_bf16, b->latent_bf16, b->replay_conv_q,
			b->replay_conv_q != 0 ? b->replay_conv_k : (uint16_t *)0, b->replay_conv_q != 0 ? b->replay_conv_v : (uint16_t *)0,
			rows, qkvb_rows, gate_rows, decay_rows, rank_qk, rank_v, rank_heads, 0u, 0u };
		if ( rows > 64u || b->prefill_wave != 0u )
		{
			mma.tiles_qkvb = (qkvb_rows + 127u) / 128u; mma.tiles_gate = (gate_rows + 127u) / 128u;
			return K3KdaProjPrefillMmaLaunch(&mma, stream);
		}
		mma.tiles_qkvb = (qkvb_rows + 63u) / 64u; mma.tiles_gate = (gate_rows + 63u) / 64u;
		const uint32_t tiles = mma.tiles_qkvb + mma.tiles_gate + (decay_rows + 63u) / 64u;
		LmWeightPrefetchNote(stream, b->kda_qkv_beta_weight, (uint64_t)qkvb_rows * K3_HIDDEN * sizeof(uint16_t));
		LmWeightPrefetchNote(stream, b->kda_gate_weight, (uint64_t)gate_rows * K3_HIDDEN * sizeof(uint16_t));
		if ( decay != 0u ) LmWeightPrefetchNote(stream, b->kda_decay_down_weight, (uint64_t)decay_rows * K3_HIDDEN * sizeof(uint16_t));
		return (rows <= 32u ? K3Skl2_k3_kda_proj_mma_32x64 : K3Skl2_k3_kda_proj_mma_64x64)(tiles, 1u, 1u, 0u, 1u, stream, &mma, K3_HIDDEN) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	if ( (rows <= LM_SKINNY_ROWS_WIDE && b->prefill_wave == 0u) || b->row_invariant != 0u )
	{
		LmSkinnyDenseTarget t[3];
		K3SkinnyTargetSet(&t[0], b->kda_qkv_beta_weight, b->fused_qkvb_bf16, 0, qkvb_rows, qkvb_rows, 0u);
		K3SkinnyTargetSet(&t[1], b->kda_gate_weight, b->gate_bf16, 0, gate_rows, gate_rows, 0u);
		K3SkinnyTargetSet(&t[2], b->kda_decay_down_weight, b->latent_bf16, 0, K3_KDA_KEY_DIM, K3_KDA_KEY_DIM, 0u);
		status = LmSkinnyDenseMultiC(LM_FMT_BF16, t, decay != 0u ? 3u : 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 kda projection: the multi-target skinny kernel refused %u rows; waves of up to %u rows and row-invariant waves "
				"run on it, so the weights and activation need 16-byte alignment\n", rows, LM_SKINNY_ROWS_WIDE);
		if ( status != LM_LAUNCH_OK ) return status;
	}
	else
	{
		if ( (status = K3ProjectC(b, b->normed_bf16, b->kda_qkv_beta_weight, 0, b->fused_qkvb_bf16, rows, K3_HIDDEN, qkvb_rows, multiprocessors, stream)) != LM_LAUNCH_OK ) return status;
		if ( decay != 0u && (status = K3ProjectC(b, b->normed_bf16, b->kda_decay_down_weight, 0, b->latent_bf16, rows, K3_HIDDEN, K3_KDA_KEY_DIM, multiprocessors, stream)) != LM_LAUNCH_OK ) return status;
		if ( (status = K3ProjectC(b, b->normed_bf16, b->kda_gate_weight, 0, b->gate_bf16, rows, K3_HIDDEN, gate_rows, multiprocessors, stream)) != LM_LAUNCH_OK ) return status;
	}
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_split_fused_proj_256(rows, 1u, 1u, 0u, 1u, stream, b->fused_qkvb_bf16, b->query_bf16, b->key_bf16, b->value_bf16, b->kda_beta_logit,
		b->replay_conv_q, b->replay_conv_q != 0 ? b->replay_conv_k : (uint16_t *)0, b->replay_conv_q != 0 ? b->replay_conv_v : (uint16_t *)0,
		rows, rank_qk, rank_v, rank_heads, qkvb_rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerKdaPrepareC(const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t multiprocessors, SparkGpuStream stream)
{
	const uint32_t rank_heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS), head_base = b->tp_rank * rank_heads;
	const uint32_t rank_qk = rank_heads * K3_KDA_KEY_DIM, rank_v = rank_heads * K3_KDA_VALUE_DIM;
	if ( b->kda_state_bf16 != 0u || head_base + rank_heads > K3_KDA_HEADS ||
		(b->parent_rows != 0 && (b->replay_conv_q == 0 || b->replay_conv_k == 0 || b->replay_conv_v == 0)) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const LmCausalConvStreamsC conv = {
		{ b->kda_q_window, b->kda_k_window, b->kda_v_window },
		{ b->parent_rows != 0 ? b->replay_conv_q : b->query_bf16, b->parent_rows != 0 ? b->replay_conv_k : b->key_bf16, b->parent_rows != 0 ? b->replay_conv_v : b->value_bf16 },
		{ b->kda_q_conv_weight, b->kda_k_conv_weight, b->kda_v_conv_weight },
		{ b->query_bf16, b->key_bf16, b->value_bf16 }, { rank_qk, rank_qk, rank_v } };
	if ( LmCausalConvStreamsLaunchC(K3_KDA_CONV_KERNEL, LM_CONV_SWISH, 1u, &conv, b->kda_state_index, b->sequence_row_begin, 0, sequences, commit, b->sequence_row_indices, rows, stream, b->parent_rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	float *retention = b->replay_retention != 0 ? b->replay_retention : b->kda_retention;
	float *write_gate = b->replay_write_gate != 0 ? b->replay_write_gate : b->kda_write_gate_out;
	const int32_t status = K3ProjectC(b, b->latent_bf16, b->kda_decay_up_weight, 0, b->decay_logit_bf16, rows, K3_KDA_KEY_DIM,
		K3_RANK_DIM(b, kda_decay_up_rows, K3_KDA_QK_DIM), multiprocessors, stream);
	if ( status != LM_LAUNCH_OK ) return status;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_kda_prep_finish_128((rows * rank_heads + 3u) / 4u, 1u, 1u, 0u, 1u, stream, b->query_bf16, b->key_bf16,
		b->decay_logit_bf16, b->kda_decay_bias + ((uint64_t)head_base * K3_KDA_KEY_DIM), b->kda_head_log_scale + head_base,
		b->kda_beta_logit, retention, write_gate, rank_heads, (float)K3_KDA_GATE_LOWER_BOUND, (float)K3_RMS_EPSILON, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)retention; (void)write_gate;
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerKdaInputsC(const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t mps, SparkGpuStream stream)
{
	const int32_t status = K3LayerKdaProjectC(b, rows, mps, stream, 1u);
	return status == LM_LAUNCH_OK ? K3LayerKdaPrepareC(b, rows, sequences, commit, mps, stream) : status;
}

static inline int32_t K3LayerKdaRecur(const K3LayerBuffers *b, const uint16_t *value_bf16, uint16_t *output_bf16, uint32_t rows, uint32_t sequences, uint32_t commit, SparkGpuStream stream)
{
	const uint32_t heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	const float *retention = b->replay_retention != 0 ? b->replay_retention : b->kda_retention;
	const float *write_gate = b->replay_write_gate != 0 ? b->replay_write_gate : b->kda_write_gate_out;
	if ( b->kda_state_bf16 != 0u || ((b->state_loads != 0 || b->state_saves != 0) && (b->state_loads == 0 || b->state_saves == 0 || b->kda_snapshots == 0 || commit != 0u)) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmDeltaRuleLaunchC(K3_KDA_VALUE_DIM, rows, b->kda_state_pool, (uint32_t)K3_KDA_RANK_STATE_SLOT_BYTES(heads, 0u),
		b->kda_state_index, b->sequence_row_begin, 0, b->query_bf16, b->key_bf16, value_bf16, retention, write_gate, output_bf16,
		heads, 1u, sequences, commit, b->sequence_row_indices, stream, b->state_loads, b->state_saves, b->kda_snapshots) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerKdaGate(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t rank_heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_kda_norm_gate_128((rows * rank_heads + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
		b->attention_out_bf16, b->gate_bf16, b->kda_out_norm_weight, rank_heads, (float)K3_RMS_EPSILON, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)rank_heads; (void)rows; (void)stream;
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerKdaFinishC(const K3LayerBuffers *b, uint32_t rows, uint16_t *destination, uint16_t *partial_accumulate, uint32_t multiprocessors, SparkGpuStream stream)
{
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->tp_sharded != 0u && b->kda_out_scale == 0 && K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS) == 6u &&
		K3_RANK_DIM(b, kda_out_input, K3_KDA_V_DIM) == 6u * K3_KDA_VALUE_DIM &&
		((rows <= 12u && b->prefill_wave == 0u) || b->row_invariant != 0u) && LmIsAligned16(b->kda_out_weight) && LmIsAligned16(destination) )
	{
		LmWeightPrefetchNote(stream, b->kda_out_weight, (uint64_t)K3_HIDDEN * 6u * K3_KDA_VALUE_DIM * sizeof(uint16_t));
		return K3_ROW_DISPATCH_4(rows, K3Skl2_k3_kda_norm_gate_out_r1, K3Skl2_k3_kda_norm_gate_out_r4, K3Skl2_k3_kda_norm_gate_out_r8,
			K3Skl2_k3_kda_norm_gate_out_r12, K3_HIDDEN / 32u, rows <= 8u ? 1u : (rows + 11u) / 12u, 1u, 0u, 1u, stream,
			b->attention_out_bf16, b->gate_bf16, b->kda_out_norm_weight, b->kda_out_weight, destination, rows, K3_HIDDEN, (float)K3_RMS_EPSILON) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	const int32_t status = K3LayerKdaGate(b, rows, stream);
	return status != LM_LAUNCH_OK ? status : K3ProjectAcc(b, b->attention_out_bf16, b->kda_out_weight, b->kda_out_scale,
		destination, b->tp_sharded != 0u ? (uint16_t *)0 : partial_accumulate, rows, K3_RANK_DIM(b, kda_out_input, K3_KDA_V_DIM), K3_HIDDEN, multiprocessors, stream);
}

static inline int32_t K3LayerKdaBodyC(const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, uint16_t *dst, uint16_t *acc, uint32_t mps, SparkGpuStream stream)
{
	int32_t status = K3LayerKdaInputsC(b, rows, sequences, commit, mps, stream);
	if ( status == LM_LAUNCH_OK ) status = K3LayerKdaRecur(b, b->value_bf16, b->attention_out_bf16, rows, sequences, commit, stream);
	return status == LM_LAUNCH_OK ? K3LayerKdaFinishC(b, rows, dst, acc, mps, stream) : status;
}

static inline int32_t K3LayerKdaC(const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, uint16_t *acc, uint32_t mps, SparkGpuStream stream)
{
	const uint32_t rank_heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	if ( b->kda_state_bf16 != 0u || b->tp_rank * rank_heads + rank_heads > K3_KDA_HEADS ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( K3EnsureNormed(b, b->attn_norm_weight, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3LayerKdaBodyC(b, rows, sequences, commit, b->hidden_bf16, acc, mps, stream);
}

#define K3_MLA_DOWN_SLICED(b, rows) \
	((b)->tp_sharded != 0u && (b)->kv_shard.degree > 1u && (b)->prefill_wave == 0u && ((rows) <= 64u || (b)->row_invariant != 0u) && \
	(b)->mla_q_down_scale == 0 && (b)->mla_kv_a_scale == 0 && \
	(K3_Q_LORA_RANK % (b)->kv_shard.degree) == 0u && (K3_MLA_KV_A_DIM % (b)->kv_shard.degree) == 0u)

static inline int32_t K3LayerMlaDownSlice(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t degree = b->kv_shard.degree, query = K3_Q_LORA_RANK / degree, key = K3_MLA_KV_A_DIM / degree;
	const uint8_t *qw = (const uint8_t *)b->mla_q_down_weight + (uint64_t)b->tp_rank * query * K3_HIDDEN * sizeof(uint16_t);
	const uint8_t *kw = (const uint8_t *)b->mla_kv_a_weight + (uint64_t)b->tp_rank * key * K3_HIDDEN * sizeof(uint16_t);
	if ( K3EnsureNormed(b, b->attn_norm_weight, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->prefill_wave == 0u && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && b->row_invariant == 0u && b->gate_up_bf16 != 0 &&
		LmIsAligned16(qw) && LmIsAligned16(kw) && LmIsAligned16(b->normed_bf16) && (query & 1u) == 0u && (key & 1u) == 0u )
	{
		K3SplitKTarget st[2];
		memset(st, 0, sizeof(st));
		st[0].weight = qw; st[0].out_bf16 = b->latent_bf16; st[0].n = query; st[0].stride = query + key;
		st[1].weight = kw; st[1].out_bf16 = b->latent_bf16; st[1].n = key; st[1].stride = query + key; st[1].col_offset = query;
		return K3SplitKMmaLaunch(st, 2u, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 10u, (uint16_t *)0, stream);
	}
#endif
	LmSkinnyDenseTarget t[2];
	K3SkinnyTargetSet(&t[0], qw, b->latent_bf16, 0, query, query + key, 0u);
	K3SkinnyTargetSet(&t[1], kw, b->latent_bf16, 0, key, query + key, query);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u ) return K3ExactSplitMultiLaunch(t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream);
#endif
	return LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

static inline int32_t K3LayerMlaDownC(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status = K3EnsureNormed(b, b->attn_norm_weight, rows, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( b->row_invariant != 0u && K3_MLA_DOWN_SLICED(b, 1u) &&
		(K3_Q_LORA_RANK / b->kv_shard.degree <= LM_SKINNY_SPLIT_MAX_OUTPUTS || K3_MLA_KV_A_DIM / b->kv_shard.degree <= LM_SKINNY_SPLIT_MAX_OUTPUTS) )
	{
		status = K3SkinnyRows(b->mla_q_down_weight, b->normed_bf16, b->latent_bf16, (float *)0, rows, K3_HIDDEN, K3_Q_LORA_RANK, 1u, stream);
		return status != LM_LAUNCH_OK ? status : K3SkinnyRows(b->mla_kv_a_weight, b->normed_bf16, b->kv_slot_bf16, (float *)0, rows, K3_HIDDEN, K3_MLA_KV_A_DIM, 1u, stream);
	}
	if ( b->mla_q_down_scale == 0 && b->mla_kv_a_scale == 0 && ((rows <= LM_SKINNY_ROWS_WIDE && b->prefill_wave == 0u) || b->row_invariant != 0u) )
	{
		LmSkinnyDenseTarget t[2];
		K3SkinnyTargetSet(&t[0], b->mla_q_down_weight, b->latent_bf16, 0, K3_Q_LORA_RANK, K3_Q_LORA_RANK, 0u);
		K3SkinnyTargetSet(&t[1], b->mla_kv_a_weight, b->kv_slot_bf16, 0, K3_MLA_KV_A_DIM, K3_MLA_KV_A_DIM, 0u);
		status = LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 mla down: the multi-target skinny kernel refused %u rows; waves of up to %u rows and row-invariant waves "
				"run on it, so the weights and activation need 16-byte alignment\n", rows, LM_SKINNY_ROWS_WIDE);
		return status;
	}
	status = K3ProjectC(b, b->normed_bf16, b->mla_q_down_weight, b->mla_q_down_scale, b->latent_bf16, rows, K3_HIDDEN, K3_Q_LORA_RANK, multiprocessors, stream);
	return status != LM_LAUNCH_OK ? status : K3ProjectC(b, b->normed_bf16, b->mla_kv_a_weight, b->mla_kv_a_scale, b->kv_slot_bf16, rows, K3_HIDDEN, K3_MLA_KV_A_DIM, multiprocessors, stream);
}

static inline int32_t K3LayerMlaUpC(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( K3RmsNorm(b->latent_bf16, b->mla_q_norm_weight, b->latent_bf16, rows, K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const int32_t status = K3ProjectC(b, b->latent_bf16, b->mla_q_up_weight, b->mla_q_up_scale, b->query_bf16, rows, K3_Q_LORA_RANK,
		K3_RANK_DIM(b, mla_q_up_rows, K3_MLA_Q_DIM), multiprocessors, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	const uint32_t *write_slots = b->slots != 0 ? b->slots : b->positions;
	if ( b->kv_shard.degree > 1u )
	{
#if defined(LM_GPU_LAUNCH_ACTIVE)
		if ( K3Skl2_k3_rms_norm_kv_shard_store_64(rows, 1u, 1u, 0u, 1u, stream, &b->cache_shard, b->kv_slot_bf16, b->mla_kv_a_norm_weight,
				b->sequence_of_row, write_slots, rows, (float)K3_LORA_RMS_EPSILON,
				b->shard_gather_direct != 0u ? b->shard_query_gathered_bf16 : (uint16_t *)0,
				b->shard_gather_direct != 0u ? b->shard_gather_total_ctx : 0u, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	}
	else
	{
		if ( K3RmsNorm(b->kv_slot_bf16, b->mla_kv_a_norm_weight, b->kv_slot_bf16, rows, K3_KV_LORA_RANK, K3_MLA_KV_A_DIM, K3_LORA_RMS_EPSILON, stream) != LM_LAUNCH_OK ||
			LmKvStoreLaunchC(b->cache, b->kv_slot_bf16, b->sequence_of_row, write_slots, rows, K3_GLOBAL_KV_SLOT_BYTES / 2u,
				K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerMlaQueryC(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	const int32_t status = K3LayerMlaDownC(b, rows, mps, stream);
	return status != LM_LAUNCH_OK ? status : K3LayerMlaUpC(b, rows, mps, stream);
}

static inline uint32_t K3LayerIndexed(const K3LayerBuffers *b) { return b->mla_index_key_weight != 0 ? 1u : 0u; }
static inline uint32_t K3LayerIndexChunks(const K3LayerBuffers *b, uint32_t rows) { return b->index_active == 0u || b->index_chunk_rows == 0u ? 0u : (rows + b->index_chunk_rows - 1u) / b->index_chunk_rows; }
static inline uint32_t K3LayerIndexChunkFirst(const K3LayerBuffers *b) { return b->index_chunk * b->index_chunk_rows; }
static inline uint32_t K3LayerIndexChunkCount(const K3LayerBuffers *b, uint32_t rows) { const uint32_t f = K3LayerIndexChunkFirst(b); return f >= rows ? 0u : rows - f < b->index_chunk_rows ? rows - f : b->index_chunk_rows; }
static inline uint32_t K3LayerIndexShare(const K3LayerBuffers *b, uint32_t count) { const uint32_t d = b->kv_shard.degree; return d < 2u || count < d ? 0u : (count + d - 1u) / d; }
static inline uint32_t K3LayerIndexOwnRows(const K3LayerBuffers *b, uint32_t count, uint32_t share) { const uint32_t f = b->kv_shard.rank * share; return f >= count ? 0u : count - f < share ? count - f : share; }

static inline void K3LayerIndexPlan(K3LayerBuffers *b, uint32_t context)
{
	const uint32_t stride = SparkKvShardGatherKeys(b->kv_shard, context);
	b->index_active = b->index_send != 0 && context > K3_INDEX_TOPK ? 1u : 0u;
	b->index_score_stride = stride; b->index_keep = stride < K3_INDEX_TOPK ? stride : K3_INDEX_TOPK; b->index_chunk = 0u;
}

static inline int32_t K3LayerMlaIndexC(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status;
	uint32_t head_done = 0u;
	if ( K3LayerIndexed(b) == 0u ) return LM_LAUNCH_OK;
	if ( b->index_key_bf16 == 0 || b->index_query_bf16 == 0 || b->index_head_bf16 == 0 || b->index_shard.shard.degree != b->kv_shard.degree ||
		LmKvViewIsConfigured(b->index_shard.pages) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t can_skip = b->index_active != 0u && b->fork_positions == 0 && b->sequence_of_row != 0 && b->context_length != 0 && b->positions != 0 ? 1u : 0u;
	if ( b->index_active != 0u && b->prefill_wave == 0u && (rows <= LM_SKINNY_ROWS_WIDE || b->row_invariant != 0u || rows <= 64u) )
	{
		const uint32_t skip_head =
#if defined(LM_GPU_LAUNCH_ACTIVE)
			can_skip != 0u && LmIsAligned16(b->mla_index_head_weight) && LmIsAligned16(b->normed_bf16) ? 1u : 0u;
#else
			0u;
#endif
		LmSkinnyDenseTarget t[2];
		K3SkinnyTargetSet(&t[0], b->mla_index_key_weight, b->index_key_bf16, 0, K3_INDEX_DIM, K3_INDEX_DIM, 0u);
		K3SkinnyTargetSet(&t[1], b->mla_index_head_weight, b->index_head_bf16, 0, K3_INDEX_HEADS, K3_INDEX_HEADS, 0u);
		const uint32_t nt = skip_head != 0u ? 1u : 2u;
#if defined(LM_GPU_LAUNCH_ACTIVE)
		status = rows > LM_SKINNY_ROWS_WIDE ? K3ExactSplitMultiLaunch(t, nt, b->normed_bf16, rows, K3_HIDDEN, stream) :
			LmSkinnyDenseMultiC(LM_FMT_BF16, t, nt, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant != 0u ? 1u : 0u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#else
		status = LmSkinnyDenseMultiC(LM_FMT_BF16, t, nt, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant != 0u ? 1u : 0u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#endif
		if ( status != LM_LAUNCH_OK ) return status;
		head_done = skip_head == 0u ? 1u : 0u;
	}
	else if ( b->index_active == 0u && b->prefill_wave == 0u && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u )
	{
#if defined(LM_GPU_LAUNCH_ACTIVE)
		if ( b->row_invariant == 0u && b->gate_up_bf16 != 0 && LmIsAligned16(b->mla_index_key_weight) && LmIsAligned16(b->normed_bf16) )
			status = K3SplitKOne(b->mla_index_key_weight, b->index_key_bf16, K3_INDEX_DIM, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 12u, 0, stream);
		else
		{
			LmSkinnyDenseTarget kt[1];
			K3SkinnyTargetSet(&kt[0], b->mla_index_key_weight, b->index_key_bf16, 0, K3_INDEX_DIM, K3_INDEX_DIM, 0u);
			status = K3ExactSplitMultiLaunch(kt, 1u, b->normed_bf16, rows, K3_HIDDEN, stream);
		}
#else
		status = K3ProjectC(b, b->normed_bf16, b->mla_index_key_weight, 0, b->index_key_bf16, rows, K3_HIDDEN, K3_INDEX_DIM, multiprocessors, stream);
#endif
		if ( status != LM_LAUNCH_OK ) return status;
	}
	else
	if ( (status = K3ProjectC(b, b->normed_bf16, b->mla_index_key_weight, 0, b->index_key_bf16, rows, K3_HIDDEN, K3_INDEX_DIM, multiprocessors, stream)) != LM_LAUNCH_OK )
		return status;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_layer_norm_kv_shard_store_32(rows, 1u, 1u, 0u, 1u, stream, &b->index_shard, b->index_key_bf16,
			b->mla_index_norm_weight, b->mla_index_norm_bias, b->sequence_of_row, b->slots != 0 ? b->slots : b->positions,
			rows, (float)K3_INDEX_EPSILON, K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	if ( b->index_active == 0u ) return LM_LAUNCH_OK;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( can_skip != 0u && LmIsAligned16(b->mla_index_query_weight) && LmIsAligned16(b->latent_bf16) && LmIsAligned16(b->index_query_bf16) )
	{
		if ( (rows <= LM_SKINNY_ROWS_WIDE && b->prefill_wave == 0u) || b->row_invariant != 0u )
		{
			if ( K3Skl2_k3_index_q_exact_skip_128(K3_INDEX_QUERY / 8u, 1u, 1u, 0u, 1u, stream, b->mla_index_query_weight, b->latent_bf16,
				b->index_query_bf16, b->sequence_of_row, b->context_length, b->positions, rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, K3_INDEX_TOPK) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		else if ( (status = K3IndexQMmaWideSkipLaunch(b->mla_index_query_weight, b->latent_bf16, b->index_query_bf16,
				b->sequence_of_row, b->context_length, b->positions, rows, stream)) != LM_LAUNCH_OK )
			return status;
		if ( head_done != 0u ) return LM_LAUNCH_OK;
		if ( LmIsAligned16(b->mla_index_head_weight) && LmIsAligned16(b->normed_bf16) )
		{
			SparkGpuError err;
			if ( (rows <= 64u && b->prefill_wave == 0u) || b->row_invariant != 0u )
				err = K3Skl2_k3_index_head_skip_128((K3_INDEX_HEADS + 3u) / 4u, rows, 1u, 0u, 1u, stream, b->mla_index_head_weight, b->normed_bf16,
					b->index_head_bf16, b->sequence_of_row, b->context_length, b->positions, rows, K3_HIDDEN, K3_INDEX_HEADS, K3_INDEX_TOPK);
			else
			{
				LmWeightPrefetchNote(stream, b->mla_index_head_weight, (uint64_t)K3_INDEX_HEADS * K3_HIDDEN * sizeof(uint16_t));
				err = K3Skl2_k3_index_head_mma_skip_32x32((rows + 31u) / 32u, 1u, 1u, 0u, 1u, stream, b->mla_index_head_weight, b->normed_bf16,
					b->index_head_bf16, b->sequence_of_row, b->context_length, b->positions, rows, K3_HIDDEN, K3_INDEX_HEADS, K3_INDEX_TOPK);
			}
			return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		return K3ProjectC(b, b->normed_bf16, b->mla_index_head_weight, 0, b->index_head_bf16, rows, K3_HIDDEN, K3_INDEX_HEADS, multiprocessors, stream);
	}
#endif
	(void)can_skip;
	status = K3ProjectC(b, b->latent_bf16, b->mla_index_query_weight, 0, b->index_query_bf16, rows, K3_Q_LORA_RANK, K3_INDEX_QUERY, multiprocessors, stream);
	return status != LM_LAUNCH_OK || head_done != 0u ? status :
		K3ProjectC(b, b->normed_bf16, b->mla_index_head_weight, 0, b->index_head_bf16, rows, K3_HIDDEN, K3_INDEX_HEADS, multiprocessors, stream);
}

static inline int32_t K3LayerMlaIndexSelect(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t first = K3LayerIndexChunkFirst(b), count = K3LayerIndexChunkCount(b, rows), stride = b->index_score_stride;
	const float scale = (float)(K3_INDEX_SCALE / sqrtf((float)K3_INDEX_HEADS));
	if ( b->index_active == 0u || count == 0u || stride == 0u || b->index_keep == 0u || (uint64_t)count * stride > b->index_score_floats )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	SparkGpuError err;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->fork_positions == 0 && b->slot_offsets == 0 )
		err = K3Skl2_k3_sparse_score_slots_256(LmIndexScoreBlocks(stride), (count + LM_INDEX_SCORE_SHARED_ROWS - 1u) / LM_INDEX_SCORE_SHARED_ROWS,
			1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * K3_INDEX_QUERY, b->index_head_bf16 + (uint64_t)first * K3_INDEX_HEADS,
			&b->index_shard, b->sequence_of_row + first, b->context_length, b->positions + first, count, stride, scale, b->index_scores, K3_INDEX_TOPK, K3_INDEX_KV_PAGE_SLOTS);
	else
#endif
		err = LmWeightedSparseScoreLaunchC(K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_SLOT_BYTES, K3_INDEX_HEADS, K3_INDEX_DIM, 0u, 0u, 0, b->index_shard,
			b->index_query_bf16 + (uint64_t)first * K3_INDEX_QUERY, b->index_head_bf16 + (uint64_t)first * K3_INDEX_HEADS, b->sequence_of_row + first,
			b->context_length, b->positions + first, count, stride, scale, b->index_scores, stream,
			b->fork_positions != 0 ? b->fork_positions + first : (const uint32_t *)0,
			b->slot_offsets != 0 ? b->slot_offsets + first : (const uint32_t *)0, K3_INDEX_TOPK);
	if ( err != SPARK_GPU_SUCCESS ||
		LmIndexSelectLocalLaunchC(b->kv_shard, b->index_scores, stride, b->sequence_of_row + first, b->context_length,
			b->positions + first, b->index_keep, K3_INDEX_TOPK, count, b->index_send, b->index_error, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerMlaIndexMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t count = K3LayerIndexChunkCount(b, rows), share = K3LayerIndexShare(b, count), own = K3LayerIndexOwnRows(b, count, share);
	const uint32_t first = K3LayerIndexChunkFirst(b) + b->kv_shard.rank * share, merged = share != 0u ? own : count;
	if ( b->index_active == 0u || count == 0u || (share != 0u && b->index_selected_own == 0) ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( merged == 0u ) return LM_LAUNCH_OK;
	return LmIndexSelectMergeLaunchC(b->index_received, (uint64_t)(share != 0u ? share : count) * b->index_keep, b->kv_shard, b->index_keep,
		b->sequence_of_row + first, b->context_length, b->positions + first, K3_INDEX_TOPK, K3_INDEX_TOPK, merged, b->index_bitmap_words, b->index_bitmaps,
		share != 0u ? b->index_selected_own : b->index_selected + (uint64_t)first * K3_INDEX_TOPK, b->index_error, stream) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaGate(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	const uint32_t gate_rows = K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->prefill_wave == 0u && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && b->row_invariant == 0u && b->gate_up_bf16 != 0 &&
		LmIsAligned16(b->mla_gate_weight) && LmIsAligned16(b->normed_bf16) && (gate_rows & 1u) == 0u )
		return K3SplitKOne(b->mla_gate_weight, b->gate_bf16, gate_rows, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 4u, 0, stream);
#endif
	return K3ProjectC(b, b->normed_bf16, b->mla_gate_weight, 0, b->gate_bf16, rows, K3_HIDDEN, gate_rows, multiprocessors, stream);
}

static inline int32_t K3LayerMlaExpandValueProj(const K3LayerBuffers *b, uint32_t heads, uint32_t rows, uint32_t prefill_wave, SparkGpuStream stream)
{
	if ( b->shard_mha != 0u || (b->shard_gather != 0u && b->shard_gather_expanded != 0u) ) return LM_LAUNCH_OK;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, b->mla_kv_b_value_weight, (uint64_t)heads * K3_V_HEAD_DIM * K3_KV_LORA_RANK * sizeof(uint16_t));
#endif
	return LmPerHeadProjectChainLaunchC(K3_KV_LORA_RANK, K3_V_HEAD_DIM, K3_KV_LORA_RANK, 0u, K3_V_HEAD_DIM,
		b->attention_out_bf16, (const uint16_t *)b->mla_kv_b_value_weight, b->value_bf16, heads, rows, stream, b->row_invariant, prefill_wave) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaGatedC(const K3LayerBuffers *b, uint32_t rows, uint32_t gate_ready, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status = K3LayerMlaExpandValueProj(b, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), rows, b->prefill_wave, stream);
	if ( status == LM_LAUNCH_OK && gate_ready == 0u ) status = K3LayerMlaGate(b, rows, multiprocessors, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	return NormSkl2_lm_output_gate_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->value_bf16, b->gate_bf16, K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM)) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaOutputC(const K3LayerBuffers *b, uint32_t rows, uint16_t *partial_accumulate, uint32_t gate_ready, uint32_t multiprocessors, SparkGpuStream stream)
{
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->tp_sharded != 0u && b->mla_out_scale == 0 && ((rows <= 12u && b->prefill_wave == 0u) || b->row_invariant != 0u) &&
		K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) == 6u && K3_RANK_DIM(b, mla_out_input, K3_MLA_OUT_DIM) == 6u * K3_V_HEAD_DIM &&
		K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM) == 6u * K3_V_HEAD_DIM && LmIsAligned16(b->mla_out_weight) && LmIsAligned16(b->attention_out_bf16) )
	{
		int32_t st = K3LayerMlaExpandValueProj(b, 6u, rows, 0u, stream);
		if ( st == LM_LAUNCH_OK && gate_ready == 0u ) st = K3LayerMlaGate(b, rows, multiprocessors, stream);
		if ( st != LM_LAUNCH_OK ) return st;
		LmWeightPrefetchNote(stream, b->mla_out_weight, (uint64_t)K3_HIDDEN * 6u * K3_V_HEAD_DIM * sizeof(uint16_t));
		return K3_ROW_DISPATCH_4(rows, K3Skl2_k3_mla_gate_out_r1, K3Skl2_k3_mla_gate_out_r4, K3Skl2_k3_mla_gate_out_r8,
			K3Skl2_k3_mla_gate_out_r12, K3_HIDDEN / 32u, rows <= 8u ? 1u : (rows + 11u) / 12u, 1u, 0u, 1u, stream,
			b->value_bf16, b->gate_bf16, b->mla_out_weight, b->attention_out_bf16, rows, K3_HIDDEN) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	const int32_t status = K3LayerMlaGatedC(b, rows, gate_ready, multiprocessors, stream);
	return status != LM_LAUNCH_OK ? status : K3ProjectAcc(b, b->value_bf16, b->mla_out_weight, b->mla_out_scale,
		b->attention_out_bf16, b->tp_sharded != 0u ? (uint16_t *)0 : partial_accumulate,
		rows, K3_RANK_DIM(b, mla_out_input, K3_MLA_OUT_DIM), K3_HIDDEN, multiprocessors, stream);
}

static inline int32_t K3LayerMlaC(const K3LayerBuffers *b, uint32_t rows, uint32_t context, uint16_t *partial_accumulate, uint32_t multiprocessors, SparkGpuStream stream)
{
	(void)context;
	if ( b->kv_shard.degree > 1u || K3LayerIndexed(b) != 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const int32_t status = K3LayerMlaQueryC(b, rows, multiprocessors, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( LmAttentionDecodeLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES,
			b->query_bf16, b->cache, b->sequence_of_row, b->context_length, 0, 0u, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS),
			(float)K3_MLA_QK_SCALE, b->attention_out_bf16, rows, b->positions, b->fork_positions, b->slot_offsets, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3LayerMlaOutputC(b, rows, partial_accumulate, 0u, multiprocessors, stream);
}

static inline uint32_t K3LayerMlaShardReady(const K3LayerBuffers *b, uint32_t rows)
{
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	return b->kv_shard.degree > 1u && heads * b->kv_shard.degree == K3_MLA_HEADS &&
		SparkKvShardValid(b->kv_shard, K3_KV_PAGE_SLOTS) != 0u &&
		b->cache_shard.shard.degree == b->kv_shard.degree && b->cache_shard.shard.rank == b->kv_shard.rank &&
		LmKvViewIsConfigured(b->cache_shard.pages) && b->shard_query_gathered_bf16 != 0 &&
		b->shard_partials_f32 != 0 && b->shard_partials_received_f32 != 0 &&
		b->shard_query_rank_stride >= (uint64_t)rows * heads * K3_MLA_KV_A_DIM &&
		b->shard_partial_rank_stride >= (uint64_t)rows * heads * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK) ? 1u : 0u;
}

static inline int32_t K3LayerMlaShardPartialsC(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( K3LayerMlaShardReady(b, rows) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	const LmKvAnyView any_cache = LmKvShardToAnyView(b->cache_shard);
	if ( K3LayerIndexed(b) != 0u && b->index_active == 0u && b->index_send != 0 && b->prefill_wave == 0u && rows <= LM_SKINNY_ROWS_WIDE )
		return LmLatentShardPartialHeadsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM, any_cache, b->shard_query_gathered_bf16, b->shard_query_rank_stride, heads, heads * any_cache.shard.degree, b->sequence_of_row, b->context_length, b->positions, 0, 0u, K3_INDEX_TOPK, (float)K3_MLA_QK_SCALE, b->shard_partials_f32, b->shard_partial_rank_stride, heads, 1u, rows, stream, 0, 0, 1u, b->fork_positions, b->slot_offsets) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	if ( b->index_active != 0u || b->row_invariant != 0u || K3LayerIndexed(b) != 0u || (b->prefill_wave == 0u && rows < LM_LATENT_SHARD_PREFILL_MIN_ROWS) )
		return LmLatentShardAttendCoopLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
			any_cache, b->shard_query_gathered_bf16, b->shard_query_rank_stride, heads, b->sequence_of_row, b->context_length, b->positions,
			b->index_active != 0u ? b->index_selected : (const uint32_t *)0, b->index_active != 0u ? K3_INDEX_TOPK : 0u, b->index_active != 0u ? K3_INDEX_TOPK : 0u,
			(float)K3_MLA_QK_SCALE, b->shard_partials_received_f32, b->shard_received_floats, b->shard_split_done, b->shard_split_done_count,
			b->shard_partials_f32, b->shard_partial_rank_stride, rows, stream, b->fork_positions, b->slot_offsets, LM_LATENT_SHARD_COOP_CHUNK_TILES) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	return LmLatentShardPrefillRowsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM, 1u,
		any_cache, b->shard_query_gathered_bf16, b->shard_query_rank_stride, heads, heads * any_cache.shard.degree,
		b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE, b->shard_partials_f32, b->shard_partial_rank_stride,
		rows, 1u, 0u, stream, LmLatentShardDenseC(heads, 0, 0)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t K3LayerMlaWindowKeys(const K3LayerBuffers *b, uint32_t window)
{
	if ( b->shard_gather_windows <= 1u ) return b->shard_gather_most_keys;
	const uint32_t begin = window * b->shard_gather_window_keys;
	return begin >= b->shard_gather_most_keys ? 0u : (b->shard_gather_most_keys - begin < b->shard_gather_window_keys ? b->shard_gather_most_keys - begin : b->shard_gather_window_keys);
}

static inline uint64_t K3LayerMlaWindowStride(const K3LayerBuffers *b, uint32_t window)
{
	if ( b->shard_gather_windows <= 1u ) return b->shard_gather_stride;
	const uint64_t unit = (uint64_t)K3_HIDDEN * sizeof(uint16_t);
	return ((uint64_t)K3LayerMlaWindowKeys(b, window) * K3_MLA_KV_A_DIM * sizeof(uint16_t) + unit - 1u) / unit * unit;
}

static inline const uint8_t *K3LayerMlaWindowLanding(const K3LayerBuffers *b, uint32_t window)
{
	if ( b->shard_gather_direct != 0u ) return (const uint8_t *)b->shard_partials_received_f32;
	return b->shard_gather_keys + (b->shard_gather_windows <= 1u ? 0u : (uint64_t)(window & 1u) * b->shard_gather_buffer_bytes);
}

static inline const uint8_t *K3LayerMlaWindowSend(const K3LayerBuffers *b, uint32_t window)
{
	return b->shard_gather_send + (b->shard_gather_windows <= 1u ? 0u : (uint64_t)window * b->shard_gather_window_keys * K3_MLA_KV_A_DIM * sizeof(uint16_t));
}

static inline uint32_t K3LayerMlaGatherReady(const K3LayerBuffers *b, uint32_t rows)
{
	const uint64_t key_bytes = (uint64_t)K3_MLA_KV_A_DIM * sizeof(uint16_t);
	const uint32_t cold_direct = b->shard_gather_direct != 0u && b->shard_gather_prior_ctx == 0u ? 1u : 0u;
	return K3LayerMlaShardReady(b, rows) != 0u && b->shard_gather != 0u && rows > LM_SKINNY_ROWS_WIDE && b->row_invariant == 0u &&
		b->shard_gather_list != 0 && b->shard_gather_offset != 0 && b->shard_gather_context != 0 &&
		b->shard_gather_send != 0 && b->shard_gather_keys != 0 && (b->shard_gather_most_keys != 0u || cold_direct != 0u) &&
		(b->shard_gather_windows <= 1u
			? (cold_direct != 0u || b->shard_gather_stride >= (uint64_t)b->shard_gather_most_keys * key_bytes)
			: b->shard_gather_window_keys != 0u && b->shard_gather_running != 0 && b->shard_gather_buffer_bytes != 0u &&
				b->shard_gather_stride >= (uint64_t)b->shard_gather_window_keys * key_bytes &&
				(uint64_t)(b->shard_gather_windows - 1u) * b->shard_gather_window_keys < b->shard_gather_most_keys &&
				(uint64_t)b->shard_gather_windows * b->shard_gather_window_keys >= b->shard_gather_most_keys) ? 1u : 0u;
}

static inline uint32_t K3LayerMlaPasses(const K3LayerBuffers *b) { return b->shard_gather_expanded != 0u ? b->shard_gather_passes : (b->shard_gather_windows > 1u ? b->shard_gather_windows : 1u); }
static inline uint32_t K3LayerMlaPassBegin(const K3LayerBuffers *b, uint32_t pass) { return pass * (b->shard_gather_expanded != 0u ? b->shard_gather_value_keys : b->shard_gather_window_keys); }

static inline uint32_t K3LayerMlaPassKeys(const K3LayerBuffers *b, uint32_t pass)
{
	if ( b->shard_gather_direct != 0u && b->shard_gather_expanded != 0u ) return pass == 0u ? b->shard_gather_total_ctx : 0u;
	if ( b->shard_gather_expanded == 0u ) return K3LayerMlaWindowKeys(b, pass);
	const uint32_t begin = K3LayerMlaPassBegin(b, pass);
	return begin >= b->shard_gather_most_keys ? 0u : (b->shard_gather_most_keys - begin < b->shard_gather_value_keys ? b->shard_gather_most_keys - begin : b->shard_gather_value_keys);
}

static inline const uint8_t *K3LayerMlaPassLanding(const K3LayerBuffers *b, uint32_t pass)
{
	return b->shard_gather_windows > 1u ? K3LayerMlaWindowLanding(b, pass) : b->shard_gather_keys + (uint64_t)K3LayerMlaPassBegin(b, pass) * K3_MLA_KV_A_DIM * sizeof(uint16_t);
}

static inline uint64_t K3LayerMlaValueStride(const K3LayerBuffers *b) { return (uint64_t)b->shard_gather_value_keys * K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_V_HEAD_DIM * sizeof(uint16_t); }

static inline uint32_t K3LayerMlaExpandedReady(const K3LayerBuffers *b, uint32_t rows)
{
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), passes = b->shard_gather_passes, keys = b->shard_gather_value_keys;
	if ( K3LayerMlaGatherReady(b, rows) == 0u || b->shard_gather_expanded == 0u || b->shard_gather_values == 0 ||
		b->mla_kv_b_value_weight == 0 || heads % K3_EXPANDED_PREFILL_HEADS != 0u ) return 0u;
	if ( b->shard_gather_direct != 0u )
		return b->shard_gather_total_ctx != 0u && passes == 1u &&
			b->shard_gather_values_bytes >= (uint64_t)b->shard_gather_total_ctx * heads * K3_V_HEAD_DIM * sizeof(uint16_t) ? 1u : 0u;
	return keys != 0u && keys % K3_EXPANDED_PREFILL_TILE == 0u && b->shard_gather_values_bytes >= (uint64_t)b->kv_shard.degree * K3LayerMlaValueStride(b) &&
		passes != 0u && (uint64_t)(passes - 1u) * keys < b->shard_gather_most_keys && (uint64_t)passes * keys >= b->shard_gather_most_keys &&
		(passes == 1u || b->shard_gather_running != 0) &&
		(b->shard_gather_windows <= 1u || (b->shard_gather_windows == passes && b->shard_gather_window_keys == keys)) ? 1u : 0u;
}

static inline uint32_t K3LayerMlaGatherIndexReady(const K3LayerBuffers *b)
{
	return K3LayerIndexed(b) == 0u || (b->shard_gather_windows <= 1u && b->shard_gather_expanded == 0u && b->shard_gather_prefetched == 0u) ? 1u : 0u;
}

static inline int32_t K3LayerMlaGatherPackC(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	K3_LAYER_ASSERT(K3_GLOBAL_KV_SLOT_BYTES == K3_MLA_KV_A_DIM * sizeof(uint16_t), "gathered keys are packed at the latent row width the value expansion reads");
	if ( K3LayerMlaGatherReady(b, rows) == 0u || K3LayerMlaGatherIndexReady(b) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->shard_gather_direct != 0u && b->shard_gather_prior_ctx == 0u ) return LM_LAUNCH_OK;
	const uint32_t kb = b->shard_gather_prefetched != 0u ? b->shard_gather_prefetched * b->shard_gather_window_keys : 0u;
	const uint32_t ke = b->shard_gather_prefetched != 0u ? b->shard_gather_most_keys : LM_KV_SHARD_KEYS_ALL;
	const uint32_t count = b->shard_gather_prefetched != 0u ? b->shard_gather_most_keys - kb : b->shard_gather_most_keys;
	if ( (b->shard_gather_prefetched != 0u && kb >= b->shard_gather_most_keys) ||
		LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->shard_gather_list, b->shard_gather_offset, b->shard_gather_context, 1u,
			kb, ke, count, b->shard_gather_send, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerMlaPrefetchPackC(const K3LayerBuffers *b, uint32_t rows, const LmKvView *pages, uint32_t windows, SparkGpuStream stream)
{
	const uint32_t ke = windows * b->shard_gather_window_keys;
	if ( K3LayerMlaGatherReady(b, rows) == 0u || b->shard_gather_windows <= 1u || windows == 0u || windows > b->shard_gather_history ||
		pages == 0 || !LmKvViewIsConfigured(*pages) || ke == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	LmKvShardView view = { *pages, b->kv_shard };
	return LmKvShardGatherPackRangeLaunchC(view, b->shard_gather_list, b->shard_gather_offset, b->shard_gather_context, 1u, 0u, ke, ke,
		b->shard_gather_send, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaExpandValues(const K3LayerBuffers *b, uint32_t rows, uint32_t pass, SparkGpuStream stream)
{
	const uint32_t keys = K3LayerMlaPassKeys(b, pass);
	if ( K3LayerMlaExpandedReady(b, rows) == 0u || pass >= b->shard_gather_passes || keys == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	if ( b->shard_gather_direct != 0u )
	{
		uint16_t *kv_all = b->shard_query_gathered_bf16;
		if ( b->shard_gather_prior_ctx != 0u && K3Skl2_k3_unpack_prior_kv_128(b->shard_gather_most_keys, b->kv_shard.degree, 1u, 0u, 1u, stream,
			b->kv_shard.degree, b->kv_shard.grain, b->shard_partials_received_f32, (uint32_t)b->shard_gather_stride,
			b->shard_gather_most_keys, b->shard_gather_prior_ctx, kv_all) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return K3LatentValueExpandLaunch((const uint8_t *)kv_all, 0u, 1u, b->shard_gather_total_ctx,
			(const uint16_t *)b->mla_kv_b_value_weight, heads, b->shard_gather_values, 0u, stream) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( K3LatentValueExpandLaunch(K3LayerMlaPassLanding(b, pass), K3LayerMlaWindowStride(b, pass), b->kv_shard.degree, keys,
			(const uint16_t *)b->mla_kv_b_value_weight, heads, b->shard_gather_values, K3LayerMlaValueStride(b), stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)stream;
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerMlaGatherPartialsC(const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	LmKvShardGatherView view;
	SparkKvShard source;
	const uint32_t expanded = b->shard_gather_expanded, begin = K3LayerMlaPassBegin(b, window), keys = K3LayerMlaPassKeys(b, window);
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	const uint8_t *landing = expanded != 0u ? K3LayerMlaPassLanding(b, window) : K3LayerMlaWindowLanding(b, window);
	const uint64_t stride = K3LayerMlaWindowStride(b, window);
	if ( K3LayerMlaGatherReady(b, rows) == 0u || window >= K3LayerMlaPasses(b) || (keys == 0u && (b->shard_gather_direct == 0u || b->shard_gather_prior_ctx != 0u)) ||
		(expanded != 0u && K3LayerMlaExpandedReady(b, rows) == 0u) || K3LayerMlaGatherIndexReady(b) == 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( b->shard_gather_direct != 0u )
	{
		if ( window != 0u || K3LayerMlaPasses(b) != 1u || (heads & 1u) != 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
		uint16_t *kv_all = b->shard_query_gathered_bf16;
		const SparkKvShard flat_owner = { 1u, 0u, 1u };
		if ( expanded != 0u )
		{
			LmKvShardGatherView flat_view;
			if ( LmKvShardGatherViewInitC(&flat_view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, flat_owner, (const uint8_t *)kv_all, b->shard_gather_offset, b->context_length) != 0 )
				SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
			return K3ExpandedGatherPrefillLaunchC(K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, flat_view, b->shard_gather_values,
				b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE, b->shard_partials_received_f32, rows, stream) == SPARK_GPU_SUCCESS
				? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		if ( b->shard_gather_prior_ctx != 0u && K3Skl2_k3_unpack_prior_kv_128(b->shard_gather_most_keys, b->kv_shard.degree, 1u, 0u, 1u, stream,
			b->kv_shard.degree, b->kv_shard.grain, b->shard_partials_received_f32, (uint32_t)b->shard_gather_stride,
			b->shard_gather_most_keys, b->shard_gather_prior_ctx, kv_all) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( b->index_active != 0u )
		{
			const uint32_t rpb = 8u, blocks = (rows + rpb - 1u) / rpb, union_cap = rpb * K3_INDEX_TOPK;
			const uint64_t pos_bytes = (uint64_t)blocks * union_cap * sizeof(uint32_t);
			const uint64_t mask_bytes = (((uint64_t)blocks * union_cap + 15u) & ~UINT64_C(15));
			if ( b->index_selected == 0 || pos_bytes + mask_bytes + (uint64_t)blocks * sizeof(uint32_t) > b->shard_received_floats * sizeof(float) )
				SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
			uint8_t *ub = (uint8_t *)b->shard_partials_received_f32;
			uint32_t *upos = (uint32_t *)ub, *ucnt = (uint32_t *)(ub + pos_bytes + mask_bytes);
			uint8_t *umask = ub + pos_bytes;
			if ( K3Skl2_k3_fill_dense_selected_256(rows, 1u, 1u, 0u, 1u, stream, b->sequence_of_row, b->context_length, b->positions, b->index_selected, K3_INDEX_TOPK) != SPARK_GPU_SUCCESS ||
				LmPrefillSparseUnionLaunchC(rpb, K3_INDEX_TOPK, blocks, b->index_selected, b->positions, rows, 0, union_cap, upos, umask, ucnt, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			const SparkGpuError err = (heads == 6u && rows >= 256u)
				? K3Skl2_k3_mla_gather_prefill_6head_256(blocks, 1u, 1u, K3_PREFILL_6HEAD_SHARED_BYTES, 1u, stream, b->query_bf16, kv_all,
					b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE, b->attention_out_bf16, rows, b->shard_gather_total_ctx, upos, umask, ucnt, union_cap)
				: K3Skl2_k3_mla_gather_prefill_sparse_256(blocks, heads / 2u, 1u, LmPrefillAttnSharedBytesC(K3_MLA_KV_A_DIM, LM_PREFILL_ATTN_QUERIES), 1u, stream, b->query_bf16, kv_all,
					b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE, b->attention_out_bf16, rows, heads, b->shard_gather_total_ctx, upos, umask, ucnt, union_cap);
			if ( err != SPARK_GPU_SUCCESS || SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		else
		{
			LmKvShardGatherAllView all_view;
			if ( LmKvShardGatherAllViewInitC(&all_view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, flat_owner, (const uint8_t *)kv_all, 0u, b->shard_gather_offset, b->context_length) != 0 )
				SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
			if ( LmLatentGatherPrefillLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
					LmKvShardGatherAllToAnyView(all_view), b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE,
					b->shard_partials_received_f32, rows, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
#endif
		return LM_LAUNCH_OK;
	}
	if ( b->index_active != 0u )
	{
		LmKvShardGatherAllView all_view;
		if ( window != 0u || K3LayerMlaPasses(b) != 1u || b->index_selected == 0 ||
			LmKvShardGatherAllViewInitC(&all_view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, b->kv_shard, landing, stride, b->shard_gather_offset, b->shard_gather_context) != 0 )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return LmLatentShardAttendHeadsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
			LmKvShardGatherAllToAnyView(all_view), b->query_bf16, b->shard_query_rank_stride, heads, heads, b->sequence_of_row, b->context_length, b->positions,
			b->index_selected, K3_INDEX_TOPK, K3_INDEX_TOPK, (float)K3_MLA_QK_SCALE, b->shard_partials_received_f32, b->shard_partial_rank_stride, heads, 1u, rows, stream,
			0, 0, 4u, 0, 0) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( expanded != 0u )
	{
#if defined(LM_GPU_LAUNCH_ACTIVE)
		source = b->kv_shard; source.rank = 0u;
		if ( LmKvShardGatherViewInitC(&view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, source, landing, b->shard_gather_offset, b->shard_gather_context) != 0 ||
			(K3LayerMlaPasses(b) > 1u && LmKvShardGatherViewWindow(&view, begin, begin + keys) != 0) )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		if ( K3ExpandedGatherPrefillSourcesLaunchC(K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, view, b->kv_shard.degree, stride,
				b->shard_gather_values, K3LayerMlaValueStride(b), b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions,
				(float)K3_MLA_QK_SCALE, b->shard_partials_received_f32, b->shard_partial_rank_stride, rows, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
		return LM_LAUNCH_OK;
	}
	if ( K3LayerMlaPasses(b) == 1u )
	{
		LmKvShardGatherAllView all_view;
		if ( LmKvShardGatherAllViewInitC(&all_view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, b->kv_shard, landing, stride, b->shard_gather_offset, b->shard_gather_context) != 0 )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return LmLatentGatherPrefillLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
			LmKvShardGatherAllToAnyView(all_view), b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE,
			b->shard_partials_received_f32, rows, stream) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	for ( uint32_t rank = 0u; rank < b->kv_shard.degree; rank++ )
	{
		source = b->kv_shard; source.rank = rank;
		if ( LmKvShardGatherViewInitC(&view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, source, landing + (uint64_t)rank * stride, b->shard_gather_offset, b->shard_gather_context) != 0 ||
			(K3LayerMlaPasses(b) > 1u && LmKvShardGatherViewWindow(&view, begin, begin + keys) != 0) )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		if ( LmLatentGatherPrefillLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
				LmKvShardGatherToAnyView(view), b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions, (float)K3_MLA_QK_SCALE,
				b->shard_partials_received_f32 + (uint64_t)rank * b->shard_partial_rank_stride, rows, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerMlaShardMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( K3LayerMlaShardReady(b, rows) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardMergeLaunchC(K3_KV_LORA_RANK, b->shard_partials_received_f32, b->shard_partial_rank_stride,
		b->kv_shard.degree, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), b->attention_out_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint64_t K3LayerMhaPartialStride(const K3LayerBuffers *b, uint32_t rows)
{
	const uint64_t floats = (uint64_t)rows * LmGqaShardRecordFloats(K3_MLA_HEADS, K3_V_HEAD_DIM, b->kv_shard.degree);
	return (floats + K3_MHA_PARTIAL_UNIT_FLOATS - 1u) / K3_MHA_PARTIAL_UNIT_FLOATS * K3_MHA_PARTIAL_UNIT_FLOATS;
}

static inline uint32_t K3LayerMhaReady(const K3LayerBuffers *b, uint32_t rows)
{
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	return b->shard_mha != 0u && b->mla_q_b_weight != 0 && b->mla_kv_b_key_full_weight != 0 && b->mla_kv_b_value_full_weight != 0 &&
		K3LayerMlaShardReady(b, rows) != 0u && b->shard_mha_keys != 0 && b->shard_mha_query_bf16 != 0 && b->shard_gather_send != 0 &&
		b->shard_gather_offset != 0 && b->shard_gather_context != 0 && heads * b->kv_shard.degree == K3_MLA_HEADS &&
		b->shard_query_rank_stride >= (uint64_t)rows * heads * K3_MHA_QK && b->shard_partial_rank_stride >= K3LayerMhaPartialStride(b, rows) &&
		b->shard_mha_keys_bytes >= (uint64_t)b->shard_gather_most_keys * K3_MHA_KEY_ELEMENTS * 2u ? 1u : 0u;
}

static inline int32_t K3LayerMhaUpC(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( K3LayerIndexed(b) != 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( K3RmsNorm(b->latent_bf16, b->mla_q_norm_weight, b->latent_bf16, rows, K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const int32_t status = K3ProjectC(b, b->latent_bf16, b->mla_q_b_weight, 0, b->query_bf16, rows, K3_Q_LORA_RANK,
		K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_MHA_QK, multiprocessors, stream);
	if ( status != LM_LAUNCH_OK ) return status;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_rms_norm_kv_shard_store_64(rows, 1u, 1u, 0u, 1u, stream, &b->cache_shard, b->kv_slot_bf16, b->mla_kv_a_norm_weight,
			b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, rows, (float)K3_LORA_RMS_EPSILON, (uint16_t *)0, 0u,
			K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_SLOT_BYTES) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	return LM_LAUNCH_OK;
}

static inline int32_t K3LayerMhaPartialsC(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	LmKvShardGatherView view;
	if ( K3LayerMhaReady(b, rows) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8((K3_MLA_HEADS * K3_MHA_QK + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
			b->shard_query_gathered_bf16, b->shard_mha_query_bf16, rows, heads * K3_MHA_QK, b->kv_shard.degree, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->shard_gather_list, b->shard_gather_offset, b->shard_gather_context, 1u,
			0u, LM_KV_SHARD_KEYS_ALL, b->shard_gather_most_keys, b->shard_gather_send, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, stream) != SPARK_GPU_SUCCESS ||
		K3LatentExpandPitchedLaunch(b->shard_gather_send, b->shard_gather_most_keys, (const uint16_t *)b->mla_kv_b_key_full_weight, K3_MLA_HEADS, b->shard_mha_keys, K3_MHA_KEY_ELEMENTS, K3_MHA_QK, stream) != SPARK_GPU_SUCCESS ||
		K3LatentRopeBroadcastLaunch(b->shard_gather_send, b->shard_gather_most_keys, K3_MLA_HEADS, b->shard_mha_keys, K3_MHA_KEY_ELEMENTS, K3_MHA_QK, K3_QK_NOPE_DIM, stream) != SPARK_GPU_SUCCESS ||
		K3LatentExpandPitchedLaunch(b->shard_gather_send, b->shard_gather_most_keys, (const uint16_t *)b->mla_kv_b_value_full_weight, K3_MLA_HEADS,
			b->shard_mha_keys + (uint64_t)K3_MLA_HEADS * K3_MHA_QK * 2u, K3_MHA_KEY_ELEMENTS, K3_V_HEAD_DIM, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	if ( LmKvShardGatherViewInitC(&view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, b->kv_shard, b->shard_mha_keys, b->shard_gather_offset, b->shard_gather_context) != 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmGqaShardPartialLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_MHA_KV_PAGE_BYTES, K3_MHA_KV_SLOT_BYTES, K3_MLA_HEADS, K3_MHA_QK, K3_V_HEAD_DIM,
		LmKvShardGatherToAnyView(view), b->shard_mha_query_bf16, K3_MLA_HEADS, b->sequence_of_row, b->context_length, b->positions,
		(float)K3_MLA_QK_SCALE, b->shard_partials_f32, K3LayerMhaPartialStride(b, rows), rows, stream, 0, 0u, 1u, 0u, b->fork_positions, b->slot_offsets) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMhaMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( K3LayerMhaReady(b, rows) == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmGqaShardMergeLaunchC(K3_V_HEAD_DIM, b->shard_partials_received_f32, K3LayerMhaPartialStride(b, rows),
		b->kv_shard.degree, K3_MLA_HEADS, b->kv_shard.rank, b->value_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaGatherMerge(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( b->shard_gather_direct != 0u && b->index_active != 0u ) return LM_LAUNCH_OK;
	const uint32_t exp = b->shard_gather_expanded != 0u ? 1u : 0u;
	if ( exp == 0u ? (K3LayerMlaShardReady(b, rows) == 0u || K3LayerMlaPasses(b) != 1u)
		: (K3LayerMlaExpandedReady(b, rows) == 0u || b->shard_gather_passes != 1u) )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardMergeLaunchC(exp != 0u ? K3_V_HEAD_DIM : K3_KV_LORA_RANK, b->shard_partials_received_f32, b->shard_partial_rank_stride,
		exp != 0u && b->shard_gather_direct == 0u ? b->kv_shard.degree : 1u, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS),
		exp != 0u ? b->value_bf16 : b->attention_out_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaShardFold(const K3LayerBuffers *b, uint32_t rows, uint32_t window, SparkGpuStream stream)
{
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	if ( K3LayerMlaGatherReady(b, rows) == 0u || K3LayerMlaPasses(b) <= 1u || window >= K3LayerMlaPasses(b) || b->shard_gather_running == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardFoldLaunchC(b->shard_gather_expanded != 0u ? K3_V_HEAD_DIM : K3_KV_LORA_RANK, b->shard_partials_received_f32,
		b->shard_partial_rank_stride, b->kv_shard.degree, heads, b->shard_gather_running, rows, window == 0u ? 1u : 0u, stream) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMlaShardFinish(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), exp = b->shard_gather_expanded != 0u ? 1u : 0u;
	const uint32_t dim = exp != 0u ? K3_V_HEAD_DIM : K3_KV_LORA_RANK;
	if ( K3LayerMlaGatherReady(b, rows) == 0u || K3LayerMlaPasses(b) <= 1u || b->shard_gather_running == 0 ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmLatentShardMergeLaunchC(dim, b->shard_gather_running, (uint64_t)rows * heads * LM_LATENT_SHARD_RECORD_FLOATS(dim),
		1u, heads, exp != 0u ? b->value_bf16 : b->attention_out_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerMoeSelect(const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, SparkGpuStream stream)
{
	const uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3_EXPERT_CELLS(b) && b->tp_sharded != 0u && b->expert_interleave != 0u && rows != 0u && packed_rows == rows * K3_TOP_K )
	{
		if ( rows == 1u )
			return K3Skl2_k3_topk_route_build_row1_256(1u, 1u, 1u, 0u, 1u, stream, b->router_logits, b->router_bias,
				b->route_expert, b->route_weight, b->route_fault, b->group_row_offset, b->route_packed_row, b->route_source_token,
				b->group_tile_prefix_w1, K3_EXPERTS, (float)K3_ROUTED_SCALE) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( packed_rows <= 65535u )
		{
			if ( LmTopkRouteLaunchC(rows, K3_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, K3_EXPERTS,
				b->route_expert, b->route_weight, b->router_bias, 0, (float)K3_ROUTED_SCALE, b->route_fault, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return K3Skl2_k3_route_build_fast_256(1u, 1u, 1u, 0u, 1u, stream, b->route_expert, packed_rows, K3_EXPERTS, K3_TOP_K,
				b->group_row_offset, b->route_packed_row, b->route_source_token, b->group_tile_prefix_w1) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
#endif
	if ( LmTopkRouteLaunchC(rows, K3_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, K3_EXPERTS,
		b->route_expert, b->route_weight, b->router_bias, 0, (float)K3_ROUTED_SCALE, b->route_fault, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LmRouteBuildC(K3_EXPERTS, b->route_expert, rows, packed_rows, K3_TOP_K, b->group_row_offset, b->route_packed_row,
		b->route_source_token, K3_EXPERT_INTERMEDIATE * 2u, moe_in, K3_LAYER_TILE_N, K3_LAYER_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
}

static inline int32_t K3LayerMoeRouteC(const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status;
	const uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	if ( (status = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream)) != LM_LAUNCH_OK ) return status;
	const uint32_t cells = K3_EXPERT_CELLS(b) ? 1u : 0u;
	const uint32_t experts = cells != 0u ? K3_EXPERTS / (K3_ROUTED_EXPERT_HIDDEN / moe_in) : K3_EXPERTS;
	const void *w = cells != 0u ? (const uint8_t *)b->router_weight + (uint64_t)b->tp_rank * experts * K3_HIDDEN * sizeof(uint16_t) : b->router_weight;
	float *out = cells != 0u ? K3_ROUTER_SLICE(b, rows) : b->router_logits;
	if ( (rows <= LM_SKINNY_ROWS_WIDE && b->prefill_wave == 0u) || b->row_invariant != 0u )
	{
		status = K3SkinnyRows(w, b->normed_bf16, (uint16_t *)0, out, rows, K3_HIDDEN, experts, 0u, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 router: the skinny kernel refused %u rows of %u x %u router; waves of up to %u rows and row-invariant waves run on it, "
				"so the router weight and the normed rows need 16-byte alignment\n", rows, experts, K3_HIDDEN, LM_SKINNY_ROWS_WIDE);
	}
	else
	{
		status = LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), b->normed_bf16, (uint16_t *)0, out, rows, K3_HIDDEN, experts, 0u, 0u, multiprocessors, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 router: the stream GEMM refused %u rows of %u x %u router; prefill waves run on it, so the operands need 16-byte alignment\n", rows, experts, K3_HIDDEN);
	}
	return (status != LM_LAUNCH_OK || cells != 0u) ? status : K3LayerMoeSelect(b, rows, packed_rows, stream);
}

static inline int32_t K3LayerSharedUpC(const K3LayerBuffers *b, uint32_t rows, uint16_t *intermediate, uint32_t multiprocessors, SparkGpuStream stream)
{
	const uint32_t w1_rows = K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u), ch = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->shared_w1_scale == 0 && w1_rows == ch * 2u && (ch & 1u) == 0u &&
		LmIsAligned16(b->shared_w1_weight) && LmIsAligned16(b->normed_bf16) && LmIsAligned16(intermediate) )
	{
		if ( (rows > 64u || b->prefill_wave != 0u) && b->row_invariant == 0u )
			return K3SharedW1SituPrefillMmaLaunch(b->shared_w1_weight, b->normed_bf16, intermediate, rows, ch, stream);
		if ( b->prefill_wave == 0u && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && b->row_invariant == 0u && b->gate_up_bf16 != 0 && (ch % 16u) == 0u )
			return K3SplitKOne(b->shared_w1_weight, 0, w1_rows, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 4u, intermediate, stream);
		if ( (rows <= 12u && b->prefill_wave == 0u) || b->row_invariant != 0u )
		{
			LmWeightPrefetchNote(stream, b->shared_w1_weight, (uint64_t)w1_rows * K3_HIDDEN * sizeof(uint16_t));
			return K3_ROW_DISPATCH_4(rows, K3Skl2_k3_shared_w1_situ_skinny_r1, K3Skl2_k3_shared_w1_situ_skinny_r4, K3Skl2_k3_shared_w1_situ_skinny_r8,
				K3Skl2_k3_shared_w1_situ_skinny_r12, ch, rows <= 8u ? 1u : (rows + 11u) / 12u, 1u, 0u, 1u, stream,
				b->shared_w1_weight, b->normed_bf16, intermediate, rows, K3_HIDDEN, ch, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA) == SPARK_GPU_SUCCESS
				? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
#endif
	const int32_t status = K3ProjectC(b, b->normed_bf16, b->shared_w1_weight, b->shared_w1_scale, b->gate_up_bf16, rows, K3_HIDDEN, w1_rows, multiprocessors, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	return NormSkl2_lm_situ_mul_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, intermediate, ch, (uint64_t)ch, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, 1u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3LayerSharedDownC(const K3LayerBuffers *b, uint32_t rows, const uint16_t *intermediate, uint32_t mps, SparkGpuStream stream)
{
	return K3ProjectAcc(b, intermediate, b->shared_w2_weight, b->shared_w2_scale, b->shared_out_bf16,
		b->tp_sharded != 0u ? (uint16_t *)0 : b->attnres_partial_bf16, rows, K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE), K3_HIDDEN, mps, stream);
}

static inline int32_t K3LayerMoeOutputC(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	int32_t status;
	const uint32_t in_dim = K3_RANK_DIM(b, routed_up_input, K3_ROUTED_EXPERT_HIDDEN);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->tp_sharded != 0u && b->routed_up_scale == 0 && (rows > 64u || b->prefill_wave != 0u) && b->row_invariant == 0u &&
		(in_dim % 32u) == 0u && LmIsAligned16(b->latent_bf16) && LmIsAligned16(b->routed_up_weight) && LmIsAligned16(b->hidden_bf16) )
		status = K3RoutedUpAddPrefillMmaLaunch(b->routed_up_weight, b->latent_bf16,
			K3CanFuseRoutedUpShared(b, rows) != 0u ? b->shared_out_bf16 : (const uint16_t *)0, b->hidden_bf16, rows, in_dim, K3_HIDDEN, stream);
	else
#endif
		status = K3ProjectAcc(b, b->latent_bf16, b->routed_up_weight, b->routed_up_scale, b->hidden_bf16,
			b->tp_sharded != 0u ? (uint16_t *)0 : b->attnres_partial_bf16, rows, in_dim, K3_HIDDEN, multiprocessors, stream);
	if ( status != LM_LAUNCH_OK || K3_EXPERT_CELLS(b) ) return status;
	status = K3LayerSharedUpC(b, rows, b->intermediate_bf16, multiprocessors, stream);
	return status != LM_LAUNCH_OK ? status : K3LayerSharedDownC(b, rows, b->intermediate_bf16, multiprocessors, stream);
}

static inline int32_t K3LayerMoeCellsC(const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream, uint32_t phase)
{
	const uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN), channels = b->expert_w1_output / 2u;
	if ( b->tp_sharded == 0u || b->expert_interleave == 0u || b->expert_w2_input != channels ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( phase == 0u ) return K3ProjectC(b, b->normed_bf16, b->routed_down_weight, b->routed_down_scale, b->latent_bf16, rows, K3_HIDDEN, slice, multiprocessors, stream);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( b->expert_tile_k == LM_SKINNY_CELL_TILE_K && b->group_tile_prefix_w1 != 0 && packed_rows <= 65535u && packed_rows == rows * K3_TOP_K &&
		(channels % LM_SKINNY_CELL_TILE_K) == 0u && LmSkinnyAligned(b->expert_w1_weight) != 0u && LmSkinnyAligned(b->expert_w2_weight) != 0u &&
		LmSkinnyAligned(b->latent_full_bf16) != 0u && LmSkinnyAligned(b->gate_up_bf16) != 0u &&
		LmSkinnyAligned(b->intermediate_bf16) != 0u && LmSkinnyAligned(b->latent_bf16) != 0u )
	{
		if ( (rows > LM_SKINNY_ROWS_WIDE || b->prefill_wave != 0u) && b->row_invariant == 0u && (channels % (LM_SKINNY_CELL_NEURONS * 4u)) == 0u )
			return K3MoeCellsMmaFastLaunch(b->expert_w1_weight, b->expert_w2_weight, b->latent_full_bf16, b->gate_up_bf16, b->intermediate_bf16,
				b->latent_bf16, b->group_row_offset, b->route_source_token, b->route_packed_row, b->route_weight, b->group_tile_prefix_w1, rows, packed_rows, channels, stream);
		if ( ((rows <= LM_SKINNY_ROWS_WIDE && b->prefill_wave == 0u) || b->row_invariant != 0u) && (channels % LM_SKINNY_CELL_NEURONS) == 0u )
			return K3MoeCellsSkinnyFastLaunch(b->expert_w1_weight, b->expert_w2_weight, b->latent_full_bf16, b->gate_up_bf16, b->intermediate_bf16,
				b->latent_bf16, b->group_row_offset, b->route_expert, b->route_source_token, b->route_packed_row, b->route_weight, b->group_tile_prefix_w1, rows, packed_rows, channels, stream);
	}
#endif
	const uint32_t mma = (rows > LM_SKINNY_ROWS_WIDE || b->prefill_wave != 0u) && b->row_invariant == 0u ? 1u : 0u;
	int32_t status = mma != 0u
		? LmCellMmaExperts(b->expert_w1_weight, b->latent_full_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, K3_EXPERTS, packed_rows, 0u, K3_ROUTED_EXPERT_HIDDEN, b->expert_w1_output, b->expert_tile_k, stream)
		: LmSkinnyCellExperts(b->expert_w1_weight, b->latent_full_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, K3_EXPERTS, packed_rows, rows, 0u, K3_ROUTED_EXPERT_HIDDEN, b->expert_w1_output, b->expert_tile_k, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( NormSkl2_lm_situ_mul_pdl(packed_rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, channels, (uint64_t)channels, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	status = mma != 0u
		? LmCellMmaExperts(b->expert_w2_weight, b->intermediate_bf16, b->gate_up_bf16, b->group_row_offset, 0, K3_EXPERTS, packed_rows, 1u, channels, K3_ROUTED_EXPERT_HIDDEN, b->expert_tile_k, stream)
		: LmSkinnyCellExperts(b->expert_w2_weight, b->intermediate_bf16, b->gate_up_bf16, b->group_row_offset, 0, K3_EXPERTS, packed_rows, rows, 1u, channels, K3_ROUTED_EXPERT_HIDDEN, b->expert_tile_k, stream);
	if ( status != LM_LAUNCH_OK ) return status;
	return NormSkl2_lm_moe_finalize_pdl(K3VecGrid2(K3_ROUTED_EXPERT_HIDDEN, b->gate_up_bf16, b->latent_bf16), LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
		b->gate_up_bf16, b->route_packed_row, b->route_weight, b->latent_bf16, rows, K3_TOP_K, K3_ROUTED_EXPERT_HIDDEN) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3ExpertGemmDispatch(const K3LayerBuffers *b, const void *weight, const uint16_t *act, uint32_t *tile_prefix,
	const uint32_t *src_map, uint32_t src_rows, uint32_t packed_rows, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t is_w2,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( K3ExpertCellKernel(b, in_dim, out_dim) != 0u )
	{
		const int32_t st = LmSkinnyCellExperts(weight, act, b->gate_up_bf16, b->group_row_offset, src_map, K3_EXPERTS, packed_rows, rows, is_w2, in_dim, out_dim, b->expert_tile_k, stream);
		if ( st == LM_LAUNCH_ERR_SHAPE ) { if ( is_w2 == 0u ) K3_EXPERT_CELL_REFUSE("w1", rows, packed_rows, out_dim, in_dim); else K3_EXPERT_CELL_REFUSE("w2", rows, packed_rows, out_dim, in_dim); }
		return st;
	}
	LmGemmArguments gemm;
	memset(&gemm, 0, sizeof(gemm));
	gemm.scale_a = LmScaleTensorNone(); gemm.scale_b = LmScaleTensorNone();
	gemm.group_row_offset = b->group_row_offset; gemm.group_tile_prefix = tile_prefix;
	gemm.prefix_built = 1u; gemm.output_bf16 = b->gate_up_bf16;
	gemm.source_row_map = src_map; gemm.source_row_count = src_rows;
	if ( b->expert_interleave != 0u )
		return LmGemmLaunchAsymmetricC(LM_FMT_BF16, LM_FMT_MXFP4, K3_LAYER_TILE_N, b->expert_tile_k == 32u ? 32u : 128u, K3_LAYER_STAGES,
			is_w2 == 0u ? 1u : 0u, SPARK_ACTIVATION_CODEC_NONE, 1u, &gemm, act, weight, packed_rows, rows, K3_TOP_K, K3_EXPERTS, in_dim, out_dim, multiprocessors, 1u, stream);
	return LmGemmWeightOnlyLaunchModeC(LM_FMT_MXFP4, K3_LAYER_TILE_N, K3_LAYER_STAGES, is_w2 == 0u ? 1u : 0u, SPARK_ACTIVATION_CODEC_NONE,
		&gemm, act, weight, packed_rows, rows, K3_TOP_K, K3_EXPERTS, in_dim, out_dim, multiprocessors, 1u, stream);
}

static inline int32_t K3LayerMoeWeightedC(const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream, uint32_t phase)
{
	const uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	if ( K3_EXPERT_CELLS(b) && phase < 2u ) return K3LayerMoeCellsC(b, rows, packed_rows, multiprocessors, stream, phase);
	if ( phase == 0u )
	{
		const int32_t st = K3ProjectC(b, b->normed_bf16, b->routed_down_weight, b->routed_down_scale, b->latent_bf16, rows, K3_HIDDEN, moe_in, multiprocessors, stream);
		return st != LM_LAUNCH_OK ? st : K3ExpertGemmDispatch(b, b->expert_w1_weight, b->latent_bf16, b->group_tile_prefix_w1,
			b->route_source_token, rows, packed_rows, rows, moe_in, K3_EXPERT_INTERMEDIATE * 2u, 0u, multiprocessors, stream);
	}
	if ( phase == 2u )
	{
		if ( b->tp_sharded == 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
		LmWeightPrefetchNote(stream, b->routed_norm_weight, (uint64_t)K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t));
#endif
#if defined(LM_GPU_LAUNCH_ACTIVE)
		if ( K3Skl2_k3_rms_norm_slice_256(rows, 1u, 1u, 0u, 1u, stream, b->latent_full_bf16, b->routed_norm_weight, b->latent_bf16,
			K3_ROUTED_EXPERT_HIDDEN, b->tp_rank * moe_in, moe_in, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
		return K3LayerMoeOutputC(b, rows, multiprocessors, stream);
	}
	if ( NormSkl2_lm_situ_mul_pdl(packed_rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16,
		K3_EXPERT_INTERMEDIATE, (uint64_t)K3_EXPERT_INTERMEDIATE, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const int32_t st = K3ExpertGemmDispatch(b, b->expert_w2_weight, b->intermediate_bf16, b->group_tile_prefix_w2,
		0, 0u, packed_rows, rows, K3_EXPERT_INTERMEDIATE, moe_in, 1u, multiprocessors, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_moe_finalize_pdl(K3VecGrid2(moe_in, b->gate_up_bf16, b->latent_bf16), LmLaunchGridRows(rows), 1u, 0u, 1u, stream,
		b->gate_up_bf16, b->route_packed_row, b->route_weight, b->latent_bf16, rows, K3_TOP_K, moe_in) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( b->tp_sharded != 0u )
	{
		if ( moe_in == 0u || K3_ROUTED_EXPERT_HIDDEN % moe_in != 0u || b->tp_rank >= K3_ROUTED_EXPERT_HIDDEN / moe_in )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return LM_LAUNCH_OK;
	}
	if ( K3RmsNorm(b->latent_bf16, b->routed_norm_weight, b->latent_bf16, rows, moe_in, moe_in, K3_RMS_EPSILON, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3LayerMoeOutputC(b, rows, multiprocessors, stream);
}

static inline int32_t K3LayerLatentMoeC(const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream, uint32_t phase)
{
	int32_t status;
	if ( phase == 0u )
	{
		if ( K3_EXPERT_CELLS(b) && b->tp_sharded != 0u && b->expert_interleave != 0u &&
			b->expert_w2_input == b->expert_w1_output / 2u && b->routed_down_scale == 0 )
		{
			const uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
			const uint32_t experts = K3_EXPERTS / (K3_ROUTED_EXPERT_HIDDEN / slice);
			const uint8_t *rslice = (const uint8_t *)b->router_weight + (uint64_t)b->tp_rank * experts * K3_HIDDEN * sizeof(uint16_t);
#if defined(LM_GPU_LAUNCH_ACTIVE)
			if ( (rows > 64u || b->prefill_wave != 0u) && b->row_invariant == 0u &&
				LmIsAligned16(b->routed_down_weight) && LmIsAligned16(rslice) && LmIsAligned16(b->normed_bf16) &&
				LmIsAligned16(b->latent_bf16) && LmIsAligned16(K3_ROUTER_SLICE(b, rows)) && (slice & 1u) == 0u && (experts & 1u) == 0u )
			{
				if ( (status = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream)) != LM_LAUNCH_OK ) return status;
				return K3MoeDownRoutePrefillMmaLaunch(b->routed_down_weight, rslice, b->normed_bf16, b->latent_bf16, K3_ROUTER_SLICE(b, rows), rows, slice, experts, stream);
			}
#endif
			if ( rows <= 64u || b->row_invariant != 0u )
			{
				if ( (status = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream)) != LM_LAUNCH_OK ) return status;
#if defined(LM_GPU_LAUNCH_ACTIVE)
				if ( b->prefill_wave == 0u && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u && b->row_invariant == 0u && b->gate_up_bf16 != 0 &&
					LmIsAligned16(b->routed_down_weight) && LmIsAligned16(rslice) && LmIsAligned16(b->normed_bf16) && (slice & 1u) == 0u && (experts & 1u) == 0u )
				{
					K3SplitKTarget st[2];
					memset(st, 0, sizeof(st));
					st[0].weight = (const uint8_t *)b->routed_down_weight; st[0].out_bf16 = b->latent_bf16; st[0].n = slice; st[0].stride = slice;
					st[1].weight = rslice; st[1].out_f32 = K3_ROUTER_SLICE(b, rows); st[1].n = experts; st[1].stride = experts;
					return K3SplitKMmaLaunch(st, 2u, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 8u, (uint16_t *)0, stream);
				}
#endif
				if ( rows <= LM_SKINNY_ROWS_WIDE || b->row_invariant != 0u )
				{
					LmSkinnyDenseTarget t[2];
					K3SkinnyTargetSet(&t[0], b->routed_down_weight, b->latent_bf16, 0, slice, slice, 0u);
					K3SkinnyTargetSet(&t[1], rslice, 0, K3_ROUTER_SLICE(b, rows), experts, experts, 0u);
#if defined(LM_GPU_LAUNCH_ACTIVE)
					status = rows > LM_SKINNY_ROWS_WIDE && b->row_invariant != 0u ? K3ExactSplitMultiLaunch(t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream) :
						LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#else
					status = LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream, b->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#endif
					if ( status == LM_LAUNCH_ERR_SHAPE )
						LM_LAUNCH_REFUSE("k3 moe route+down: the multi-target skinny kernel refused %u rows; waves of up to %u rows and row-invariant waves "
							"run on it, so the weights and activation need 16-byte alignment\n", rows, LM_SKINNY_ROWS_WIDE);
					return status;
				}
			}
		}
		if ( (status = K3LayerMoeRouteC(b, rows, packed_rows, multiprocessors, stream)) != LM_LAUNCH_OK ) return status;
	}
	return K3LayerMoeWeightedC(b, rows, packed_rows, multiprocessors, stream, phase);
}

static inline int32_t K3LayerDenseMlpBodyC(const K3LayerBuffers *b, uint32_t rows, uint16_t *destination, uint32_t multiprocessors, SparkGpuStream stream)
{
	const uint32_t mid = K3_RANK_DIM(b, dense_down_input, K3_DENSE_INTERMEDIATE);
	const int32_t st = K3ProjectC(b, b->normed_bf16, b->dense_gate_up_weight, b->dense_gate_up_scale, b->gate_up_bf16, rows, K3_HIDDEN,
		K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u), multiprocessors, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_situ_mul_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, mid, (uint64_t)mid, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3ProjectAcc(b, b->intermediate_bf16, b->dense_down_weight, b->dense_down_scale, destination,
		b->tp_sharded != 0u ? (uint16_t *)0 : b->attnres_partial_bf16, rows, mid, K3_HIDDEN, multiprocessors, stream);
}

static inline int32_t K3LayerDenseMlpC(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	const int32_t st = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream);
	return st != LM_LAUNCH_OK ? st : K3LayerDenseMlpBodyC(b, rows, b->hidden_bf16, mps, stream);
}

static inline int32_t K3Head(const K3LayerBuffers *b, const void *head_norm_weight, const void *head_weight,
	const uint32_t *token_ids, uint32_t vocabulary, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t tiles = (vocabulary + K3_HEAD_TILE - 1u) / K3_HEAD_TILE;
	if ( NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->hidden_bf16, (const uint16_t *)0,
			head_norm_weight, (uint16_t *)0, b->normed_bf16, K3_HIDDEN, K3_HIDDEN, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
		LmHeadCandidateC(1u, tiles, rows, stream, b->normed_bf16, (const uint16_t *)head_weight, token_ids,
			b->head_candidate_score, b->head_candidate_token, K3_HIDDEN, vocabulary) != SPARK_GPU_SUCCESS ||
		LmHeadCommitC(1u, rows, stream, b->head_candidate_score, b->head_candidate_token, tiles, b->output_token, b->output_score) != SPARK_GPU_SUCCESS ||
		SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t K3ProjectionShapeFits(const char *name, uint32_t in_dim, uint32_t out_dim)
{
	if ( in_dim == 0u || out_dim == 0u || in_dim % K3_TILED_INPUT_MULTIPLE != 0u )
		LM_LAUNCH_REFUSE("k3 projection %s: this rank's %u x %u slice has an input that is not a nonzero multiple of %u, so neither the skinny "
			"kernel nor a prefill GEMM can run it; reshard the pack\n", name, out_dim, in_dim, K3_TILED_INPUT_MULTIPLE);
	if ( in_dim % K3_STREAM_INPUT_MULTIPLE == 0u && out_dim % 2u != 0u )
		LM_LAUNCH_REFUSE("k3 projection %s: this rank's %u x %u slice takes the stream GEMM for prefill, which needs an even output; reshard the pack\n",
			name, out_dim, in_dim);
	return LM_LAUNCH_OK;
}

static inline int32_t K3ProjectionShapes(const K3LayerBuffers *b)
{
	K3_LAYER_ASSERT(K3_HIDDEN % K3_STREAM_INPUT_MULTIPLE == 0u && K3_Q_LORA_RANK % K3_STREAM_INPUT_MULTIPLE == 0u &&
		K3_KDA_KEY_DIM % K3_STREAM_INPUT_MULTIPLE == 0u && K3_KDA_KEY_DIM % 2u == 0u && K3_Q_LORA_RANK % 2u == 0u &&
		K3_MLA_KV_A_DIM % 2u == 0u && K3_INDEX_DIM % 2u == 0u && K3_INDEX_QUERY % 2u == 0u && K3_INDEX_HEADS % 2u == 0u,
		"stream GEMM shape invariants");
	const struct { const char *name; uint32_t in_dim, out_dim; } shapes[] = {
		{ "kda_qkv_beta", K3_HIDDEN, K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS) },
		{ "kda_gate", K3_HIDDEN, K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM) },
		{ "kda_decay_up", K3_KDA_KEY_DIM, K3_RANK_DIM(b, kda_decay_up_rows, K3_KDA_QK_DIM) },
		{ "kda_out", K3_RANK_DIM(b, kda_out_input, K3_KDA_V_DIM), K3_HIDDEN },
		{ "mla_q_up", K3_Q_LORA_RANK, K3_RANK_DIM(b, mla_q_up_rows, K3_MLA_Q_DIM) },
		{ "mla_gate", K3_HIDDEN, K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM) },
		{ "mla_out", K3_RANK_DIM(b, mla_out_input, K3_MLA_OUT_DIM), K3_HIDDEN },
		{ "mla_q_b", K3_Q_LORA_RANK, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_MHA_QK },
		{ "shared_w1", K3_HIDDEN, K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u) },
		{ "shared_w2", K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE), K3_HIDDEN },
		{ "routed_up", K3_RANK_DIM(b, routed_up_input, K3_ROUTED_EXPERT_HIDDEN), K3_HIDDEN },
		{ "routed_down", K3_HIDDEN, K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN) },
		{ "dense_gate_up", K3_HIDDEN, K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u) },
		{ "dense_down", K3_RANK_DIM(b, dense_down_input, K3_DENSE_INTERMEDIATE), K3_HIDDEN }
	};
	for ( uint32_t i = 0u; i < sizeof(shapes) / sizeof(shapes[0]); i++ )
	{
		const int32_t st = K3ProjectionShapeFits(shapes[i].name, shapes[i].in_dim, shapes[i].out_dim);
		if ( st != LM_LAUNCH_OK ) return st;
	}
	return LM_LAUNCH_OK;
}
