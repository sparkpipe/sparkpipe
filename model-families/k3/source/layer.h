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

typedef struct K3IndexCandidate {
	uint32_t x;
	uint32_t y;
} K3IndexCandidate;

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

K3_LAYER_ASSERT(K3_KDA_QK_L2NORM == 1u && K3_KDA_A_LOG_SOURCE_HEADS == 128u && K3_KDA_HEADS == 96u,
	"kda kernel contract");
K3_LAYER_ASSERT(K3_KDA_QKVB_BETA_OFFSET + K3_KDA_HEADS == K3_KDA_QKVB_FUSED_ROWS &&
	K3_KDA_GATE_DOWN_OFFSET + K3_KDA_KEY_DIM == K3_KDA_DECAY_GATE_DOWN_FUSED_ROWS, "fused kda offsets");
K3_LAYER_ASSERT(K3_KDA_HEADS == K3_MLA_HEADS && K3_LAYERS % 4u == 1u &&
	K3_HIDDEN % 256u == 0u && K3_KDA_KEY_DIM % 128u == 0u && K3_KDA_V_DIM % 256u == 0u &&
	K3_Q_LORA_RANK % 256u == 0u && K3_MLA_OUT_DIM % 256u == 0u && K3_ROUTED_EXPERT_HIDDEN % 256u == 0u &&
	K3_EXPERT_INTERMEDIATE % 256u == 0u && K3_SHARED_INTERMEDIATE % 256u == 0u && K3_DENSE_INTERMEDIATE % 256u == 0u,
	"k3 projection dimensions");
K3_LAYER_ASSERT(sizeof(LmKvShardView) == 56u && alignof(LmKvShardView) == 8u,
	"LmKvShardView layout matches skl2 blob[56, 8]");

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
	const void *mla_index_query_weight, *mla_index_key_weight, *mla_index_head_weight,
	*mla_index_norm_weight, *mla_index_norm_bias;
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
#define K3_ROUTER_SLICE(b, rows) \
	((float *)((b)->latent_bf16 + (uint64_t)(rows) * K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN)))
#define K3_EXPERT_CELL_REFUSE(name, rows, pairs, outputs, inputs) \
	LM_LAUNCH_REFUSE("k3 experts: the cell kernel refused " name " for %u rows (%u routed pairs, %u x %u); " \
		"a pack interleaved in %u-deep tiles runs its experts on it when the input is a multiple of %u and " \
		"the output of %u, so the weights and activation need 16-byte alignment and the route tables must " \
		"be bound\n", (rows), (pairs), (outputs), (inputs), LM_SKINNY_CELL_TILE_K, LM_SKINNY_CELL_TILE_K, \
		LM_SKINNY_CELL_NEURONS)

static inline uint32_t K3VecGrid3(uint32_t dim, const void *a, const void *b, const void *c)
{
	if ( !(dim & 7u) && !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & 15u) )
		return LmVecBlocksC(dim, K3_LAYER_THREADS);
	return (dim + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS;
}

#include "model-families/k3/source/k3_layer_proj.h"

#if defined(LM_GPU_LAUNCH_ACTIVE)
static inline int32_t K3KdaProjFast(
	const K3LayerBuffers *b, uint32_t rows, uint32_t decay, SparkGpuStream stream)
{
	uint32_t rh = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	uint32_t rqk = rh * K3_KDA_KEY_DIM, rv = rh * K3_KDA_VALUE_DIM;
	uint32_t qr = K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS);
	uint32_t gr = K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM);
	uint32_t ok = (rows > LM_SKINNY_ROWS_WIDE || b->prefill_wave) && !b->row_invariant &&
		LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->kda_qkv_beta_weight) &&
		LmIsAligned16(b->kda_gate_weight) && (!decay || LmIsAligned16(b->kda_decay_down_weight)) &&
		!((rqk | rv | rh) & 1u);
	if ( !ok )
		return -999;
	uint32_t dr = decay ? K3_KDA_KEY_DIM : 0u;
	K3KdaProjMmaArgs mma = {
		b->kda_qkv_beta_weight, b->kda_gate_weight, b->kda_decay_down_weight, b->normed_bf16,
		b->query_bf16, b->key_bf16, b->value_bf16, b->kda_beta_logit, b->gate_bf16, b->latent_bf16,
		b->replay_conv_q, b->replay_conv_q ? b->replay_conv_k : 0, b->replay_conv_q ? b->replay_conv_v : 0,
		rows, qr, gr, dr, rqk, rv, rh, 0u, 0u
	};
	if ( rows > 64u || b->prefill_wave )
	{
		mma.tiles_qkvb = (qr + 127u) / 128u;
		mma.tiles_gate = (gr + 127u) / 128u;
		return K3KdaProjMma(&mma, stream);
	}
	mma.tiles_qkvb = (qr + 63u) / 64u;
	mma.tiles_gate = (gr + 63u) / 64u;
	uint32_t tiles = mma.tiles_qkvb + mma.tiles_gate + (dr + 63u) / 64u;
	LmWeightPrefetchNote(stream, b->kda_qkv_beta_weight, (uint64_t)qr * K3_HIDDEN * sizeof(uint16_t));
	LmWeightPrefetchNote(stream, b->kda_gate_weight, (uint64_t)gr * K3_HIDDEN * sizeof(uint16_t));
	if ( decay )
		LmWeightPrefetchNote(stream, b->kda_decay_down_weight, (uint64_t)dr * K3_HIDDEN * sizeof(uint16_t));
	return (rows <= 32u ? K3Skl2_k3_kda_proj_mma_32x64 : K3Skl2_k3_kda_proj_mma_64x64)(
			tiles, 1u, 1u, 0u, 1u, stream, &mma, K3_HIDDEN) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#endif

static inline int32_t K3KdaProjSkinny(
	const K3LayerBuffers *b, uint32_t rows, uint32_t decay, SparkGpuStream stream)
{
	uint32_t qr = K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS);
	uint32_t gr = K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM);
	LmSkinnyDenseTarget t[3];
	K3SkinnyTargetSet(&t[0], b->kda_qkv_beta_weight, b->fused_qkvb_bf16, 0, qr, qr, 0u);
	K3SkinnyTargetSet(&t[1], b->kda_gate_weight, b->gate_bf16, 0, gr, gr, 0u);
	K3SkinnyTargetSet(&t[2], b->kda_decay_down_weight, b->latent_bf16, 0, K3_KDA_KEY_DIM, K3_KDA_KEY_DIM, 0u);
	int32_t s = LmSkinnyDenseMultiC(LM_FMT_BF16, t, decay ? 3u : 2u, b->normed_bf16,
		rows, K3_HIDDEN, stream, b->row_invariant, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
	if ( s == LM_LAUNCH_ERR_SHAPE )
		LM_LAUNCH_REFUSE("k3 kda projection: the multi-target skinny kernel refused %u rows; "
			"waves of up to %u rows and row-invariant waves run on it, "
			"so the weights and activation need 16-byte alignment\n", rows, LM_SKINNY_ROWS_WIDE);
	return s;
}

static inline int32_t K3KdaProject(
	const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream, uint32_t decay)
{
	uint32_t rh = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	uint32_t qr = K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS);
	uint32_t gr = K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM);
	if ( b->kda_state_bf16 != 0u || b->tp_rank * rh + rh > K3_KDA_HEADS )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	int32_t fast = K3KdaProjFast(b, rows, decay, stream);
	if ( fast != -999 )
		return fast;
#endif
	int32_t s;
	if ( (rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant )
		s = K3KdaProjSkinny(b, rows, decay, stream);
	else
	{
		s = K3ProjectC(b, b->normed_bf16, b->kda_qkv_beta_weight, 0, b->fused_qkvb_bf16, rows, K3_HIDDEN, qr, mps, stream);
		if ( s == LM_LAUNCH_OK && decay )
			s = K3ProjectC(b, b->normed_bf16, b->kda_decay_down_weight, 0,
				b->latent_bf16, rows, K3_HIDDEN, K3_KDA_KEY_DIM, mps, stream);
		if ( s == LM_LAUNCH_OK )
			s = K3ProjectC(b, b->normed_bf16, b->kda_gate_weight, 0, b->gate_bf16, rows, K3_HIDDEN, gr, mps, stream);
	}
	if ( s != LM_LAUNCH_OK )
		return s;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint16_t *rk = b->replay_conv_q ? b->replay_conv_k : 0, *rv = b->replay_conv_q ? b->replay_conv_v : 0;
	if ( K3Skl2_k3_split_fused_proj_256(rows, 1u, 1u, 0u, 1u, stream, b->fused_qkvb_bf16,
				b->query_bf16, b->key_bf16, b->value_bf16, b->kda_beta_logit, b->replay_conv_q,
				rk, rv, rows, rh * K3_KDA_KEY_DIM, rh * K3_KDA_VALUE_DIM, rh, qr) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#endif
	return LM_LAUNCH_OK;
}
#define K3LayerKdaProjectC K3KdaProject

#define K3_KDA_PREP_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, \
	uint32_t commit, uint32_t mps, SparkGpuStream stream

static inline int32_t K3KdaPrepare(K3_KDA_PREP_SIG)
{
	uint32_t rh = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS), hb = b->tp_rank * rh;
	uint32_t rqk = rh * K3_KDA_KEY_DIM, rv = rh * K3_KDA_VALUE_DIM;
	uint32_t bad_rep = b->parent_rows && (!b->replay_conv_q || !b->replay_conv_k || !b->replay_conv_v);
	if ( b->kda_state_bf16 != 0u || hb + rh > K3_KDA_HEADS || bad_rep )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	uint16_t *cq = b->parent_rows ? b->replay_conv_q : b->query_bf16;
	uint16_t *ck = b->parent_rows ? b->replay_conv_k : b->key_bf16;
	uint16_t *cv = b->parent_rows ? b->replay_conv_v : b->value_bf16;
	const LmCausalConvStreamsC conv = {
		{ b->kda_q_window, b->kda_k_window, b->kda_v_window }, { cq, ck, cv },
		{ b->kda_q_conv_weight, b->kda_k_conv_weight, b->kda_v_conv_weight },
		{ b->query_bf16, b->key_bf16, b->value_bf16 }, { rqk, rqk, rv }
	};
	if ( LmCausalConvStreamsLaunchC(K3_KDA_CONV_KERNEL, LM_CONV_SWISH, 1u, &conv, b->kda_state_index,
				b->sequence_row_begin, 0, sequences, commit, b->sequence_row_indices,
				rows, stream, b->parent_rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	float *retention = b->replay_retention != 0 ? b->replay_retention : b->kda_retention;
	float *write_gate = b->replay_write_gate != 0 ? b->replay_write_gate : b->kda_write_gate_out;
	int32_t s = K3ProjectC(b, b->latent_bf16, b->kda_decay_up_weight, 0, b->decay_logit_bf16,
		rows, K3_KDA_KEY_DIM, K3_RANK_DIM(b, kda_decay_up_rows, K3_KDA_QK_DIM), mps, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_kda_prep_finish_128((rows * rh + 3u) / 4u, 1u, 1u, 0u, 1u, stream, b->query_bf16, b->key_bf16,
				b->decay_logit_bf16, b->kda_decay_bias + (uint64_t)hb * K3_KDA_KEY_DIM,
				b->kda_head_log_scale + hb, b->kda_beta_logit, retention, write_gate,
				rh, K3_KDA_GATE_LOWER_BOUND, K3_RMS_EPSILON, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)retention;
	(void)write_gate;
#endif
	return LM_LAUNCH_OK;
}
#define K3LayerKdaPrepareC K3KdaPrepare

static inline int32_t K3KdaInputs(K3_KDA_PREP_SIG)
{
	int32_t s = K3KdaProject(b, rows, mps, stream, 1u);
	return s == LM_LAUNCH_OK ? K3KdaPrepare(b, rows, sequences, commit, mps, stream) : s;
}
#define K3LayerKdaInputsC K3KdaInputs

#define K3_KDA_RECUR_SIG \
	const K3LayerBuffers *b, const uint16_t *value_bf16, uint16_t *output_bf16, \
	uint32_t rows, uint32_t sequences, uint32_t commit, SparkGpuStream stream

static inline int32_t K3LayerKdaRecur(K3_KDA_RECUR_SIG)
{
	uint32_t heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	const float *ret = b->replay_retention ? b->replay_retention : b->kda_retention;
	const float *wg = b->replay_write_gate ? b->replay_write_gate : b->kda_write_gate_out;
	uint32_t bad_snap = (b->state_loads || b->state_saves) &&
		(!b->state_loads || !b->state_saves || !b->kda_snapshots || commit);
	if ( b->kda_state_bf16 != 0u || bad_snap )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmDeltaRuleLaunchC(K3_KDA_VALUE_DIM, rows, b->kda_state_pool,
			(uint32_t)K3_KDA_RANK_STATE_SLOT_BYTES(heads, 0u), b->kda_state_index,
			b->sequence_row_begin, 0, b->query_bf16, b->key_bf16, value_bf16, ret, wg, output_bf16,
			heads, 1u, sequences, commit, b->sequence_row_indices, stream,
			b->state_loads, b->state_saves, b->kda_snapshots) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3KdaGate(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t rh = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	if ( K3Skl2_k3_kda_norm_gate_128((rows * rh + 3u) / 4u, 1u, 1u, 0u, 1u, stream,
				b->attention_out_bf16, b->gate_bf16, b->kda_out_norm_weight,
				rh, K3_RMS_EPSILON, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)rh;
	(void)rows;
	(void)stream;
#endif
	return LM_LAUNCH_OK;
}
#define K3LayerKdaGate K3KdaGate

#define K3_KDA_FINISH_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint16_t *dst, \
	uint16_t *acc, uint32_t mps, SparkGpuStream stream

static inline int32_t K3KdaFinish(K3_KDA_FINISH_SIG)
{
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t fast = b->tp_sharded && !b->kda_out_scale &&
		K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS) == 6u &&
		K3_RANK_DIM(b, kda_out_input, K3_KDA_V_DIM) == 6u * K3_KDA_VALUE_DIM &&
		((rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant) &&
		LmIsAligned16(b->kda_out_weight) && LmIsAligned16(dst);
	if ( fast )
	{
		LmWeightPrefetchNote(stream, b->kda_out_weight, (uint64_t)K3_HIDDEN * 6u * K3_KDA_VALUE_DIM * sizeof(uint16_t));
		return K3_ROW_DISPATCH_4(rows, K3Skl2_k3_kda_norm_gate_out_r1, K3Skl2_k3_kda_norm_gate_out_r4,
				K3Skl2_k3_kda_norm_gate_out_r8, K3Skl2_k3_kda_norm_gate_out_r16, K3_HIDDEN / 32u,
				(rows + 15u) / 16u, 1u, 0u, 1u, stream, b->attention_out_bf16, b->gate_bf16,
				b->kda_out_norm_weight, b->kda_out_weight, dst, rows, K3_HIDDEN, K3_RMS_EPSILON) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	int32_t s = K3KdaGate(b, rows, stream);
	return s != LM_LAUNCH_OK ? s : K3ProjectAcc(b, b->attention_out_bf16, b->kda_out_weight, b->kda_out_scale,
		dst, b->tp_sharded ? 0 : acc, rows, K3_RANK_DIM(b, kda_out_input, K3_KDA_V_DIM), K3_HIDDEN, mps, stream);
}

#define K3_KDA_BODY_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit, \
	uint16_t *dst, uint16_t *acc, uint32_t mps, SparkGpuStream stream

static inline int32_t K3KdaBody(K3_KDA_BODY_SIG)
{
	int32_t s = K3KdaInputs(b, rows, sequences, commit, mps, stream);
	if ( s == LM_LAUNCH_OK )
		s = K3LayerKdaRecur(b, b->value_bf16, b->attention_out_bf16, rows, sequences, commit, stream);
	return s == LM_LAUNCH_OK ? K3KdaFinish(b, rows, dst, acc, mps, stream) : s;
}
#define K3LayerKdaBodyC K3KdaBody

#define K3_KDA_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, \
	uint32_t commit, uint16_t *acc, uint32_t mps, SparkGpuStream stream

static inline int32_t K3LayerKdaC(K3_KDA_SIG)
{
	uint32_t rh = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	if ( b->kda_state_bf16 != 0u || b->tp_rank * rh + rh > K3_KDA_HEADS )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( K3EnsureNormed(b, b->attn_norm_weight, rows, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3KdaBody(b, rows, sequences, commit, b->hidden_bf16, acc, mps, stream);
}

#include "model-families/k3/source/k3_layer_mla.h"
#include "model-families/k3/source/k3_layer_mla_gather.h"

static inline int32_t K3MoeSelect(
	const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, SparkGpuStream stream)
{
	uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t fast = K3_EXPERT_CELLS(b) && b->tp_sharded && b->expert_interleave &&
		rows && packed_rows == rows * K3_TOP_K;
	if ( fast )
	{
		if ( rows == 1u )
			return K3Skl2_k3_topk_route_build_row1_256(1u, 1u, 1u, 0u, 1u, stream, b->router_logits,
					b->router_bias, b->route_expert, b->route_weight, b->route_fault, b->group_row_offset,
					b->route_packed_row, b->route_source_token, b->group_tile_prefix_w1,
					K3_EXPERTS, K3_ROUTED_SCALE) == SPARK_GPU_SUCCESS
				? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( packed_rows <= 65535u )
		{
			if ( LmTopkRouteLaunchC(rows, K3_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits,
						K3_EXPERTS, b->route_expert, b->route_weight, b->router_bias,
						0, K3_ROUTED_SCALE, b->route_fault, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return K3Skl2_k3_route_build_fast_256(1u, 1u, 1u, 0u, 1u, stream, b->route_expert,
					packed_rows, K3_EXPERTS, K3_TOP_K, b->group_row_offset, b->route_packed_row,
					b->route_source_token, b->group_tile_prefix_w1) == SPARK_GPU_SUCCESS
				? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
#endif
	if ( LmTopkRouteLaunchC(rows, K3_TOP_K, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits,
				K3_EXPERTS, b->route_expert, b->route_weight, b->router_bias,
				0, K3_ROUTED_SCALE, b->route_fault, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LmRouteBuildC(K3_EXPERTS, b->route_expert, rows, packed_rows, K3_TOP_K, b->group_row_offset,
		b->route_packed_row, b->route_source_token, K3_EXPERT_INTERMEDIATE * 2u, moe_in,
		K3_LAYER_TILE_N, K3_LAYER_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
}
#define K3LayerMoeSelect K3MoeSelect

static inline int32_t K3MoeRoute(
	const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	int32_t status = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream);
	if ( status != LM_LAUNCH_OK )
		return status;
	uint32_t cells = K3_EXPERT_CELLS(b) ? 1u : 0u;
	uint32_t experts = cells != 0u ? K3_EXPERTS / (K3_ROUTED_EXPERT_HIDDEN / moe_in) : K3_EXPERTS;
	const void *w = cells != 0u
		? (const uint8_t *)b->router_weight + (uint64_t)b->tp_rank * experts * K3_HIDDEN * sizeof(uint16_t)
		: b->router_weight;
	float *out = cells != 0u ? K3_ROUTER_SLICE(b, rows) : b->router_logits;
	if ( (rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant )
	{
		status = K3SkinnyRows(w, b->normed_bf16, (uint16_t *)0, out, rows, K3_HIDDEN, experts, 0u, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 router: the skinny kernel refused %u rows of %u x %u router; "
				"waves of up to %u rows and row-invariant waves run on it, "
				"so the router weight and the normed rows need 16-byte alignment\n",
				rows, experts, K3_HIDDEN, LM_SKINNY_ROWS_WIDE);
	}
	else
	{
		status = LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), b->normed_bf16,
			(uint16_t *)0, out, rows, K3_HIDDEN, experts, 0u, 0u, multiprocessors, stream);
		if ( status == LM_LAUNCH_ERR_SHAPE )
			LM_LAUNCH_REFUSE("k3 router: the stream GEMM refused %u rows of %u x %u router; "
				"prefill waves run on it, so the operands need 16-byte alignment\n", rows, experts, K3_HIDDEN);
	}
	return (status != LM_LAUNCH_OK || cells != 0u) ? status : K3MoeSelect(b, rows, packed_rows, stream);
}
#define K3LayerMoeRouteC K3MoeRoute

#define K3_EXPERT_GEMM_TAIL \
	const void *weight, const uint16_t *act, uint32_t *tile_prefix, \
	const uint32_t *src_map, uint32_t src_rows, uint32_t packed_rows, uint32_t rows, \
	uint32_t in_dim, uint32_t out_dim, uint32_t is_w2, uint32_t multiprocessors, SparkGpuStream stream

static inline int32_t K3ExpertGemmDispatch(const K3LayerBuffers *b, K3_EXPERT_GEMM_TAIL)
{
	if ( K3ExpertCellKernel(b, in_dim, out_dim) != 0u )
	{
		int32_t st = LmSkinnyCellExperts(weight, act, b->gate_up_bf16, b->group_row_offset, src_map,
			K3_EXPERTS, packed_rows, rows, is_w2, in_dim, out_dim, b->expert_tile_k, stream);
		if ( st == LM_LAUNCH_ERR_SHAPE )
		{
			if ( is_w2 == 0u )
				K3_EXPERT_CELL_REFUSE("w1", rows, packed_rows, out_dim, in_dim);
			else
				K3_EXPERT_CELL_REFUSE("w2", rows, packed_rows, out_dim, in_dim);
		}
		return st;
	}
	LmGemmArguments gemm = {
		.scale_a = LmScaleTensorNone(), .scale_b = LmScaleTensorNone(),
		.group_row_offset = b->group_row_offset, .group_tile_prefix = tile_prefix,
		.prefix_built = 1u, .output_bf16 = b->gate_up_bf16, .source_row_count = src_rows
	};
	gemm.source_row_map = src_map;
	if ( b->expert_interleave != 0u )
		return LmGemmLaunchAsymmetricC(LM_FMT_BF16, LM_FMT_MXFP4, K3_LAYER_TILE_N,
			b->expert_tile_k == 32u ? 32u : 128u, K3_LAYER_STAGES, is_w2 == 0u ? 1u : 0u,
			SPARK_ACTIVATION_CODEC_NONE, 1u, &gemm, act, weight, packed_rows, rows, K3_TOP_K,
			K3_EXPERTS, in_dim, out_dim, multiprocessors, 1u, stream);
	return LmGemmWeightOnlyLaunchModeC(LM_FMT_MXFP4, K3_LAYER_TILE_N, K3_LAYER_STAGES, is_w2 == 0u ? 1u : 0u,
		SPARK_ACTIVATION_CODEC_NONE,
		&gemm, act, weight, packed_rows, rows, K3_TOP_K, K3_EXPERTS, in_dim, out_dim, multiprocessors, 1u, stream);
}

static inline int32_t K3MoeWeightedNorm(
	const K3LayerBuffers *b, uint32_t rows, uint32_t moe_in, uint32_t mps, SparkGpuStream stream)
{
	if ( !b->tp_sharded )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, b->routed_norm_weight, (uint64_t)K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t));
	if ( K3Skl2_k3_rms_norm_slice_256(rows, 1u, 1u, 0u, 1u, stream, b->latent_full_bf16,
				b->routed_norm_weight, b->latent_bf16, K3_ROUTED_EXPERT_HIDDEN,
				b->tp_rank * moe_in, moe_in, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
#else
	(void)moe_in;
#endif
	return K3MoeOutput(b, rows, mps, stream);
}

#define K3_MOE_PHASE_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, \
	uint32_t multiprocessors, SparkGpuStream stream, uint32_t phase

static inline int32_t K3MoeWeighted(K3_MOE_PHASE_SIG)
{
	uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	if ( K3_EXPERT_CELLS(b) && phase < 2u )
		return K3MoeCells(b, rows, packed_rows, multiprocessors, stream, phase);
	if ( phase == 0u )
	{
		int32_t st = K3ProjectC(b, b->normed_bf16, b->routed_down_weight, b->routed_down_scale,
			b->latent_bf16, rows, K3_HIDDEN, moe_in, multiprocessors, stream);
		return st != LM_LAUNCH_OK ? st : K3ExpertGemmDispatch(b, b->expert_w1_weight, b->latent_bf16, b->group_tile_prefix_w1,
			b->route_source_token, rows, packed_rows, rows, moe_in, K3_EXPERT_INTERMEDIATE * 2u, 0u, multiprocessors, stream);
	}
	if ( phase == 2u )
		return K3MoeWeightedNorm(b, rows, moe_in, multiprocessors, stream);
	if ( NormSkl2_lm_situ_mul_pdl(packed_rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16,
				K3_EXPERT_INTERMEDIATE, (uint64_t)K3_EXPERT_INTERMEDIATE,
				K3_SITU_BETA, K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	int32_t st = K3ExpertGemmDispatch(b, b->expert_w2_weight, b->intermediate_bf16, b->group_tile_prefix_w2,
		0, 0u, packed_rows, rows, K3_EXPERT_INTERMEDIATE, moe_in, 1u, multiprocessors, stream);
	if ( st != LM_LAUNCH_OK )
		return st;
	if ( NormSkl2_lm_moe_finalize_pdl(K3VecGrid2(moe_in, b->gate_up_bf16, b->latent_bf16),
				LmLaunchGridRows(rows), 1u, 0u, 1u, stream, b->gate_up_bf16,
				b->route_packed_row, b->route_weight, b->latent_bf16, rows, K3_TOP_K, moe_in) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( b->tp_sharded )
	{
		if ( !moe_in || K3_ROUTED_EXPERT_HIDDEN % moe_in || b->tp_rank >= K3_ROUTED_EXPERT_HIDDEN / moe_in )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		return LM_LAUNCH_OK;
	}
	if ( K3RmsNorm(b->latent_bf16, b->routed_norm_weight, b->latent_bf16,
				rows, moe_in, moe_in, K3_RMS_EPSILON, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3MoeOutput(b, rows, multiprocessors, stream);
}
#define K3LayerMoeWeightedC K3MoeWeighted

static inline int32_t K3LatentMoeSkinny(
	const K3LayerBuffers *b, const uint8_t *rslice, uint32_t rows, uint32_t slice, SparkGpuStream stream)
{
	uint32_t experts = K3_EXPERTS / (K3_ROUTED_EXPERT_HIDDEN / slice);
	uint32_t al = LmIsAligned16(b->routed_down_weight) && LmIsAligned16(rslice) &&
		LmIsAligned16(b->normed_bf16) && !((slice | experts) & 1u);
	(void)al;
	int32_t s = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t spk = !b->prefill_wave && rows > LM_SKINNY_ROWS_WIDE &&
		rows <= 64u && !b->row_invariant && b->gate_up_bf16 && al;
	if ( spk )
	{
		K3SplitKTarget st[2] = {
			{ .weight = b->routed_down_weight, .out_bf16 = b->latent_bf16, .n = slice, .stride = slice },
			{ .weight = rslice, .out_f32 = K3_ROUTER_SLICE(b, rows), .n = experts, .stride = experts }
		};
		return K3SplitK(st, 2u, b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 8u, 0, stream);
	}
#endif
	if ( rows > LM_SKINNY_ROWS_WIDE && !b->row_invariant )
		return -999;
	LmSkinnyDenseTarget t[2];
	K3SkinnyTargetSet(&t[0], b->routed_down_weight, b->latent_bf16, 0, slice, slice, 0u);
	K3SkinnyTargetSet(&t[1], rslice, 0, K3_ROUTER_SLICE(b, rows), experts, experts, 0u);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	s = rows > LM_SKINNY_ROWS_WIDE
		? K3ExactSplitLaunch(t, 2u, b->normed_bf16, rows, K3_HIDDEN, stream)
		: LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, b->normed_bf16, rows,
			K3_HIDDEN, stream, b->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#else
	s = LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, b->normed_bf16, rows,
		K3_HIDDEN, stream, b->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
#endif
	if ( s == LM_LAUNCH_ERR_SHAPE )
		LM_LAUNCH_REFUSE("k3 moe route+down: the multi-target skinny kernel refused %u rows; "
			"waves of up to %u rows and row-invariant waves run on it, "
			"so the weights and activation need 16-byte alignment\n", rows, LM_SKINNY_ROWS_WIDE);
	return s;
}

static inline int32_t K3LatentMoeFast(const K3LayerBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	uint32_t cell_ok = K3_EXPERT_CELLS(b) && b->tp_sharded && b->expert_interleave &&
		b->expert_w2_input == b->expert_w1_output / 2u && !b->routed_down_scale;
	if ( !cell_ok )
		return -999;
	uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	uint32_t experts = K3_EXPERTS / (K3_ROUTED_EXPERT_HIDDEN / slice);
	const uint8_t *rslice = (const uint8_t *)b->router_weight +
		(uint64_t)b->tp_rank * experts * K3_HIDDEN * sizeof(uint16_t);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t al = LmIsAligned16(b->routed_down_weight) && LmIsAligned16(rslice) &&
		LmIsAligned16(b->normed_bf16) && !((slice | experts) & 1u);
	uint32_t mma_ok = (rows > 64u || b->prefill_wave) && !b->row_invariant &&
		al && LmIsAligned16(b->latent_bf16) && LmIsAligned16(K3_ROUTER_SLICE(b, rows));
	if ( mma_ok )
	{
		int32_t s = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream);
		return s != LM_LAUNCH_OK ? s : K3MoeDownMma(b->routed_down_weight, rslice,
			b->normed_bf16, b->latent_bf16, K3_ROUTER_SLICE(b, rows), rows, slice, experts, stream);
	}
#endif
	if ( rows > 64u && !b->row_invariant )
		return -999;
	return K3LatentMoeSkinny(b, rslice, rows, slice, stream);
}

static inline int32_t K3LatentMoe(K3_MOE_PHASE_SIG)
{
	if ( phase == 0u )
	{
		int32_t fast = K3LatentMoeFast(b, rows, stream);
		if ( fast != -999 )
			return fast;
		int32_t s = K3MoeRoute(b, rows, packed_rows, multiprocessors, stream);
		if ( s != LM_LAUNCH_OK )
			return s;
	}
	return K3MoeWeighted(b, rows, packed_rows, multiprocessors, stream, phase);
}
#define K3LayerLatentMoeC K3LatentMoe
