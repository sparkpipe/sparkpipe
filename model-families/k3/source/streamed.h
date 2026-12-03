#pragma once
#define SPARKPIPE_K3_STREAMED_H 1

#include <math.h>
#include <string.h>
#include "sparkpipe/spark_tp_device_collective.h"
#include "model-families/k3/source/slice.h"
#include "inference/runner/pass_keys.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define K3_STREAMED_HEAD_KV_SLOT_BYTES(heads) ((heads) * (K3_MHA_QK + K3_V_HEAD_DIM) * 2u)
#define K3_STREAMED_HEAD_KV_PAGE_BYTES(heads) (K3_STREAMED_HEAD_KV_SLOT_BYTES(heads) * K3_GLOBAL_KV_PAGE_SLOTS)

static inline int32_t K3StreamedAccumulate(float *acc, const uint16_t *val, uint64_t elems, uint32_t first, SparkGpuStream s)
{
	if ( elems == 0u ) return LM_LAUNCH_OK;
	return K3Skl2_k3_streamed_accum_bf16_256((uint32_t)((elems + 255u) / 256u), 1u, 1u, 0u, 1u, s, acc, val, elems, first) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3StreamedRound(uint16_t *dst, const float *acc, uint64_t elems, SparkGpuStream s)
{
	if ( elems == 0u || elems > UINT32_MAX ) return elems == 0u ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	return K3Skl2_k3_streamed_f32_to_bf16_256((uint32_t)((elems + 255u) / 256u), 1u, 1u, 0u, 1u, s, dst, acc, (uint32_t)elems) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3StreamedCommitPartial(const K3LayerBuffers *b, const uint16_t *partial, uint32_t rows, uint32_t boundary, SparkGpuStream s)
{
	return boundary != 0u ? K3PartialSet(b, partial, rows, s) : K3PartialAdd(b, partial, rows, s);
}

typedef struct K3StreamedJoin
{
	uint16_t *weight, *activation;
	uint64_t weight_capacity, activation_capacity;
} K3StreamedJoin;

static inline int32_t K3StreamedJoinColumns(uint16_t *dst, uint32_t dst_cols, uint32_t first_col, const void *part, uint32_t part_cols, uint32_t rows, SparkGpuStream s)
{
	return SparkGpuMemcpy2DAsync(dst + first_col, (size_t)dst_cols * sizeof(uint16_t), part, (size_t)part_cols * sizeof(uint16_t),
		(size_t)part_cols * sizeof(uint16_t), rows, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3StreamedMoeBeginC(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count, const K3StreamedJoin *join,
	float *latent_acc, uint32_t rows, uint32_t packed_rows, uint32_t mps, SparkGpuStream s)
{
	const uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN), shared = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	if ( shards == 0 || shard_count == 0u || slice * shard_count != K3_ROUTED_EXPERT_HIDDEN || !K3_EXPERT_CELLS(b) || b->tp_sharded == 0u ||
		latent_acc == 0 || rows <= LM_SKINNY_ROWS_WIDE || b->row_invariant != 0u || join == 0 || join->weight == 0 || join->activation == 0 ||
		join->weight_capacity < (uint64_t)K3_HIDDEN * 2u * shard_count * shared || join->weight_capacity < (uint64_t)K3_HIDDEN * K3_ROUTED_EXPERT_HIDDEN ||
		join->activation_capacity < (uint64_t)rows * shard_count * shared )
		return LM_LAUNCH_ERR_SHAPE;
	for ( uint32_t sh = 0u; sh < shard_count; sh++ )
		if ( shards[sh].routed_down_weight == 0 || shards[sh].shared_w1_weight == 0 || shards[sh].shared_w2_weight == 0 || shards[sh].shared_w1_scale != 0 )
			return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	int32_t st = K3RmsNorm(b->hidden_bf16, b->mlp_norm_weight, b->normed_bf16, rows, K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, s);
	if ( st == LM_LAUNCH_OK ) st = LmStreamGemmDenseC(LM_FMT_BF16, b->router_weight, LmScaleTensorNone(), b->normed_bf16, 0, b->router_logits, rows, K3_HIDDEN, K3_EXPERTS, 0u, 0u, mps, s);
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
		st = K3StreamedJoinColumns(join->weight + (uint64_t)sh * slice * K3_HIDDEN, K3_HIDDEN, 0u, shards[sh].routed_down_weight, K3_HIDDEN, slice, s);
	if ( st == LM_LAUNCH_OK )
		st = LmStreamGemmDenseC(LM_FMT_BF16, join->weight, LmScaleTensorNone(), b->normed_bf16, b->latent_full_bf16, 0, rows, K3_HIDDEN, K3_ROUTED_EXPERT_HIDDEN, K3_ROUTED_EXPERT_HIDDEN, 0u, mps, s);
	if ( st == LM_LAUNCH_OK ) st = K3LayerMoeSelect(b, rows, packed_rows, s);
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
		st = K3StreamedJoinColumns(join->weight + (uint64_t)sh * 2u * shared * K3_HIDDEN, K3_HIDDEN, 0u, shards[sh].shared_w1_weight, K3_HIDDEN, 2u * shared, s);
	if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, b->normed_bf16, join->weight, 0, b->gate_up_bf16, rows, K3_HIDDEN, 2u * shard_count * shared, mps, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_situ_mul_pdl(rows * shard_count, 1u, 1u, 0u, 1u, s, b->gate_up_bf16, join->activation, shared, (uint64_t)shared, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
		st = K3StreamedJoinColumns(join->weight, shard_count * shared, sh * shared, shards[sh].shared_w2_weight, shared, K3_HIDDEN, s);
	return st;
}

static inline int32_t K3StreamedMoeShard(K3LayerBuffers *b, const K3LayerWeights *w, uint32_t shard, uint32_t member, uint32_t members, uint32_t shard_count)
{
	if ( w == 0 || shard >= shard_count || member >= members || w->expert_w1_weight == 0 || w->expert_w2_weight == 0 ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(w, b); b->tp_rank = shard;
	return b->tp_sharded == 0u || b->expert_interleave == 0u || b->expert_w2_input != b->expert_w1_output / 2u ? LM_LAUNCH_ERR_SHAPE : LM_LAUNCH_OK;
}

static inline int32_t K3StreamedMoeUp(K3LayerBuffers *b, const void *const *up_w, uint32_t members, uint32_t packed_rows, SparkGpuStream s)
{
	const uint32_t ch = b->expert_w2_input, width = b->expert_w1_output;
	uint32_t batch = width != 0u ? K3_ROUTED_EXPERT_HIDDEN / width : 0u;
	int32_t st = LM_LAUNCH_OK;
	if ( up_w == 0 || members == 0u || members > LM_CELL_MMA_MAX_SEGMENTS || width != 2u * ch || batch == 0u ) return LM_LAUNCH_ERR_SHAPE;
	if ( members < batch ) batch = members;
	while ( members % batch != 0u ) batch--;
	for ( uint32_t first = 0u; first < members && st == LM_LAUNCH_OK; first += batch )
	{
		st = LmCellMmaExpertsColumns(up_w + first, batch, b->latent_full_bf16, b->gate_up_bf16, b->group_row_offset, b->route_source_token, K3_EXPERTS, packed_rows, 0u, K3_ROUTED_EXPERT_HIDDEN, batch * width, b->expert_tile_k, s);
		if ( st == LM_LAUNCH_OK && NormSkl2_lm_situ_mul_pdl(packed_rows * batch, 1u, 1u, 0u, 1u, s, b->gate_up_bf16, b->intermediate_bf16 + (uint64_t)first * ch, ch, (uint64_t)members * ch, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, batch) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
	}
	return st;
}

static inline int32_t K3StreamedMoeDown(K3LayerBuffers *b, const void *const *down_w, uint32_t members, uint32_t first, float *latent_acc, uint32_t rows, uint32_t packed_rows, SparkGpuStream s)
{
	if ( down_w == 0 || members == 0u || members > LM_CELL_MMA_MAX_SEGMENTS || latent_acc == 0 ) return LM_LAUNCH_ERR_SHAPE;
	const int32_t st = LmCellMmaExpertsSegmented(down_w, members, b->intermediate_bf16, b->gate_up_bf16, b->group_row_offset, 0, K3_EXPERTS, packed_rows, 1u, members * b->expert_w2_input, K3_ROUTED_EXPERT_HIDDEN, b->expert_tile_k, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_moe_finalize_pdl(K3VecGrid2(K3_ROUTED_EXPERT_HIDDEN, b->gate_up_bf16, b->latent_bf16), LmLaunchGridRows(rows), 1u, 0u, 1u, s,
		b->gate_up_bf16, b->route_packed_row, b->route_weight, b->latent_bf16, rows, K3_TOP_K, K3_ROUTED_EXPERT_HIDDEN) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3StreamedAccumulate(latent_acc, b->latent_bf16, (uint64_t)rows * K3_ROUTED_EXPERT_HIDDEN, first, s);
}

static inline int32_t K3StreamedMoeEndC(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count, const K3StreamedJoin *join,
	float *latent_acc, uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	const uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN), shared = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	K3BindLayer(&shards[0], b);
	int32_t st = K3ProjectC(b, join->activation, join->weight, 0, b->shared_out_bf16, rows, shard_count * shared, K3_HIDDEN, mps, s);
	if ( st == LM_LAUNCH_OK ) st = K3StreamedRound(b->latent_full_bf16, latent_acc, (uint64_t)rows * K3_ROUTED_EXPERT_HIDDEN, s);
	if ( st == LM_LAUNCH_OK ) st = K3RmsNorm(b->latent_full_bf16, b->routed_norm_weight, b->latent_full_bf16, rows, K3_ROUTED_EXPERT_HIDDEN, K3_ROUTED_EXPERT_HIDDEN, K3_RMS_EPSILON, s);
	if ( st != LM_LAUNCH_OK ) return st;
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
		st = K3StreamedJoinColumns(join->weight, K3_ROUTED_EXPERT_HIDDEN, sh * slice, shards[sh].routed_up_weight, slice, K3_HIDDEN, s);
	if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, b->latent_full_bf16, join->weight, 0, b->hidden_bf16, rows, K3_ROUTED_EXPERT_HIDDEN, K3_HIDDEN, mps, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_add_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(rows), 1u, 0u, 1u, s,
		b->hidden_bf16, b->shared_out_bf16, b->hidden_bf16, rows, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3PartialAdd(b, b->hidden_bf16, rows, s);
}

static inline int32_t K3StreamedMoeC(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count, uint32_t members, const K3StreamedJoin *join,
	float *latent_acc, uint32_t rows, uint32_t packed_rows, uint32_t mps, SparkGpuStream s)
{
	const void *down_w[LM_CELL_MMA_MAX_SEGMENTS], *up_w[LM_CELL_MMA_MAX_SEGMENTS];
	if ( members == 0u || members > LM_CELL_MMA_MAX_SEGMENTS || shard_count % members != 0u ) return LM_LAUNCH_ERR_SHAPE;
	int32_t st = K3StreamedMoeBeginC(b, shards, shard_count, join, latent_acc, rows, packed_rows, mps, s);
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		up_w[sh % members] = shards[sh].expert_w1_weight; down_w[sh % members] = shards[sh].expert_w2_weight;
		st = K3StreamedMoeShard(b, &shards[sh], sh, sh % members, members, shard_count);
		if ( st == LM_LAUNCH_OK && sh % members == members - 1u ) st = K3StreamedMoeUp(b, up_w, members, packed_rows, s);
		if ( st == LM_LAUNCH_OK && sh % members == members - 1u ) st = K3StreamedMoeDown(b, down_w, members, sh + 1u == members ? 1u : 0u, latent_acc, rows, packed_rows, s);
	}
	return st != LM_LAUNCH_OK ? st : K3StreamedMoeEndC(b, shards, shard_count, join, latent_acc, rows, mps, s);
}

typedef struct K3StreamedKdaState { uint8_t *state_pool; uint16_t *q_window, *k_window, *v_window; } K3StreamedKdaState;

static inline int32_t K3StreamedKdaC(K3LayerBuffers *b, const K3LayerWeights *shards, const K3StreamedKdaState *states, uint32_t shard_count,
	uint16_t *partial, float *hidden_acc, uint32_t boundary, uint32_t rows, uint32_t seqs, uint32_t mps, SparkGpuStream s)
{
	const uint64_t elems = (uint64_t)rows * K3_HIDDEN;
	int32_t st = LM_LAUNCH_OK;
	if ( shards == 0 || states == 0 || shard_count == 0u || partial == 0 || hidden_acc == 0 || b->tp_sharded == 0u ||
		K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS) * shard_count != K3_KDA_HEADS ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	st = K3RmsNorm(b->hidden_bf16, b->attn_norm_weight, b->normed_bf16, rows, K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, s);
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&shards[sh], b); b->tp_rank = sh;
		b->kda_state_pool = states[sh].state_pool; b->kda_q_window = states[sh].q_window;
		b->kda_k_window = states[sh].k_window; b->kda_v_window = states[sh].v_window;
		st = K3LayerKdaBodyC(b, rows, seqs, 1u, partial, 0, mps, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedAccumulate(hidden_acc, partial, elems, sh == 0u ? 1u : 0u, s);
	}
	if ( st == LM_LAUNCH_OK ) st = K3StreamedRound(partial, hidden_acc, elems, s);
	return st != LM_LAUNCH_OK ? st : K3StreamedCommitPartial(b, partial, rows, boundary, s);
}

static inline int32_t K3StreamedDenseMlpC(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count, uint16_t *partial,
	float *hidden_acc, uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	const uint64_t elems = (uint64_t)rows * K3_HIDDEN;
	int32_t st = LM_LAUNCH_OK;
	if ( shards == 0 || shard_count == 0u || partial == 0 || hidden_acc == 0 || b->tp_sharded == 0u ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	st = K3RmsNorm(b->hidden_bf16, b->mlp_norm_weight, b->normed_bf16, rows, K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, s);
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&shards[sh], b); b->tp_rank = sh;
		st = K3LayerDenseMlpBodyC(b, rows, partial, mps, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedAccumulate(hidden_acc, partial, elems, sh == 0u ? 1u : 0u, s);
	}
	if ( st == LM_LAUNCH_OK ) st = K3StreamedRound(partial, hidden_acc, elems, s);
	return st == LM_LAUNCH_OK ? K3PartialAdd(b, partial, rows, s) : st;
}

typedef struct K3StreamedMlaScratch { uint8_t *latent_keys, *expanded; float *partials; uint32_t key_capacity; } K3StreamedMlaScratch;

static inline int32_t K3StreamedExpandLatent(const uint8_t *latent, uint32_t keys, const K3LayerWeights *own, uint32_t shard,
	uint32_t heads, uint8_t *expanded, SparkGpuStream s)
{
	const uint64_t pitch = (uint64_t)heads * (K3_MHA_QK + K3_V_HEAD_DIM);
	const uint64_t kr = (uint64_t)shard * heads * K3_QK_NOPE_DIM, vr = (uint64_t)shard * heads * K3_V_HEAD_DIM;
	return K3LatentExpandPitchedLaunch(latent, keys, (const uint16_t *)own->mla_kv_b_key_full_weight + kr * K3_KV_LORA_RANK, heads, expanded, pitch, K3_MHA_QK, s) == SPARK_GPU_SUCCESS &&
		K3LatentRopeBroadcastLaunch(latent, keys, heads, expanded, pitch, K3_MHA_QK, K3_QK_NOPE_DIM, s) == SPARK_GPU_SUCCESS &&
		K3LatentExpandPitchedLaunch(latent, keys, (const uint16_t *)own->mla_kv_b_value_full_weight + vr * K3_KV_LORA_RANK, heads, expanded + (uint64_t)heads * K3_MHA_QK * 2u, pitch, K3_V_HEAD_DIM, s) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3StreamedMlaC(uint32_t heads, K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count,
	const K3StreamedMlaScratch *sc, uint16_t *partial, float *hidden_acc, uint32_t boundary, uint32_t rows, uint32_t key_count, uint32_t mps, SparkGpuStream s)
{
	const uint64_t elems = (uint64_t)rows * K3_HIDDEN, stride = (uint64_t)rows * LmGqaShardRecordFloats(heads, K3_V_HEAD_DIM, 1u);
	LmKvShardGatherView view;
	if ( shards == 0 || sc == 0 || shard_count * heads != K3_MLA_HEADS || partial == 0 || hidden_acc == 0 || b->tp_sharded == 0u ||
		b->kv_shard.degree != 1u || key_count == 0u || key_count > sc->key_capacity || b->shard_gather_list == 0 || b->shard_gather_offset == 0 ||
		b->shard_gather_context == 0 || shards[0].mla_kv_b_key_full_weight == 0 || shards[0].mla_kv_b_value_full_weight == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	int32_t st = K3LayerMlaDownC(b, rows, mps, s);
	if ( st == LM_LAUNCH_OK ) st = K3RmsNorm(b->latent_bf16, b->mla_q_norm_weight, b->latent_bf16, rows, K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, s);
	if ( st == LM_LAUNCH_OK ) st = K3RmsNorm(b->kv_slot_bf16, b->mla_kv_a_norm_weight, b->kv_slot_bf16, rows, K3_KV_LORA_RANK, K3_MLA_KV_A_DIM, K3_LORA_RMS_EPSILON, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( LmKvShardStoreLaunchC(b->cache_shard, b->kv_slot_bf16, b->sequence_of_row, b->positions, rows, K3_GLOBAL_KV_SLOT_BYTES / 2u, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, s) != SPARK_GPU_SUCCESS ||
		LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->shard_gather_list, b->shard_gather_offset, b->shard_gather_context, 1u, 0u, LM_KV_SHARD_KEYS_ALL, key_count, sc->latent_keys, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	b->shard_mha = 1u;
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&shards[sh], b); b->tp_rank = sh;
		st = K3ProjectC(b, b->latent_bf16, b->mla_q_b_weight, 0, b->query_bf16, rows, K3_Q_LORA_RANK, heads * K3_MHA_QK, mps, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedExpandLatent(sc->latent_keys, key_count, &shards[0], sh, heads, sc->expanded, s);
		if ( st == LM_LAUNCH_OK && LmKvShardGatherViewInitC(&view, K3_GLOBAL_KV_PAGE_SLOTS, 1u, b->cache_shard.pages, b->kv_shard, sc->expanded, b->shard_gather_offset, b->shard_gather_context) != 0 )
			st = LM_LAUNCH_ERR_SHAPE;
		if ( st == LM_LAUNCH_OK && (LmGqaShardPartialLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_STREAMED_HEAD_KV_PAGE_BYTES(heads), K3_STREAMED_HEAD_KV_SLOT_BYTES(heads), heads, K3_MHA_QK, K3_V_HEAD_DIM,
				LmKvShardGatherToAnyView(view), b->query_bf16, heads, b->sequence_of_row, b->context_length, b->positions, K3_MLA_QK_SCALE, sc->partials, stride, rows, s, 0, 0u, 0u, 0u, 0, 0) != SPARK_GPU_SUCCESS ||
			LmGqaShardMergeLaunchC(K3_V_HEAD_DIM, sc->partials, stride, 1u, heads, 0u, b->value_bf16, rows, s, 0) != SPARK_GPU_SUCCESS) )
			st = LM_LAUNCH_ERR_LAUNCH;
		if ( st == LM_LAUNCH_OK ) st = K3LayerMlaOutputC(b, rows, 0, 0u, mps, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedAccumulate(hidden_acc, b->attention_out_bf16, elems, sh == 0u ? 1u : 0u, s);
	}
	b->shard_mha = 0u;
	if ( st == LM_LAUNCH_OK ) st = K3StreamedRound(partial, hidden_acc, elems, s);
	return st != LM_LAUNCH_OK ? st : K3StreamedCommitPartial(b, partial, rows, boundary, s);
}

typedef LmPassCollective K3StreamedCollective;

static inline int32_t K3StreamedKdaRecur(const K3LayerBuffers *b, const uint16_t *val, uint16_t *out, uint32_t seqs, uint32_t commit, SparkGpuStream s)
{
	const uint32_t heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	if ( b->kda_state_bf16 != 0u ) return LM_LAUNCH_ERR_SHAPE;
	return LmDeltaRuleChunkLaunchC(K3_KDA_VALUE_DIM, b->kda_state_pool, (uint32_t)K3_KDA_RANK_STATE_SLOT_BYTES(heads, 0u),
		b->kda_state_index, b->sequence_row_begin, 0, b->query_bf16, b->key_bf16, val,
		b->replay_retention != 0 ? b->replay_retention : b->kda_retention, b->replay_write_gate != 0 ? b->replay_write_gate : b->kda_write_gate_out,
		out, heads, 1u, seqs, commit, b->sequence_row_indices, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct K3StreamedKdaExchange
{
	uint32_t node, nodes, chunks, pass_tokens;
	const uint32_t *chunk_row_begin, *chunk_slots;
	uint16_t *tail_send, *tails;
	float *summary_send, *summaries, *ends, *transforms, *incoming, *running;
	uint16_t *q_windows, *k_windows, *v_windows;
	const uint16_t *zeros;
	uint16_t *scratch;
	K3StreamedCollective collective;
	void *context;
} K3StreamedKdaExchange;

static inline int32_t K3StreamedFold(const float *transforms, const float *starts, float *running, float *dst, uint32_t heads, uint32_t chunks, uint64_t slot_floats, SparkGpuStream s)
{
	uint32_t cur = 0u;
	if ( SparkGpuMemcpyAsync(running, starts != 0 ? starts : transforms, (size_t)slot_floats * sizeof(float), SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t c = 1u; c < chunks; c++, cur ^= 1u )
		if ( K3Skl2_k3_streamed_state_compose_256(heads, K3_KDA_KEY_DIM / 64u, K3_KDA_VALUE_DIM / 64u, 0u, 1u, s,
			transforms + (uint64_t)c * slot_floats, running + cur * slot_floats, starts != 0 ? starts + (uint64_t)c * slot_floats : 0, running + (cur ^ 1u) * slot_floats) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	return SparkGpuMemcpyAsync(dst, running + cur * slot_floats, (size_t)slot_floats * sizeof(float), SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3StreamedKdaNodeC(K3LayerBuffers *b, const K3LayerWeights *shards, const K3StreamedKdaState *states, uint32_t shard_count,
	const K3StreamedKdaExchange *x, uint16_t *partial, const K3StreamedJoin *join, uint32_t boundary, uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	const uint32_t heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	const uint32_t ch[3] = { heads * K3_KDA_KEY_DIM, heads * K3_KDA_KEY_DIM, heads * K3_KDA_VALUE_DIM };
	const uint64_t woff[3] = { 0u, (uint64_t)ch[0] * K3_KDA_CONV_KERNEL, (uint64_t)(ch[0] + ch[1]) * K3_KDA_CONV_KERNEL };
	const uint64_t tail_elems = (uint64_t)(ch[0] + ch[1] + ch[2]) * K3_KDA_CONV_KERNEL;
	const uint64_t slot_floats = (uint64_t)heads * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM, slot_bytes = slot_floats * sizeof(float);
	const uint32_t *row_begin = b->sequence_row_begin, *state_index = b->kda_state_index;
	const uint32_t end_node = x != 0 && x->pass_tokens != 0u && rows != 0u ? (x->pass_tokens - 1u) / rows : 0u;
	const uint32_t end_rows = x != 0 ? x->pass_tokens - end_node * rows : 0u;
	const uint32_t valid_rows = x != 0 && x->pass_tokens > x->node * rows ? (x->pass_tokens - x->node * rows < rows ? x->pass_tokens - x->node * rows : rows) : 0u;
	int32_t st = LM_LAUNCH_OK;
	if ( shards == 0 || states == 0 || x == 0 || x->collective == 0 || x->nodes == 0u || x->node >= x->nodes || x->chunks == 0u ||
		x->pass_tokens == 0u || (uint64_t)x->pass_tokens > (uint64_t)x->nodes * rows || rows < (uint64_t)x->chunks * K3_KDA_CONV_KERNEL ||
		partial == 0 || join == 0 || join->weight == 0 || join->activation == 0 || b->tp_sharded == 0u || heads * shard_count != K3_KDA_HEADS ||
		K3_KDA_KEY_DIM != K3_KDA_VALUE_DIM || x->chunk_row_begin == 0 || x->chunk_slots == 0 || x->tail_send == 0 || x->tails == 0 ||
		x->summary_send == 0 || x->summaries == 0 || x->ends == 0 || x->transforms == 0 || x->incoming == 0 || x->running == 0 ||
		x->zeros == 0 || x->scratch == 0 || x->q_windows == 0 || x->k_windows == 0 || x->v_windows == 0 ||
		join->weight_capacity < (uint64_t)K3_HIDDEN * shard_count * ch[2] || join->activation_capacity < (uint64_t)rows * shard_count * ch[2] )
		return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	st = K3RmsNorm(b->hidden_bf16, b->attn_norm_weight, b->normed_bf16, rows, K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, s);
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		uint16_t *const wins[3] = { x->q_windows, x->k_windows, x->v_windows };
		uint16_t *const carried[3] = { states[sh].q_window, states[sh].k_window, states[sh].v_window };
		const uint16_t *const end_tail = x->tails + (uint64_t)end_node * tail_elems;
		uint32_t cur = 0u;
		K3BindLayer(&shards[sh], b); b->tp_rank = sh;
		b->sequence_row_begin = x->chunk_row_begin; b->kda_state_index = x->chunk_slots;
		if ( (st = K3LayerKdaProjectC(b, rows, mps, s, sh == 0u ? 1u : 0u)) != LM_LAUNCH_OK ) break;
		const uint16_t *const inputs[3] = { b->query_bf16, b->key_bf16, b->value_bf16 };
		for ( uint32_t w = 0u; w < 3u; w++ )
			if ( K3Skl2_k3_streamed_conv_tail_256((ch[w] + 255u) / 256u, 1u, 1u, 0u, 1u, s, x->tail_send + woff[w], inputs[w], x->node == end_node ? end_rows : rows, ch[w]) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)tail_elems, x->tail_send, x->tails);
		for ( uint32_t w = 0u; w < 3u; w++ )
		{
			const uint16_t *seed = x->node == 0u ? carried[w] : x->tails + (uint64_t)(x->node - 1u) * tail_elems + woff[w];
			if ( SparkGpuMemcpyAsync(wins[w], seed, (size_t)((uint64_t)ch[w] * K3_KDA_CONV_KERNEL * sizeof(uint16_t)), SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
				(x->chunks > 1u && K3Skl2_k3_streamed_conv_seed_256((uint32_t)(((uint64_t)(x->chunks - 1u) * ch[w] + 255u) / 256u), 1u, 1u, 0u, 1u, s, wins[w], inputs[w], x->chunk_row_begin, ch[w], x->chunks) != SPARK_GPU_SUCCESS) )
				return LM_LAUNCH_ERR_LAUNCH;
		}
		b->kda_q_window = wins[0]; b->kda_k_window = wins[1]; b->kda_v_window = wins[2];
		st = K3LayerKdaPrepareC(b, rows, x->chunks, 1u, mps, s);
		if ( st == LM_LAUNCH_OK && valid_rows < rows && K3Skl2_k3_streamed_pad_rows_128(rows - valid_rows, heads, 1u, 0u, 1u, s, b->kda_retention, b->kda_write_gate_out, valid_rows, rows, heads) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		if ( st != LM_LAUNCH_OK || SparkGpuMemsetAsync(x->ends, 0, (size_t)(slot_bytes * x->chunks), s) != SPARK_GPU_SUCCESS )
			return st != LM_LAUNCH_OK ? st : LM_LAUNCH_ERR_LAUNCH;
		b->kda_state_pool = (uint8_t *)x->ends;
		st = K3StreamedKdaRecur(b, b->value_bf16, x->scratch, x->chunks, 1u, s);
		if ( K3Skl2_k3_streamed_state_identity_256((uint32_t)((slot_floats * x->chunks + 255u) / 256u), 1u, 1u, 0u, 1u, s, x->transforms, heads * x->chunks) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		b->kda_state_pool = (uint8_t *)x->transforms;
		if ( st == LM_LAUNCH_OK ) st = K3StreamedKdaRecur(b, x->zeros, x->scratch, x->chunks, 1u, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedFold(x->transforms, x->ends, x->running, x->summary_send, heads, x->chunks, slot_floats, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedFold(x->transforms, 0, x->running, x->summary_send + slot_floats, heads, x->chunks, slot_floats, s);
		if ( st != LM_LAUNCH_OK ) break;
		x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)slot_bytes, x->summary_send, x->summaries);
		if ( SparkGpuMemcpyAsync(x->running, states[sh].state_pool, (size_t)slot_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ) return LM_LAUNCH_ERR_LAUNCH;
		for ( uint32_t n = 0u; n < x->nodes; n++, cur ^= 1u )
		{
			const float *sum = x->summaries + (uint64_t)n * 2u * slot_floats;
			if ( (n == x->node && SparkGpuMemcpyAsync(x->incoming, x->running + cur * slot_floats, (size_t)slot_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS) ||
				K3Skl2_k3_streamed_state_compose_256(heads, K3_KDA_KEY_DIM / 64u, K3_KDA_VALUE_DIM / 64u, 0u, 1u, s, sum + slot_floats, x->running + cur * slot_floats, sum, x->running + (cur ^ 1u) * slot_floats) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		}
		if ( SparkGpuMemcpyAsync(states[sh].state_pool, x->running + cur * slot_floats, (size_t)slot_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ) return LM_LAUNCH_ERR_LAUNCH;
		for ( uint32_t w = 0u; w < 3u; w++ )
			if ( K3Skl2_k3_streamed_conv_end_256((ch[w] + 255u) / 256u, 1u, 1u, 0u, 1u, s, carried[w], end_tail + woff[w],
				end_node != 0u ? x->tails + (uint64_t)(end_node - 1u) * tail_elems + woff[w] : carried[w], end_rows, ch[w]) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		for ( uint32_t c = 1u; c < x->chunks; c++ )
			if ( K3Skl2_k3_streamed_state_compose_256(heads, K3_KDA_KEY_DIM / 64u, K3_KDA_VALUE_DIM / 64u, 0u, 1u, s,
				x->transforms + (uint64_t)(c - 1u) * slot_floats, x->incoming + (uint64_t)(c - 1u) * slot_floats,
				x->ends + (uint64_t)(c - 1u) * slot_floats, x->incoming + (uint64_t)c * slot_floats) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		b->kda_state_pool = (uint8_t *)x->incoming;
		if ( (st = K3StreamedKdaRecur(b, b->value_bf16, b->attention_out_bf16, x->chunks, 0u, s)) != LM_LAUNCH_OK ) break;
		if ( (st = K3LayerKdaGate(b, rows, s)) == LM_LAUNCH_OK ) st = K3StreamedJoinColumns(join->activation, shard_count * ch[2], sh * ch[2], b->attention_out_bf16, ch[2], rows, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedJoinColumns(join->weight, shard_count * ch[2], sh * ch[2], b->kda_out_weight, ch[2], K3_HIDDEN, s);
	}
	b->sequence_row_begin = row_begin; b->kda_state_index = state_index;
	if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, join->activation, join->weight, 0, partial, rows, shard_count * ch[2], K3_HIDDEN, mps, s);
	return st != LM_LAUNCH_OK ? st : K3StreamedCommitPartial(b, partial, rows, boundary, s);
}

typedef struct K3StreamedMlaExchange
{
	uint32_t node, nodes, pass_rows, pass_tokens, first_key, key_capacity;
	uint16_t *q_latents;
	uint8_t *latent_keys;
	uint16_t *query;
	uint8_t *expanded;
	float *partials;
	uint16_t *merged, *value_send, *values;
	const uint32_t *pass_positions, *pass_sequence_of_row, *pass_row_offset;
	uint32_t *pass_tile_prefix;
	const uint32_t *key_offset, *key_context;
	LmKvShardView store;
	const uint32_t *store_sequence_of_row, *older_sequence, *older_offset, *older_context;
	uint8_t *older_send, *older_receive;
	uint64_t older_capacity;
	uint32_t expanded_keys, key_block;
	float *running;
	const uint32_t *help;
	uint16_t *help_values;
	uint64_t help_capacity;
	SparkGpuEvent *own_marks;
	K3StreamedCollective collective;
	void *context;
	LmKvShardView index_store;
	const uint32_t *index_context;
	uint16_t *index_local;
	uint8_t *index_full;
	uint16_t *index_heads_local, *index_heads, *index_query;
	uint8_t *index_keys_fp8;
	float *index_key_scales;
	uint8_t *index_query_fp8;
	float *index_weights;
	uint32_t index_fp8;
	float *index_scores;
	uint64_t index_score_floats;
	K3IndexCandidate *index_send;
	uint32_t *index_bitmaps, index_bitmap_words, *index_selected_local;
	LmFrameError *index_error;
	uint32_t index_chunk;
	const uint32_t *key_pages, *zero_rows;
	LmKvAccessError *key_error;
	uint16_t *sparse_query;
	float *sparse_partials;
	uint16_t *sparse_latent, *sparse_slice;
	uint32_t sparse_rows;
} K3StreamedMlaExchange;

static inline uint32_t K3StreamedMlaHelp(const K3StreamedMlaExchange *x, uint32_t giver, uint32_t helper)
{
	return x->help != 0 && giver != helper ? x->help[giver * x->nodes + helper] : 0u;
}

static inline uint32_t K3StreamedMlaIndexReady(const K3StreamedMlaExchange *x, uint32_t rows)
{
	return x->index_local != 0 && x->index_full != 0 && x->index_heads_local != 0 && x->index_heads != 0 && x->index_query != 0 && x->index_scores != 0 &&
		x->index_send != 0 && x->index_bitmaps != 0 && x->index_selected_local != 0 && x->index_error != 0 && x->index_context != 0 && x->index_chunk != 0u &&
		x->key_pages != 0 && x->zero_rows != 0 && x->sparse_query != 0 && x->sparse_partials != 0 && x->sparse_latent != 0 && x->sparse_slice != 0 && x->sparse_rows != 0u &&
		x->index_store.shard.degree == x->nodes && x->index_store.shard.rank == x->node && LmKvViewIsConfigured(x->index_store.pages) != 0u && rows != 0u &&
		rows % x->nodes == 0u && (x->index_fp8 == 0u || (x->index_keys_fp8 != 0 && x->index_key_scales != 0 && x->index_query_fp8 != 0 && x->index_weights != 0)) ? 1u : 0u;
}

static inline uint32_t K3StreamedOwnedRow(const K3StreamedMlaExchange *x, uint32_t rows, uint32_t owner) { return owner * rows + x->node * (rows / x->nodes); }

static inline int32_t K3StreamedMlaIndexKeysC(K3LayerBuffers *b, const K3StreamedMlaExchange *x, uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	const LmPassKeys keys = { x->index_store, x->store_sequence_of_row, x->pass_positions, x->pass_tokens, x->first_key, x->older_sequence, x->older_offset,
		x->older_context, x->older_send, x->older_receive, x->older_capacity, x->collective, x->context };
	int32_t st = K3StreamedMlaIndexReady(x, rows) != 0u ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, b->normed_bf16, b->mla_index_key_weight, 0, x->index_local, rows, K3_HIDDEN, K3_INDEX_DIM, mps, s);
	if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, b->normed_bf16, b->mla_index_head_weight, 0, x->index_heads_local, rows, K3_HIDDEN, K3_INDEX_HEADS, mps, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_layer_norm_bf16_pdl(rows, 1u, 1u, 0u, 1u, s, x->index_local, b->mla_index_norm_weight, b->mla_index_norm_bias, x->index_local, K3_INDEX_DIM, K3_INDEX_DIM, (float)K3_INDEX_EPSILON) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, K3_INDEX_DIM, x->index_local, x->index_full + (uint64_t)x->first_key * K3_INDEX_KV_SLOT_BYTES);
	x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, K3_INDEX_HEADS, x->index_heads_local, x->index_heads);
	return LmPassKeysGatherC(K3_INDEX_KV_SLOT_BYTES, K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_PAGE_BYTES, &keys, x->index_full, s);
}

static inline int32_t K3StreamedMlaIndexSelectC(K3LayerBuffers *b, const K3StreamedMlaExchange *x, uint32_t rows, uint32_t key_count, uint32_t mps, SparkGpuStream s)
{
	const uint32_t keep = key_count < K3_INDEX_TOPK ? key_count : K3_INDEX_TOPK, share = rows / x->nodes, chunk = x->index_chunk;
	const SparkKvShard whole = { 1u, 0u, 1u };
	const LmKvShardView packed_view = { x->index_store.pages, whole };
	const LmIndexScoreFp8Keys fp8_keys = { x->index_store.pages, x->index_keys_fp8, x->index_key_scales };
	const float fp8_ws = (float)(1.0 / sqrt((double)K3_INDEX_DIM * (double)K3_INDEX_HEADS));
	int32_t st = K3StreamedMlaIndexReady(x, rows) != 0u && (uint64_t)chunk * key_count <= x->index_score_floats && keep != 0u && key_count <= x->key_capacity ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	if ( st == LM_LAUNCH_OK && x->index_fp8 != 0u && LmIndexKeysFp8LaunchC(K3_INDEX_DIM, (const uint16_t *)x->index_full, key_count, x->index_keys_fp8, x->index_key_scales, s) != SPARK_GPU_SUCCESS )
		st = LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t owner = 0u; owner < x->nodes && st == LM_LAUNCH_OK; owner++ )
		for ( uint32_t done = 0u; done < share && st == LM_LAUNCH_OK; done += chunk )
		{
			const uint32_t count = share - done < chunk ? share - done : chunk;
			const uint64_t row = (uint64_t)K3StreamedOwnedRow(x, rows, owner) + done;
			if ( (st = K3ProjectC(b, x->q_latents + row * K3_Q_LORA_RANK, b->mla_index_query_weight, 0, x->index_query, count, K3_Q_LORA_RANK, K3_INDEX_QUERY, mps, s)) != LM_LAUNCH_OK ) break;
			SparkGpuError sc = x->index_fp8 != 0u
				? (LmIndexQueryFp8LaunchC(K3_INDEX_HEADS, K3_INDEX_DIM, x->index_query, x->index_heads + row * K3_INDEX_HEADS, count, fp8_ws, x->index_query_fp8, x->index_weights, s) == SPARK_GPU_SUCCESS
					? LmWeightedSparseScoreFp8LaunchC(K3_INDEX_HEADS, K3_INDEX_DIM, x->index_query_fp8, x->index_weights, fp8_keys, x->store_sequence_of_row + row, x->index_context, x->pass_positions + row, count, key_count, x->index_scores, s)
					: SPARK_GPU_ERROR_UNKNOWN)
				: LmWeightedSparseScoreLaunchC(K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_SLOT_BYTES, K3_INDEX_HEADS, K3_INDEX_DIM, 0u, 0u, x->index_full, packed_view, x->index_query,
					x->index_heads + row * K3_INDEX_HEADS, x->store_sequence_of_row + row, x->index_context, x->pass_positions + row, count, key_count,
					(float)(K3_INDEX_SCALE / sqrtf((float)K3_INDEX_HEADS)), x->index_scores, s, 0, 0, 0u);
			if ( sc != SPARK_GPU_SUCCESS ||
				LmIndexSelectLocalLaunchC(whole, x->index_scores, key_count, x->store_sequence_of_row + row, x->index_context, x->pass_positions + row, keep, K3_INDEX_TOPK, count, x->index_send, x->index_error, s) != SPARK_GPU_SUCCESS ||
				LmIndexSelectMergeLaunchC(x->index_send, (uint64_t)count * keep, whole, keep, x->store_sequence_of_row + row, x->index_context, x->pass_positions + row, K3_INDEX_TOPK, K3_INDEX_TOPK, count, x->index_bitmap_words, x->index_bitmaps,
					x->index_selected_local + ((uint64_t)owner * share + done) * K3_INDEX_TOPK, x->index_error, s) != SPARK_GPU_SUCCESS )
				st = LM_LAUNCH_ERR_LAUNCH;
		}
	return st;
}

static inline int32_t K3StreamedMlaSparseC(uint32_t heads, K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count,
	const K3StreamedMlaExchange *x, uint32_t rows, uint32_t key_count, uint32_t mps, SparkGpuStream s)
{
	const uint32_t share = rows / x->nodes, all_heads = shard_count * heads;
	const uint64_t ve = (uint64_t)heads * K3_V_HEAD_DIM, qb = (uint64_t)heads * K3_MLA_KV_A_DIM * sizeof(uint16_t), lb = (uint64_t)heads * K3_KV_LORA_RANK * sizeof(uint16_t);
	LmKvShardView keys;
	int32_t st = LM_LAUNCH_OK;
	memset(&keys, 0, sizeof(keys));
	keys.pages.pool = x->latent_keys; keys.pages.page_table = x->key_pages;
	keys.pages.page_table_stride = keys.pages.pool_page_count = (x->key_capacity + K3_GLOBAL_KV_PAGE_SLOTS - 1u) / K3_GLOBAL_KV_PAGE_SLOTS;
	keys.pages.sequence_count = keys.shard.degree = keys.shard.grain = 1u; keys.pages.access_error = x->key_error;
	if ( key_count > x->key_capacity || rows % x->nodes != 0u ) return LM_LAUNCH_ERR_SHAPE;
	for ( uint32_t owner = 0u; owner < x->nodes && st == LM_LAUNCH_OK; owner++ )
		for ( uint32_t done = 0u; done < share && st == LM_LAUNCH_OK; done += x->sparse_rows )
		{
			const uint32_t count = share - done < x->sparse_rows ? share - done : x->sparse_rows;
			const uint64_t row = (uint64_t)K3StreamedOwnedRow(x, rows, owner) + done;
			for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
			{
				K3BindLayer(&shards[sh], b); b->tp_rank = sh;
				if ( b->mla_q_up_weight == 0 || b->mla_kv_b_value_weight == 0 ) return LM_LAUNCH_ERR_SHAPE;
				st = K3ProjectC(b, x->q_latents + row * K3_Q_LORA_RANK, b->mla_q_up_weight, 0, x->sparse_slice, count, K3_Q_LORA_RANK, heads * K3_MLA_KV_A_DIM, mps, s);
				if ( st == LM_LAUNCH_OK && SparkGpuMemcpy2DAsync(x->sparse_query + (uint64_t)sh * heads * K3_MLA_KV_A_DIM, (size_t)qb * shard_count, x->sparse_slice, (size_t)qb, (size_t)qb, count, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
					st = LM_LAUNCH_ERR_LAUNCH;
			}
			const uint64_t sp_stride = (uint64_t)count * all_heads * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK);
			if ( st == LM_LAUNCH_OK && (LmLatentShardAttendHeadsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM,
					LmKvShardToAnyView(keys), x->sparse_query, (uint64_t)count * all_heads * K3_MLA_KV_A_DIM, all_heads, all_heads, x->zero_rows, x->key_context, x->pass_positions + row,
					x->index_selected_local + ((uint64_t)owner * share + done) * K3_INDEX_TOPK, K3_INDEX_TOPK, K3_INDEX_TOPK, K3_MLA_QK_SCALE, x->sparse_partials, sp_stride, all_heads, 1u, count, s, 0, 0, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
				LmLatentShardMergeLaunchC(K3_KV_LORA_RANK, x->sparse_partials, sp_stride, 1u, all_heads, x->sparse_latent, count, s, 0) != SPARK_GPU_SUCCESS) )
				st = LM_LAUNCH_ERR_LAUNCH;
			for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
			{
				K3BindLayer(&shards[sh], b); b->tp_rank = sh;
				if ( SparkGpuMemcpy2DAsync(x->sparse_slice, (size_t)lb, x->sparse_latent + (uint64_t)sh * heads * K3_KV_LORA_RANK, (size_t)lb * shard_count, (size_t)lb, count, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
					LmPerHeadProjectChainLaunchC(K3_KV_LORA_RANK, K3_V_HEAD_DIM, K3_KV_LORA_RANK, 0u, K3_V_HEAD_DIM, x->sparse_slice, (const uint16_t *)b->mla_kv_b_value_weight,
						x->value_send + (((uint64_t)owner * shard_count + sh) * share + done) * ve, heads, count, s, 0u, 0u) != SPARK_GPU_SUCCESS )
					st = LM_LAUNCH_ERR_LAUNCH;
			}
		}
	return st;
}

static inline int32_t K3StreamedMlaNodeC(uint32_t heads, K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count,
	const K3StreamedMlaExchange *x, uint16_t *partial, const K3StreamedJoin *join, uint32_t boundary, uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	const uint64_t key_pitch = (uint64_t)heads * (K3_MHA_QK + K3_V_HEAD_DIM), ve = (uint64_t)heads * K3_V_HEAD_DIM;
	const uint64_t record = LmGqaShardRecordFloats(heads, K3_V_HEAD_DIM, 1u);
	uint16_t *const own_value = b->value_bf16;
	const uint32_t *const own_row_offset = b->dense_row_offset;
	uint32_t *const own_tile_prefix = b->dense_tile_prefix;
	if ( shards == 0 || x == 0 || x->collective == 0 || x->nodes == 0u || x->node >= x->nodes || shard_count * heads != K3_MLA_HEADS || shard_count % x->nodes != 0u ||
		partial == 0 || join == 0 || join->weight == 0 || join->activation == 0 || join->weight_capacity < (uint64_t)K3_HIDDEN * K3_MLA_HEADS * K3_V_HEAD_DIM ||
		join->activation_capacity < (uint64_t)rows * K3_MLA_HEADS * K3_V_HEAD_DIM || b->tp_sharded == 0u || b->kv_shard.degree != 1u || rows == 0u || (uint64_t)rows * x->nodes != x->pass_rows ||
		x->pass_tokens == 0u || x->pass_tokens > x->pass_rows || x->q_latents == 0 || x->latent_keys == 0 || x->query == 0 || x->expanded == 0 || x->partials == 0 ||
		x->merged == 0 || x->value_send == 0 || x->values == 0 || x->pass_positions == 0 || x->pass_sequence_of_row == 0 || x->pass_row_offset == 0 || x->pass_tile_prefix == 0 ||
		x->key_offset == 0 || x->key_context == 0 || shards[x->node].mla_kv_b_key_full_weight == 0 || shards[x->node].mla_kv_b_value_full_weight == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t groups = shard_count / x->nodes, indexed = shards[0].mla_index_key_weight != 0 ? 1u : 0u;
	const uint64_t key_count = (uint64_t)x->first_key + x->pass_tokens, stride = (uint64_t)x->pass_rows * record;
	const uint64_t block = x->key_block != 0u && x->key_block < key_count ? x->key_block : key_count, blocks = (key_count + block - 1u) / block;
	const uint32_t sparse = indexed != 0u && key_count > K3_INDEX_TOPK ? 1u : 0u;
	if ( (uint64_t)x->first_key + x->pass_rows > x->key_capacity || (x->expanded_keys != 0u && block > x->expanded_keys) || (blocks > 1u && x->running == 0) )
		return LM_LAUNCH_ERR_SHAPE;
	for ( uint32_t a = 0u; a < x->nodes; a++ )
		for ( uint32_t n = 0u; n < x->nodes; n++ ) if ( K3StreamedMlaHelp(x, a, n) > rows ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	int32_t st = K3LayerMlaDownC(b, rows, mps, s);
	if ( st == LM_LAUNCH_OK ) st = K3RmsNorm(b->latent_bf16, b->mla_q_norm_weight, b->latent_bf16, rows, K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, s);
	if ( st == LM_LAUNCH_OK ) st = K3RmsNorm(b->kv_slot_bf16, b->mla_kv_a_norm_weight, b->kv_slot_bf16, rows, K3_KV_LORA_RANK, K3_MLA_KV_A_DIM, K3_LORA_RMS_EPSILON, s);
	if ( st != LM_LAUNCH_OK ) return st;
	x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, K3_Q_LORA_RANK, b->latent_bf16, x->q_latents);
	x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, K3_GLOBAL_KV_SLOT_BYTES / 2u, b->kv_slot_bf16,
		x->latent_keys + (uint64_t)x->first_key * K3_GLOBAL_KV_SLOT_BYTES);
	const LmPassKeys pkeys = { x->store, x->store_sequence_of_row, x->pass_positions, x->pass_tokens, x->first_key, x->older_sequence, x->older_offset,
		x->older_context, x->older_send, x->older_receive, x->older_capacity, x->collective, x->context };
	st = LmPassKeysGatherC(K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES, &pkeys, x->latent_keys, s);
	if ( st == LM_LAUNCH_OK && indexed != 0u ) st = K3StreamedMlaIndexKeysC(b, x, rows, mps, s);
	if ( st == LM_LAUNCH_OK && sparse != 0u ) st = K3StreamedMlaIndexSelectC(b, x, rows, (uint32_t)key_count, mps, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( sparse != 0u )
	{
		if ( x->own_marks != 0 && SparkGpuEventRecord(x->own_marks[0], s) != SPARK_GPU_SUCCESS ) return LM_LAUNCH_ERR_LAUNCH;
		st = K3StreamedMlaSparseC(heads, b, shards, shard_count, x, rows, (uint32_t)key_count, mps, s);
		if ( st == LM_LAUNCH_OK && x->own_marks != 0 && SparkGpuEventRecord(x->own_marks[1], s) != SPARK_GPU_SUCCESS ) st = LM_LAUNCH_ERR_LAUNCH;
		if ( st != LM_LAUNCH_OK ) return st;
	}
	b->dense_row_offset = x->pass_row_offset; b->dense_tile_prefix = x->pass_tile_prefix;
	for ( uint32_t sh = x->node; sparse == 0u && sh < shard_count && st == LM_LAUNCH_OK; sh += x->nodes )
	{
		K3BindLayer(&shards[sh], b); b->tp_rank = sh;
		if ( sh == x->node && x->own_marks != 0 && SparkGpuEventRecord(x->own_marks[0], s) != SPARK_GPU_SUCCESS ) st = LM_LAUNCH_ERR_LAUNCH;
		if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, x->q_latents, b->mla_q_b_weight, 0, x->query, x->pass_rows, K3_Q_LORA_RANK, heads * K3_MHA_QK, mps, s);
		for ( uint64_t kf = 0u; kf < key_count && st == LM_LAUNCH_OK; kf += block )
		{
			const uint32_t keys = (uint32_t)(key_count - kf < block ? key_count - kf : block);
			st = K3StreamedExpandLatent(x->latent_keys + kf * K3_GLOBAL_KV_SLOT_BYTES, keys, &shards[x->node], sh, heads, x->expanded, s);
			for ( uint32_t n = 0u; n < x->nodes && st == LM_LAUNCH_OK; n++ )
			{
				const uint64_t first = (uint64_t)n * rows, count = x->help != 0 ? rows - K3StreamedMlaHelp(x, x->node, n) : x->pass_rows;
				if ( count != 0u && K3AttentionBlockPartialLaunch(x->query + first * heads * K3_MHA_QK, heads, x->pass_positions + first, (uint32_t)count,
						(const uint16_t *)x->expanded, key_pitch, (uint32_t)kf, keys, K3_MLA_QK_SCALE, x->partials + first * record, stride, s) != SPARK_GPU_SUCCESS )
					st = LM_LAUNCH_ERR_LAUNCH;
				if ( x->help == 0 ) break;
			}
			if ( st == LM_LAUNCH_OK && blocks > 1u && K3Skl2_k3_streamed_fold_records_256(x->pass_rows, 1u, 1u, 0u, 1u, s,
				x->running, x->partials, heads, x->pass_rows, kf == 0u ? 1u : 0u, (uint32_t)K3_V_HEAD_DIM, (uint32_t)record) != SPARK_GPU_SUCCESS )
				st = LM_LAUNCH_ERR_LAUNCH;
		}
		if ( st != LM_LAUNCH_OK ) break;
		if ( LmGqaShardMergeLaunchC(K3_V_HEAD_DIM, blocks > 1u ? x->running : x->partials, stride, 1u, heads, 0u, x->merged, x->pass_rows, s, 0) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy2DAsync(x->value_send + (uint64_t)(sh / x->nodes) * rows * ve, (size_t)groups * rows * ve * sizeof(uint16_t), x->merged,
				(size_t)rows * ve * sizeof(uint16_t), (size_t)rows * ve * sizeof(uint16_t), x->nodes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
		if ( st == LM_LAUNCH_OK && sh + x->nodes >= shard_count && x->own_marks != 0 && SparkGpuEventRecord(x->own_marks[1], s) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
	}
	b->dense_row_offset = own_row_offset; b->dense_tile_prefix = own_tile_prefix;
	if ( st != LM_LAUNCH_OK ) return st;
	uint64_t staged = 0u;
	for ( uint32_t n = 0u; n < x->nodes && st == LM_LAUNCH_OK; n++ )
	{
		const uint32_t help = sparse != 0u ? 0u : K3StreamedMlaHelp(x, n, x->node);
		const uint64_t first = (uint64_t)x->node * rows + rows - help, take_keys = first + help + x->first_key < key_count ? first + help + x->first_key : key_count;
		const uint64_t take_stride = (uint64_t)help * record;
		for ( uint32_t sh = n; help != 0u && sh < shard_count && st == LM_LAUNCH_OK; sh += x->nodes )
		{
			if ( x->help_values == 0 || staged + help > x->help_capacity ) { st = LM_LAUNCH_ERR_SHAPE; break; }
			K3BindLayer(&shards[sh], b); b->tp_rank = sh;
			st = K3ProjectC(b, x->q_latents + (uint64_t)x->node * rows * K3_Q_LORA_RANK, b->mla_q_b_weight, 0, x->query, rows, K3_Q_LORA_RANK, heads * K3_MHA_QK, mps, s);
			for ( uint64_t kf = 0u; kf < take_keys && st == LM_LAUNCH_OK; kf += block )
			{
				const uint32_t keys = (uint32_t)(take_keys - kf < block ? take_keys - kf : block);
				st = K3StreamedExpandLatent(x->latent_keys + kf * K3_GLOBAL_KV_SLOT_BYTES, keys, &shards[x->node], sh, heads, x->expanded, s);
				if ( st == LM_LAUNCH_OK && K3AttentionBlockPartialLaunch(x->query + (uint64_t)(rows - help) * heads * K3_MHA_QK, heads, x->pass_positions + first, help,
						(const uint16_t *)x->expanded, key_pitch, (uint32_t)kf, keys, K3_MLA_QK_SCALE, x->partials, take_stride, s) != SPARK_GPU_SUCCESS )
					st = LM_LAUNCH_ERR_LAUNCH;
				if ( st == LM_LAUNCH_OK && blocks > 1u && K3Skl2_k3_streamed_fold_records_256(help, 1u, 1u, 0u, 1u, s,
					x->running, x->partials, heads, help, kf == 0u ? 1u : 0u, (uint32_t)K3_V_HEAD_DIM, (uint32_t)record) != SPARK_GPU_SUCCESS )
					st = LM_LAUNCH_ERR_LAUNCH;
			}
			if ( st == LM_LAUNCH_OK && LmGqaShardMergeLaunchC(K3_V_HEAD_DIM, blocks > 1u ? x->running : x->partials, take_stride, 1u, heads, 0u,
					x->help_values + staged * ve, help, s, 0) != SPARK_GPU_SUCCESS )
				st = LM_LAUNCH_ERR_LAUNCH;
			staged += help;
		}
	}
	if ( st != LM_LAUNCH_OK ) return st;
	x->collective(x->context, (void *)(uintptr_t)s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, groups * rows, (uint32_t)ve, x->value_send, x->values);
	staged = 0u;
	for ( uint32_t n = 0u; n < x->nodes && st == LM_LAUNCH_OK; n++ )
	{
		const uint32_t help = sparse != 0u ? 0u : K3StreamedMlaHelp(x, n, x->node);
		for ( uint32_t sh = n; help != 0u && sh < shard_count && st == LM_LAUNCH_OK; sh += x->nodes, staged += help )
			if ( SparkGpuMemcpyAsync(x->values + (((uint64_t)(sh % x->nodes) * groups + sh / x->nodes) * rows + rows - help) * ve,
					x->help_values + staged * ve, (size_t)help * ve * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
				st = LM_LAUNCH_ERR_LAUNCH;
	}
	for ( uint32_t n = 0u; sparse != 0u && n < x->nodes && st == LM_LAUNCH_OK; n++ )
		if ( SparkGpuMemcpy2DAsync(x->value_send + (uint64_t)n * (rows / x->nodes) * ve, (size_t)rows * ve * sizeof(uint16_t),
				x->values + (uint64_t)n * shard_count * (rows / x->nodes) * ve, (size_t)(rows / x->nodes) * ve * sizeof(uint16_t),
				(size_t)(rows / x->nodes) * ve * sizeof(uint16_t), shard_count, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
	if ( st != LM_LAUNCH_OK ) return st;
	b->shard_mha = 1u;
	for ( uint32_t sh = 0u; sh < shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&shards[sh], b); b->tp_rank = sh;
		b->value_bf16 = sparse != 0u ? x->value_send + (uint64_t)sh * rows * ve : x->values + ((uint64_t)(sh % x->nodes) * groups + sh / x->nodes) * rows * ve;
		st = K3LayerMlaGatedC(b, rows, 0u, mps, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedJoinColumns(join->activation, K3_MLA_HEADS * K3_V_HEAD_DIM, sh * (uint32_t)ve, b->value_bf16, (uint32_t)ve, rows, s);
		if ( st == LM_LAUNCH_OK ) st = K3StreamedJoinColumns(join->weight, K3_MLA_HEADS * K3_V_HEAD_DIM, sh * (uint32_t)ve, b->mla_out_weight, (uint32_t)ve, K3_HIDDEN, s);
	}
	b->shard_mha = 0u; b->value_bf16 = own_value;
	if ( st == LM_LAUNCH_OK ) st = K3ProjectC(b, join->activation, join->weight, 0, partial, rows, K3_MLA_HEADS * K3_V_HEAD_DIM, K3_HIDDEN, mps, s);
	return st != LM_LAUNCH_OK ? st : K3StreamedCommitPartial(b, partial, rows, boundary, s);
}

static inline int32_t K3StreamedLayerAttentionC(uint32_t heads, K3LayerBuffers *b, const K3LayerWeights *shards, const K3StreamedKdaState *states,
	uint32_t shard_count, const K3StreamedKdaExchange *kda, const K3StreamedMlaExchange *mla, const K3StreamedJoin *join,
	uint32_t layer, uint16_t *partial, float *hidden_acc, uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	const uint32_t boundary = (layer % K3_ATTNRES_BLOCK_SIZE) == 0u ? 1u : 0u;
	int32_t st = LM_LAUNCH_OK;
	if ( layer >= K3_LAYERS || (K3_LAYER_KIND(layer) != LM_LAYER_RECURRENT && mla == 0) || (K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT && states == 0) )
		return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&shards[0], b);
	if ( layer > 0u && (st = K3AttnRes(b, b->attnres_attn_weight, ((layer - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u, rows, s)) != LM_LAUNCH_OK ) return st;
	if ( boundary != 0u )
	{
		if ( layer == 0u && (st = K3PartialSet(b, b->hidden_bf16, rows, s)) != LM_LAUNCH_OK ) return st;
		if ( (st = K3BankStore(b, layer / K3_ATTNRES_BLOCK_SIZE, rows, s)) != LM_LAUNCH_OK ) return st;
	}
	st = K3_LAYER_KIND(layer) != LM_LAYER_RECURRENT ? K3StreamedMlaNodeC(heads, b, shards, shard_count, mla, partial, join, boundary, rows, mps, s)
		: (kda != 0 ? K3StreamedKdaNodeC(b, shards, states, shard_count, kda, partial, join, boundary, rows, mps, s)
			: K3StreamedKdaC(b, shards, states, shard_count, partial, hidden_acc, boundary, rows, 1u, mps, s));
	if ( st != LM_LAUNCH_OK ) return st;
	K3BindLayer(&shards[0], b);
	return K3AttnRes(b, b->attnres_mlp_weight, (layer / K3_ATTNRES_BLOCK_SIZE) + 2u, rows, s);
}

static inline int32_t K3StreamedSliceC(uint32_t heads, K3LayerBuffers *b, const K3LayerWeights *weights, const K3StreamedKdaState *states,
	uint32_t shard_count, const K3StreamedKdaExchange *kda, const K3StreamedMlaExchange *mla, const K3StreamedJoin *join,
	uint32_t first_layer, uint32_t layer_count, uint16_t *partial, float *latent_acc, float *hidden_acc,
	uint32_t rows, uint32_t packed_rows, uint32_t mps, SparkGpuStream s)
{
	uint32_t recurrent = 0u, attention = 0u;
	int32_t st = LM_LAUNCH_OK;
	for ( uint32_t off = 0u; off < layer_count && st == LM_LAUNCH_OK; off++ )
	{
		const K3LayerWeights *shards = weights + (uint64_t)off * shard_count;
		const uint32_t layer = first_layer + off, kind = K3_LAYER_KIND(layer);
		st = K3StreamedLayerAttentionC(heads, b, shards, kind == LM_LAYER_RECURRENT ? states + (uint64_t)recurrent * shard_count : 0, shard_count, kda,
			kind != LM_LAYER_RECURRENT && mla != 0 ? mla + attention : 0, join, layer, partial, hidden_acc, rows, mps, s);
		if ( kind == LM_LAYER_RECURRENT ) recurrent++; else attention++;
		if ( st == LM_LAUNCH_OK )
			st = layer < K3_FIRST_ROUTED_LAYER ? K3StreamedDenseMlpC(b, shards, shard_count, partial, hidden_acc, rows, mps, s)
				: K3StreamedMoeC(b, shards, shard_count, 1u, join, latent_acc, rows, packed_rows, mps, s);
	}
	if ( st != LM_LAUNCH_OK ) return st;
	if ( first_layer + layer_count == K3_LAYERS ) return K3AttnRes(b, b->attnres_out_weight, ((K3_LAYERS - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u, rows, s);
	return NormSkl2_lm_copy_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(rows), 1u, 0u, 1u, s,
		b->attnres_partial_bf16, b->hidden_bf16, rows, K3_HIDDEN) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
