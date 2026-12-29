#pragma once
#define SPARKPIPE_K3_STREAMED_H 1

#include <math.h>
#include <string.h>
#include "inference/runner/pass_keys.h"
#include "model-families/k3/source/slice.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_tp_device_collective.h"

#define K3_STREAMED_HEAD_KV_SLOT_BYTES(h) ((h) * (K3_MHA_QK + K3_V_HEAD_DIM) * 2u)
#define K3_STREAMED_HEAD_KV_PAGE_BYTES(h) (K3_STREAMED_HEAD_KV_SLOT_BYTES(h) * K3_GLOBAL_KV_PAGE_SLOTS)
#define K3_HNORM(b, w, r, s) \
	K3RmsNorm((b)->hidden_bf16, (w), (b)->normed_bf16, (r), K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, (s))
#define K3_SDO(c) do { if ( st == LM_LAUNCH_OK ) st = (c); } while ( 0 )
#define K3_1D(n, s) (uint32_t)(((n) + 255u) / 256u), 1u, 1u, 0u, 1u, (s)
#define K3_IDX_F8 ((float)(1.0 / sqrt((double)K3_INDEX_DIM * (double)K3_INDEX_HEADS)))
#define K3_IDX_SC ((float)(K3_INDEX_SCALE / sqrtf((float)K3_INDEX_HEADS)))
#define K3_CPY(d, sr, b, s) SparkGpuMemcpyAsync((d), (sr), (b), SPARK_GPU_COPY_DEVICE_TO_DEVICE, (s))

static inline uint32_t K3PtrsOk(const void *const *p, uint32_t n)
{
	for ( uint32_t i = 0u; i < n; i++ )
		if ( !p[i] ) return 0u;
	return 1u;
}

static inline int32_t K3StreamAccum(float *acc, const uint16_t *val, uint64_t elems, uint32_t first, SparkGpuStream s)
{
	if ( !elems ) return LM_LAUNCH_OK;
	return K3Skl2_k3_streamed_accum_bf16_256(K3_1D(elems, s), acc, val, elems,
		first) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3StreamRound(uint16_t *dst, const float *acc, uint64_t elems, SparkGpuStream s)
{
	if ( !elems || elems > UINT32_MAX ) return elems == 0u ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	return K3Skl2_k3_streamed_f32_to_bf16_256(K3_1D(elems, s), dst, acc,
		(uint32_t)elems) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define K3StreamedCommitPartial(b, p, r, bd, s) ((bd) ? K3PartialSet(b, p, r, s) : K3PartialAdd(b, p, r, s))
typedef struct K3StreamedJoin
{
	uint16_t *weight, *activation;
	uint64_t weight_capacity, activation_capacity;
} K3StreamedJoin;

static inline int32_t K3JoinCols(uint16_t *dst, const void *part, uint64_t cols, uint32_t rows, SparkGpuStream s)
{
	size_t dp = (size_t)(cols >> 32u) * 2u, pp = (size_t)(uint32_t)cols * 2u;
	return SparkGpuMemcpy2DAsync(dst, dp, part, pp, pp, rows,
		SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define K3StreamedJoinColumns(dst, dc, fc, part, pc, rw, s) \
	K3JoinCols((dst) + (fc), (part), ((uint64_t)(dc) << 32u) | (uint32_t)(pc), (rw), (s))

static inline uint32_t K3MoeBeginValid(K3LayerBuffers *b, const K3LayerWeights *sh,
	const K3StreamedJoin *j, const uint32_t u[4], uint32_t sl)
{
	uint32_t sc = u[0], rw = u[1], sr = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	if ( !sh || !j || !sc || !u[3] ) return 0u;
	if ( sl * sc != K3_ROUTED_EXPERT_HIDDEN || !K3_EXPERT_CELLS(b) || !b->tp_sharded ) return 0u;
	if ( rw <= LM_SKINNY_ROWS_WIDE || b->row_invariant || !j->weight || !j->activation ) return 0u;
	if ( j->weight_capacity < (uint64_t)K3_HIDDEN * 2u * sc * sr || j->weight_capacity < (
		uint64_t)K3_HIDDEN * K3_ROUTED_EXPERT_HIDDEN ) return 0u;
	if ( j->activation_capacity < (uint64_t)rw * sc * sr ) return 0u;
	for ( uint32_t i = 0u; i < sc; i++ )
		if ( !sh[i].routed_down_weight || !sh[i].shared_w1_weight || !sh[i].shared_w2_weight
			|| sh[i].shared_w1_scale ) return 0u;
	return 1u;
}
static inline int32_t K3JoinWeightRows(const K3LayerWeights *sh, uint16_t *w, uint64_t m, size_t off, SparkGpuStream s)
{
	int32_t st = LM_LAUNCH_OK;
	uint32_t sc = (uint32_t)(m >> 32u), rp = (uint32_t)m;
	for ( uint32_t i = 0u; i < sc && st == LM_LAUNCH_OK; i++ )
		st = K3StreamedJoinColumns(w + (uint64_t)i * rp * K3_HIDDEN, K3_HIDDEN, 0u,
			*(const void *const *)((const char *)&sh[i] + off), K3_HIDDEN, rp, s);
	return st;
}
static inline int32_t K3MoeBeginRun(K3LayerBuffers *b, const K3LayerWeights *sh,
	const K3StreamedJoin *j, const uint32_t u[5], SparkGpuStream s)
{
	uint32_t sc = u[0], rw = u[1], sl = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN),
		sr = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	if ( !K3MoeBeginValid(b, sh, j, u, sl) ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&sh[0], b);
	int32_t st = K3_HNORM(b, b->mlp_norm_weight, rw, s);
	K3_SDO(LmStreamGemmDenseC(LM_FMT_BF16, b->router_weight, LmScaleTensorNone(),
		b->normed_bf16, 0, b->router_logits, rw, K3_HIDDEN, K3_EXPERTS, 0u, 0u, u[4], s));
	K3_SDO(K3JoinWeightRows(sh, j->weight, ((uint64_t)sc << 32u) | sl, offsetof(K3LayerWeights, routed_down_weight), s));
	K3_SDO(LmStreamGemmDenseC(LM_FMT_BF16, j->weight, LmScaleTensorNone(), b->normed_bf16,
		b->latent_full_bf16, 0, rw, K3_HIDDEN, K3_ROUTED_EXPERT_HIDDEN, K3_ROUTED_EXPERT_HIDDEN, 0u, u[4], s));
	K3_SDO(K3LayerMoeSelect(b, rw, u[2], s));
	K3_SDO(K3JoinWeightRows(sh, j->weight, ((uint64_t)sc << 32u) | (2u * sr), offsetof(K3LayerWeights,
		shared_w1_weight), s));
	K3_SDO(K3ProjectC(b, b->normed_bf16, j->weight, 0, b->gate_up_bf16, rw, K3_HIDDEN, 2u * sc * sr, u[4], s));
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_situ_mul_pdl(rw * sc, 1u, 1u, 0u, 1u, s, b->gate_up_bf16, j->activation,
			sr, (uint64_t)sr, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t i = 0u; i < sc && st == LM_LAUNCH_OK; i++ )
		st = K3StreamedJoinColumns(j->weight, sc * sr, i * sr, sh[i].shared_w2_weight, sr, K3_HIDDEN, s);
	return st;
}
#define K3StreamMoeBegin(b, sh, sc, j, la, rw, pr, mp, s) \
	K3MoeBeginRun((b), (sh), (j), (const uint32_t[5]){ (sc), (rw), (pr), (la) != 0, (mp) }, (s))
static inline int32_t K3MoeShardCheck(K3LayerBuffers *b, const K3LayerWeights *w,
	uint32_t shard, uint32_t shard_count, uint32_t member_ok)
{
	if ( !w || shard >= shard_count || !member_ok ) return LM_LAUNCH_ERR_SHAPE;
	if ( !w->expert_w1_weight || !w->expert_w2_weight ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(w, b);
	b->tp_rank = shard;
	if ( !b->tp_sharded || !b->expert_interleave ) return LM_LAUNCH_ERR_SHAPE;
	return b->expert_w2_input != b->expert_w1_output / 2u ? LM_LAUNCH_ERR_SHAPE : LM_LAUNCH_OK;
}

#define K3StreamedMoeShard(b, w, sh, mb, mbs, sc) \
	K3MoeShardCheck((b), (w), (sh), (sc), (mb) < (mbs) ? 1u : 0u)

static inline int32_t K3StreamedMoeUp(K3LayerBuffers *b, const void *const *up_w,
	uint32_t members, uint32_t packed_rows, SparkGpuStream s)
{
	uint32_t ch = b->expert_w2_input, width = b->expert_w1_output;
	uint32_t batch = width ? K3_ROUTED_EXPERT_HIDDEN / width : 0u;
	if ( !up_w || !members || members > LM_CELL_MMA_MAX_SEGMENTS ) return LM_LAUNCH_ERR_SHAPE;
	if ( width != 2u * ch || !batch ) return LM_LAUNCH_ERR_SHAPE;
	if ( members < batch ) batch = members;
	while ( members % batch != 0u ) batch--;
	int32_t st = LM_LAUNCH_OK;
	for ( uint32_t first = 0u; first < members && st == LM_LAUNCH_OK; first += batch )
	{
		st = LmCellMmaExpertsColumns(up_w + first, batch, b->latent_full_bf16, b->gate_up_bf16, b->group_row_offset,
			b->route_source_token, K3_EXPERTS, packed_rows, 0u, K3_ROUTED_EXPERT_HIDDEN, batch * width, b->expert_tile_k, s);
		if ( st != LM_LAUNCH_OK ) break;
		uint16_t *mid = b->intermediate_bf16 + (uint64_t)first * ch;
		if ( NormSkl2_lm_situ_mul_pdl(packed_rows * batch, 1u, 1u, 0u, 1u, s, b->gate_up_bf16, mid, ch,
				(uint64_t)members * ch, (float)K3_SITU_BETA, (float)K3_SITU_LINEAR_BETA, batch) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
	}
	return st;
}

static inline int32_t K3MoeDownRun(K3LayerBuffers *b, const void *const *dw,
	float *la, const uint32_t u[4], SparkGpuStream s)
{
	uint32_t dc = K3_ROUTED_EXPERT_HIDDEN;
	if ( !dw || !u[0] || u[0] > LM_CELL_MMA_MAX_SEGMENTS || !la ) return LM_LAUNCH_ERR_SHAPE;
	int32_t st = LmCellMmaExpertsSegmented(dw, u[0], b->intermediate_bf16, b->gate_up_bf16,
		b->group_row_offset, 0, K3_EXPERTS, u[3], 1u, u[0] * b->expert_w2_input, dc, b->expert_tile_k, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_moe_finalize_pdl(K3VecGrid2(dc, b->gate_up_bf16, b->latent_bf16), LmLaunchGridRows(u[2]),
			1u, 0u, 1u, s, b->gate_up_bf16, b->route_packed_row, b->route_weight, b->latent_bf16,
			u[2], K3_TOP_K, dc) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3StreamAccum(la, b->latent_bf16, (uint64_t)u[2] * dc, u[1], s);
}
#define K3StreamedMoeDown(b, dw, mbs, fst, la, rw, pr, s) \
	K3MoeDownRun((b), (dw), (la), (const uint32_t[4]){ (mbs), (fst), (rw), (pr) }, (s))
static inline int32_t K3MoeEndRun(K3LayerBuffers *b, const void *const p[3],
	const uint32_t u[3], SparkGpuStream s)
{
	const K3LayerWeights *sh = p[0];
	const K3StreamedJoin *j = p[1];
	uint32_t sc = u[0], rw = u[1], dc = K3_ROUTED_EXPERT_HIDDEN,
		sl = K3_RANK_DIM(b, routed_down_rows, dc), sr = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	K3BindLayer(&sh[0], b);
	int32_t st = K3ProjectC(b, j->activation, j->weight, 0, b->shared_out_bf16, rw, sc * sr, K3_HIDDEN, u[2], s);
	K3_SDO(K3StreamRound(b->latent_full_bf16, p[2], (uint64_t)rw * dc, s));
	K3_SDO(K3RmsNorm(b->latent_full_bf16, b->routed_norm_weight, b->latent_full_bf16, rw, dc, dc, K3_RMS_EPSILON, s));
	for ( uint32_t i = 0u; i < sc && st == LM_LAUNCH_OK; i++ )
		st = K3StreamedJoinColumns(j->weight, dc, i * sl, sh[i].routed_up_weight, sl, K3_HIDDEN, s);
	K3_SDO(K3ProjectC(b, b->latent_full_bf16, j->weight, 0, b->hidden_bf16, rw, dc, K3_HIDDEN, u[2], s));
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_add_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS,
			LmLaunchGridRows(rw), 1u, 0u, 1u, s, b->hidden_bf16, b->shared_out_bf16,
			b->hidden_bf16, rw, K3_HIDDEN) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3PartialAdd(b, b->hidden_bf16, rw, s);
}
#define K3StreamMoeEnd(b, sh, sc, j, la, rw, mp, s) \
	K3MoeEndRun((b), (const void *const[3]){ (sh), (j), (la) }, (const uint32_t[3]){ (sc), (rw), (mp) }, (s))
typedef struct K3StreamedKdaState
{
	uint8_t *state_pool;
	uint16_t *q_window, *k_window, *v_window;
} K3StreamedKdaState;

typedef LmPassCollective K3StreamedCollective;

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

typedef struct K3StreamAttnReq
{
	K3LayerBuffers *b;
	const K3LayerWeights *shards;
	const K3StreamedKdaState *states;
	const K3StreamedKdaExchange *kda;
	const K3StreamedMlaExchange *mla;
	const K3StreamedJoin *join;
	uint16_t *partial;
	float *hidden_acc;
	uint32_t heads, shard_count, layer, boundary, rows, seqs, mps;
} K3StreamAttnReq;
static inline int32_t K3ShardSumRun(const K3StreamAttnReq *r, uint32_t is_kda, SparkGpuStream s)
{
	K3LayerBuffers *b = r->b;
	uint64_t elems = (uint64_t)r->rows * K3_HIDDEN;
	if ( !r->shards || !r->shard_count || !b->tp_sharded || !r->partial ) return LM_LAUNCH_ERR_SHAPE;
	if ( !r->hidden_acc || (is_kda && (!r->states || K3_RANK_DIM(b, kda_heads_rank,
		K3_KDA_HEADS) * r->shard_count != K3_KDA_HEADS)) )
		return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&r->shards[0], b);
	int32_t st = K3_HNORM(b, is_kda ? b->attn_norm_weight : b->mlp_norm_weight, r->rows, s);
	for ( uint32_t sh = 0u; sh < r->shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&r->shards[sh], b);
		b->tp_rank = sh;
		if ( is_kda )
		{
			b->kda_state_pool = r->states[sh].state_pool;
			b->kda_q_window = r->states[sh].q_window;
			b->kda_k_window = r->states[sh].k_window;
			b->kda_v_window = r->states[sh].v_window;
			st = K3LayerKdaBodyC(b, r->rows, r->seqs, 1u, r->partial, 0, r->mps, s);
		}
		else st = K3LayerDenseMlpBodyC(b, r->rows, r->partial, r->mps, s);
		K3_SDO(K3StreamAccum(r->hidden_acc, r->partial, elems, !sh, s));
	}
	K3_SDO(K3StreamRound(r->partial, r->hidden_acc, elems, s));
	if ( st != LM_LAUNCH_OK ) return st;
	return is_kda ? K3StreamedCommitPartial(b, r->partial, r->rows, r->boundary, s) : K3PartialAdd(b, r->partial,
		r->rows, s);
}
#define K3StreamDenseMlp(b, sh, sc, pt, ha, rw, mp, s) \
	K3ShardSumRun(&(K3StreamAttnReq){ (b), (sh), 0, 0, 0, 0, (pt), (ha), 0u, (sc), 0u, 0u, (rw), 0u, (mp) }, 0u, (s))
static inline int32_t K3ExpandLat(const uint8_t *lat, const K3LayerWeights *own,
	uint8_t *exp, uint64_t khs, SparkGpuStream s)
{
	uint32_t keys = (uint32_t)(khs >> 32u), hd = (uint32_t)(uint16_t)(khs >> 16u), sh = (uint32_t)(uint16_t)khs;
	uint64_t pitch = (uint64_t)hd * (K3_MHA_QK + K3_V_HEAD_DIM);
	const uint16_t *kw = (const uint16_t *)own->mla_kv_b_key_full_weight + (
		uint64_t)sh * hd * K3_QK_NOPE_DIM * K3_KV_LORA_RANK,
		*vw = (const uint16_t *)own->mla_kv_b_value_full_weight + (uint64_t)sh * hd * K3_V_HEAD_DIM * K3_KV_LORA_RANK;
	if ( K3PitchExpand(lat, keys, kw, hd, exp, pitch, K3_MHA_QK, s) != SPARK_GPU_SUCCESS ||
		K3RopeBcast(lat, keys, hd, exp, pitch, K3_MHA_QK, K3_QK_NOPE_DIM, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3PitchExpand(lat, keys, vw, hd, exp + (uint64_t)hd * K3_MHA_QK * 2u,
		pitch, K3_V_HEAD_DIM, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

#define K3StreamedExpandLatent(lat, ks, own, sh, hd, exp, s) \
	K3ExpandLat((lat), (own), (exp), ((uint64_t)(ks) << 32u) | ((uint64_t)(hd) << 16u) | (uint32_t)(sh), (s))

#include "streamed_kda_helpers.h"

#define K3StreamedMlaHelp(x, g, h) ((x)->help && (g) != (h) ? (x)->help[(g) * (x)->nodes + (h)] : 0u)

static inline uint32_t K3IdxReady(const K3StreamedMlaExchange *x, uint32_t rows)
{
	const void *const p[] = { x->index_local, x->index_full, x->index_heads_local, x->index_heads,
		x->index_query, x->index_scores, x->index_send, x->index_bitmaps, x->index_selected_local,
		x->index_error, x->index_context, x->key_pages, x->zero_rows, x->sparse_query,
		x->sparse_partials, x->sparse_latent, x->sparse_slice };
	if ( K3PtrsOk(p, (uint32_t)(sizeof(p) / sizeof(p[0]))) == 0u ) return 0u;
	if ( !x->index_chunk || !x->sparse_rows || !rows || rows % x->nodes != 0u ) return 0u;
	if ( x->index_store.shard.degree != x->nodes || x->index_store.shard.rank != x->node ) return 0u;
	if ( !LmKvViewIsConfigured(x->index_store.pages) ) return 0u;
	const void *const fp[4] = { x->index_keys_fp8, x->index_key_scales, x->index_query_fp8, x->index_weights };
	return x->index_fp8 == 0u || K3PtrsOk(fp, 4u) ? 1u : 0u;
}

#define K3OwnedRow(x, r, o) ((o) * (r) + (x)->node * ((r) / (x)->nodes))
static inline int32_t K3StreamIdxKeys(K3LayerBuffers *b, const K3StreamedMlaExchange *x,
	uint32_t rows, uint32_t mps, SparkGpuStream s)
{
	LmPassKeys keys = { x->index_store, x->store_sequence_of_row, x->pass_positions, x->pass_tokens,
		x->first_key, x->older_sequence, x->older_offset, x->older_context, x->older_send, x->older_receive,
		x->older_capacity, x->collective, x->context };
	int32_t st = K3IdxReady(x, rows) ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
	K3_SDO(K3ProjectC(b, b->normed_bf16, b->mla_index_key_weight, 0,
		x->index_local, rows, K3_HIDDEN, K3_INDEX_DIM, mps, s));
	K3_SDO(K3ProjectC(b, b->normed_bf16, b->mla_index_head_weight, 0,
			x->index_heads_local, rows, K3_HIDDEN, K3_INDEX_HEADS, mps, s));
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_layer_norm_bf16_pdl(rows, 1u, 1u, 0u, 1u, s, x->index_local, b->mla_index_norm_weight,
			b->mla_index_norm_bias, x->index_local, K3_INDEX_DIM, K3_INDEX_DIM, (float)K3_INDEX_EPSILON) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	K3_AG(x, s, rows, K3_INDEX_DIM, x->index_local, x->index_full + (uint64_t)x->first_key * K3_INDEX_KV_SLOT_BYTES);
	K3_AG(x, s, rows, K3_INDEX_HEADS, x->index_heads_local, x->index_heads);
	return LmPassKeysGatherC(K3_INDEX_KV_SLOT_BYTES, K3_INDEX_KV_PAGE_SLOTS,
		K3_INDEX_KV_PAGE_BYTES, &keys, x->index_full, s);
}

static inline int32_t K3IdxChunk(const K3StreamAttnReq *r, uint32_t owner,
	uint32_t done, uint32_t count, SparkGpuStream s)
{
	const K3StreamedMlaExchange *x = r->mla;
	uint32_t keep = r->seqs < K3_INDEX_TOPK ? r->seqs : K3_INDEX_TOPK, share = r->rows / x->nodes;
	uint64_t row = (uint64_t)K3OwnedRow(x, r->rows, owner) + done;
	const uint32_t *sr = x->store_sequence_of_row + row, *pr = x->pass_positions + row;
	const uint16_t *hd = x->index_heads + row * K3_INDEX_HEADS;
	SparkKvShard wh = { 1u, 0u, 1u };
	int32_t st = K3ProjectC(r->b, x->q_latents + row * K3_Q_LORA_RANK, r->b->mla_index_query_weight, 0,
		x->index_query, count, K3_Q_LORA_RANK, K3_INDEX_QUERY, r->mps, s);
	if ( st != LM_LAUNCH_OK ) return st;
	SparkGpuError ge;
	if ( x->index_fp8 )
	{
		LmIndexScoreFp8Keys fk = { x->index_store.pages, x->index_keys_fp8, x->index_key_scales };
		ge = LmIndexQueryFp8LaunchC(K3_INDEX_HEADS, K3_INDEX_DIM, x->index_query, hd, count, K3_IDX_F8,
			x->index_query_fp8, x->index_weights, s);
		if ( ge == SPARK_GPU_SUCCESS )
			ge = LmWeightedSparseScoreFp8LaunchC(K3_INDEX_HEADS, K3_INDEX_DIM, x->index_query_fp8,
				x->index_weights, fk, sr, x->index_context, pr, count, r->seqs, x->index_scores, s);
	}
	else
		ge = LmWeightedSparseScoreLaunchC(K3_INDEX_KV_PAGE_SLOTS, K3_INDEX_KV_SLOT_BYTES, K3_INDEX_HEADS, K3_INDEX_DIM,
			0u, 0u, x->index_full, ((LmKvShardView){ x->index_store.pages, wh }), x->index_query, hd, sr,
			x->index_context, pr, count, r->seqs, K3_IDX_SC,
			x->index_scores, s, 0, 0, 0u);
	if ( ge != SPARK_GPU_SUCCESS || LmIndexSelectLocalLaunchC(wh, x->index_scores, r->seqs, sr, x->index_context, pr,
			keep, K3_INDEX_TOPK, count, x->index_send, x->index_error, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return LmIndexSelectMergeLaunchC(x->index_send, (uint64_t)count * keep, wh, keep, sr, x->index_context, pr,
		K3_INDEX_TOPK, K3_INDEX_TOPK, count, x->index_bitmap_words, x->index_bitmaps,
		x->index_selected_local + ((uint64_t)owner * share + done) * K3_INDEX_TOPK, x->index_error, s) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static inline int32_t K3IdxSelRun(const K3StreamAttnReq *r, SparkGpuStream s)
{
	const K3StreamedMlaExchange *x = r->mla;
	uint32_t keep = r->seqs < K3_INDEX_TOPK ? r->seqs : K3_INDEX_TOPK;
	if ( !K3IdxReady(x, r->rows) || !keep || r->seqs > x->key_capacity ) return LM_LAUNCH_ERR_SHAPE;
	if ( (uint64_t)x->index_chunk * r->seqs > x->index_score_floats ) return LM_LAUNCH_ERR_SHAPE;
	uint32_t share = r->rows / x->nodes, chunk = x->index_chunk;
	if ( x->index_fp8 && LmIndexKeysFp8LaunchC(K3_INDEX_DIM, (const uint16_t *)x->index_full,
			r->seqs, x->index_keys_fp8, x->index_key_scales, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	int32_t st = LM_LAUNCH_OK;
	for ( uint32_t owner = 0u; owner < x->nodes && st == LM_LAUNCH_OK; owner++ )
		for ( uint32_t done = 0u; done < share && st == LM_LAUNCH_OK; done += chunk )
			st = K3IdxChunk(r, owner, done, share - done < chunk ? share - done : chunk, s);
	return st;
}

#define K3StreamIdxSelect(b, x, rw, kc, mp, s) \
	K3IdxSelRun(&(K3StreamAttnReq){ (b), 0, 0, 0, (x), 0, 0, 0, 0u, 0u, 0u, 0u, (rw), (kc), (mp) }, (s))

static inline int32_t K3SparseQuery(const K3StreamAttnReq *r, uint64_t row, uint32_t count, SparkGpuStream s)
{
	const K3StreamedMlaExchange *x = r->mla;
	size_t qb = (size_t)r->heads * K3_MLA_KV_A_DIM * 2ul;
	int32_t st = LM_LAUNCH_OK;
	for ( uint32_t sh = 0u; sh < r->shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&r->shards[sh], r->b);
		r->b->tp_rank = sh;
		if ( !r->b->mla_q_up_weight || !r->b->mla_kv_b_value_weight ) return LM_LAUNCH_ERR_SHAPE;
		st = K3ProjectC(r->b, x->q_latents + row * K3_Q_LORA_RANK, r->b->mla_q_up_weight, 0,
			x->sparse_slice, count, K3_Q_LORA_RANK, r->heads * K3_MLA_KV_A_DIM, r->mps, s);
		if ( st == LM_LAUNCH_OK && SparkGpuMemcpy2DAsync(x->sparse_query + (uint64_t)sh * r->heads * K3_MLA_KV_A_DIM,
				qb * r->shard_count, x->sparse_slice, qb, qb, count, SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
	}
	return st;
}
static inline int32_t K3SparseOut(const K3StreamAttnReq *r, uint64_t base_off, uint32_t count, SparkGpuStream s)
{
	const K3StreamedMlaExchange *x = r->mla;
	uint64_t ve = (uint64_t)r->heads * K3_V_HEAD_DIM;
	size_t lb = (size_t)r->heads * K3_KV_LORA_RANK * 2ul;
	uint32_t share = r->rows / x->nodes, owner = (uint32_t)(base_off >> 32u), done = (uint32_t)base_off;
	for ( uint32_t sh = 0u; sh < r->shard_count; sh++ )
	{
		K3BindLayer(&r->shards[sh], r->b);
		r->b->tp_rank = sh;
		uint16_t *vdst = x->value_send + (((uint64_t)owner * r->shard_count + sh) * share + done) * ve;
		const uint16_t *lsrc = x->sparse_latent + (uint64_t)sh * r->heads * K3_KV_LORA_RANK;
		if ( SparkGpuMemcpy2DAsync(x->sparse_slice, lb, lsrc, lb * r->shard_count, lb, count,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, s) != SPARK_GPU_SUCCESS ||
			LmPerHeadProjectChainLaunchC(K3_KV_LORA_RANK, K3_V_HEAD_DIM, K3_KV_LORA_RANK, 0u, K3_V_HEAD_DIM,
				x->sparse_slice, (const uint16_t *)r->b->mla_kv_b_value_weight, vdst,
				r->heads, count, s, 0u, 0u) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3SparseChunk(const K3StreamAttnReq *r, const LmKvShardView *keys,
	uint32_t owner, uint32_t done, SparkGpuStream s)
{
	const K3StreamedMlaExchange *x = r->mla;
	uint32_t share = r->rows / x->nodes, all_h = r->shard_count * r->heads;
	uint32_t count = share - done < x->sparse_rows ? share - done : x->sparse_rows;
	uint64_t row = (uint64_t)K3OwnedRow(x, r->rows, owner) + done;
	int32_t st = K3SparseQuery(r, row, count, s);
	if ( st != LM_LAUNCH_OK ) return st;
	uint64_t sp = (uint64_t)count * all_h * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK);
	const uint32_t *sel = x->index_selected_local + ((uint64_t)owner * share + done) * K3_INDEX_TOPK;
	if ( LmLatentShardAttendHeadsLaunchC(K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
			K3_GLOBAL_KV_SLOT_BYTES, K3_KV_LORA_RANK, K3_QK_UNROTATED_DIM, LmKvShardToAnyView(*keys),
			x->sparse_query, (uint64_t)count * all_h * K3_MLA_KV_A_DIM, all_h, all_h, x->zero_rows,
			x->key_context, x->pass_positions + row, sel, K3_INDEX_TOPK, K3_INDEX_TOPK, K3_MLA_QK_SCALE,
			x->sparse_partials, sp, all_h, 1u, count, s, 0, 0, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
		LmLatentShardMergeLaunchC(K3_KV_LORA_RANK, x->sparse_partials, sp, 1u, all_h,
			x->sparse_latent, count, s, 0) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return K3SparseOut(r, ((uint64_t)owner << 32u) | done, count, s);
}

static inline int32_t K3MlaSparseRun(const K3StreamAttnReq *r, SparkGpuStream s)
{
	const K3StreamedMlaExchange *x = r->mla;
	if ( r->seqs > x->key_capacity || r->rows % x->nodes != 0u ) return LM_LAUNCH_ERR_SHAPE;
	uint32_t pts = (x->key_capacity + K3_GLOBAL_KV_PAGE_SLOTS - 1u) / K3_GLOBAL_KV_PAGE_SLOTS;
	LmKvShardView keys = { { .pool = x->latent_keys, .page_table = x->key_pages, .page_table_stride = pts,
		.pool_page_count = pts, .sequence_count = 1u, .access_error = x->key_error }, { .degree = 1u, .grain = 1u } };
	uint32_t share = r->rows / x->nodes;
	int32_t st = LM_LAUNCH_OK;
	for ( uint32_t owner = 0u; owner < x->nodes && st == LM_LAUNCH_OK; owner++ )
		for ( uint32_t done = 0u; done < share && st == LM_LAUNCH_OK; done += x->sparse_rows )
			st = K3SparseChunk(r, &keys, owner, done, s);
	return st;
}

#define K3StreamMlaSparse(hd, b, sh, sc, x, rw, kc, mp, s) \
	K3MlaSparseRun(&(K3StreamAttnReq){ (b), (sh), 0, 0, (x), 0, 0, 0, (hd), (sc), 0u, 0u, (rw), (kc), (mp) }, (s))

#include "streamed_mla_helpers.h"

static inline int32_t K3LayerAttnRun(const K3StreamAttnReq *r, SparkGpuStream s)
{
	K3LayerBuffers *b = r->b;
	uint32_t ly = r->layer, rw = r->rows, bd = r->boundary;
	uint32_t rec = K3_LAYER_KIND(ly) == LM_LAYER_RECURRENT ? 1u : 0u;
	if ( ly >= K3_LAYERS || (rec == 0u && r->mla == 0) ) return LM_LAUNCH_ERR_SHAPE;
	if ( rec && !r->states ) return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&r->shards[0], b);
	int32_t st = ly > 0u
		? K3AttnRes(b, b->attnres_attn_weight, ((ly - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u, rw, s) : LM_LAUNCH_OK;
	if ( st == LM_LAUNCH_OK && bd && !ly ) st = K3PartialSet(b, b->hidden_bf16, rw, s);
	if ( st == LM_LAUNCH_OK && bd ) st = K3BankStore(b, ly / K3_ATTNRES_BLOCK_SIZE, rw, s);
	if ( st != LM_LAUNCH_OK ) return st;
	K3MlaNodeCtx mc = { .heads = r->heads, b, r->shards, r->shard_count, r->mla, r->partial, r->join, bd, rw,
		r->mps, s };
	if ( !rec ) st = K3MlaRunCtx(&mc);
	else st = r->kda ? K3KdaNodeRun(r, s) : K3ShardSumRun(r, 1u, s);
	if ( st != LM_LAUNCH_OK ) return st;
	K3BindLayer(&r->shards[0], b);
	return K3AttnRes(b, b->attnres_mlp_weight, (ly / K3_ATTNRES_BLOCK_SIZE) + 2u, rw, s);
}

#define K3StreamLayerAttn(hd, b, sh, st, sc, kd, ml, jn, ly, pt, ha, rw, mp, s) \
	K3LayerAttnRun(&(K3StreamAttnReq){ (b), (sh), (st), (kd), (ml), (jn), (pt), (ha), (hd), (sc), (ly), \
		((ly) % K3_ATTNRES_BLOCK_SIZE) == 0u ? 1u : 0u, (rw), 1u, (mp) }, (s))

#undef K3_SDO
#undef K3_1D
#undef K3_CPY
#undef K3_HNORM
