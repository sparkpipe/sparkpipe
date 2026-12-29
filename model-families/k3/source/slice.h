#pragma once
#define SPARKPIPE_K3_SLICE_H 1
#include <stdio.h>
#include <stdalign.h>
#include <assert.h>
#include <string.h>
#include "model-families/k3/source/layer.h"
#include "sparkpipe/spark_k3_family.h"
#include "sparkpipe/spark_k3_resident_decode_stage_cuda.h"
#include "sparkpipe/spark_gpu.h"
#include "model-families/k3/source/k3_stage_args.h"


#define K3_IS_KDA(layer) \
	(K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT)
#define K3_IS_MLA(layer) \
	(K3_LAYER_KIND(layer) == LM_LAYER_LATENT)
#define K3_IS_ROUTED(layer) \
	((layer) >= K3_FIRST_ROUTED_LAYER)
#define K3_IS_BOUNDARY(layer) \
	(((layer) % K3_ATTNRES_BLOCK_SIZE) == 0u)
#define K3_BANK(layer) \
	((layer) / K3_ATTNRES_BLOCK_SIZE)
#define K3_ATTN_SOURCES(layer) \
	((((layer) - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u)
#define K3_MLP_SOURCES(layer) \
	(((layer) / K3_ATTNRES_BLOCK_SIZE) + 2u)
#define K3_OUT_SOURCES ((((K3_LAYERS) - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u)

typedef struct K3SliceState
{
	uint8_t *kda_state;
	uint16_t *kda_q_window, *kda_k_window, *kda_v_window;
	const LmKvView *mla_cache, *index_cache;
	uint16_t *replay_conv_q, *replay_conv_k, *replay_conv_v;
	float *replay_retention, *replay_write_gate;
	uint32_t verify_rows, replay_active;
	uint16_t *tap_slab;
	uint64_t tap_row_stride;
	uint32_t tap_active;
	int16_t tap_output[K3_LAYERS];
	uint32_t sequences, kda_rank_heads, kda_state_bf16, first_mla_index, first_kda_index;
	void (*layer_collective)(void *context, SparkDeviceQueue *stream, uint32_t layer, uint32_t phase);
	void *collective_context, *collective_pair_context;
	void *pair_stream_a, *pair_stream_b, *pair_fence, *lazy_context;
	int32_t (*lazy_acquire)(void *context, uint32_t layer, void *buffers, void *stream);
	void (*lazy_release)(void *context, uint32_t layer);
	uint32_t fuse_shared_out;
} K3SliceState;

static_assert(K3_KDA_LAYER_COUNT + K3_MLA_LAYER_COUNT == K3_LAYERS &&
	(90u - (90u / 4u)) == K3_KDA_LAYER_COUNT - 1u && ((K3_LAYERS - 1u) / 4u) == K3_MLA_LAYER_COUNT - 1u,
	"k3 layer partition invariants");

static inline void K3BindLayer(const K3LayerWeights *w, K3LayerBuffers *b)
{
	static_assert(offsetof(K3LayerWeights, router_bias) - offsetof(K3LayerWeights, attn_norm_weight) ==
		offsetof(K3LayerBuffers, router_bias) - offsetof(K3LayerBuffers, attn_norm_weight), "k3 bind span 1");
	static_assert(offsetof(K3LayerWeights, dense_down_scale) - offsetof(K3LayerWeights, routed_down_weight) ==
		offsetof(K3LayerBuffers, dense_down_scale) - offsetof(K3LayerBuffers, routed_down_weight),
		"k3 bind span 2");
	memcpy((char *)b + offsetof(K3LayerBuffers, attn_norm_weight),
		(const char *)w + offsetof(K3LayerWeights, attn_norm_weight),
		offsetof(K3LayerWeights, router_bias) + sizeof(w->router_bias) - offsetof(K3LayerWeights,
		attn_norm_weight));
	memcpy((char *)b + offsetof(K3LayerBuffers, routed_down_weight),
		(const char *)w + offsetof(K3LayerWeights, routed_down_weight),
		offsetof(K3LayerWeights, dense_down_scale) + sizeof(w->dense_down_scale) - offsetof(K3LayerWeights,
		routed_down_weight));
	b->attnres_attn_weight = w->attnres_attn_weight;
	b->attnres_mlp_weight = w->attnres_mlp_weight;
}

static inline void K3BindLayerState(const K3SliceState *st, uint32_t layer, K3LayerBuffers *b)
{
	uint32_t mla_i = (layer / 4u) - st->first_mla_index,
		kda_i = (layer - (layer / 4u)) - st->first_kda_index;
	uint64_t seqs = st->sequences, heads = st->kda_rank_heads, kseq = (uint64_t)kda_i * seqs;
	uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(st->kda_rank_heads, st->kda_state_bf16);
	uint64_t rrows = st->replay_active ? st->verify_rows : 0u, krh = (uint64_t)kda_i * rrows * heads;
	b->kda_state_bf16 = st->kda_state_bf16;
	b->kda_state_pool = st->kda_state + kseq * slot_bytes;
	b->kda_q_window = st->kda_q_window + kseq * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL;
	b->kda_k_window = st->kda_k_window + kseq * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL;
	b->kda_v_window = st->kda_v_window + kseq * heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
	b->replay_conv_q = st->replay_conv_q && rrows ? st->replay_conv_q + krh * K3_KDA_KEY_DIM : 0;
	b->replay_conv_k = st->replay_conv_k && rrows ? st->replay_conv_k + krh * K3_KDA_KEY_DIM : 0;
	b->replay_conv_v = st->replay_conv_v && rrows ? st->replay_conv_v + krh * K3_KDA_VALUE_DIM : 0;
	b->replay_retention = st->replay_retention && rrows ?
		st->replay_retention + krh * K3_KDA_KEY_DIM : 0;
	b->replay_write_gate = st->replay_write_gate && rrows ? st->replay_write_gate + krh : 0;
	if ( K3_IS_MLA(layer) )
	{
		b->cache = st->mla_cache[mla_i];
		b->cache_shard.pages = b->cache;
		b->cache_shard.shard = b->kv_shard;
		if (st->index_cache) {
			b->index_cache = st->index_cache[mla_i];
			b->index_shard.pages = b->index_cache;
			b->index_shard.shard = b->kv_shard;
		}
	}
}

static inline int32_t K3SliceFailure(uint32_t layer, const char *phase, int32_t status)
{
	fprintf(stderr, "k3 slice failed layer=%u phase=%s status=%d\n", layer, phase, status);
	return status;
}

static inline uint32_t K3PairReady(const K3SliceState *st, const K3LayerBuffers *a,
		const K3LayerBuffers *b, uint32_t ra, uint32_t rb)
{
	return st->layer_collective && st->collective_pair_context && st->pair_stream_a &&
		st->pair_stream_b && st->pair_fence &&
		a->tp_sharded && b->tp_sharded && K3_EXPERT_CELLS(a) && a->kv_shard.degree > 1u &&
		K3LayerMlaGatherReady(a, ra) != 0u && K3LayerMlaGatherReady(b, rb) != 0u ? 1u : 0u;
}

static inline int32_t K3PairFence(const K3SliceState *st, SparkGpuStream waiter, SparkGpuStream signaler)
{
	SparkGpuEvent f = (SparkGpuEvent)st->pair_fence;
	return SparkGpuEventRecord(f, signaler) == 0 && SparkGpuStreamWaitEvent(waiter, f,
		0u) == 0 ? 0 : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct K3SliceCtx
{
	const K3LayerWeights *weights;
	const K3SliceState *state;
	K3LayerBuffers *a, *b;
	SparkGpuStream sm, sa, sb;
	uint32_t rows[2], first, count, seqs, commit, packed, ctx, mps;
} K3SliceCtx;

static inline void K3SliceCtxInit(K3SliceCtx *c, const K3StageArgs *a)
{
	*c = (K3SliceCtx){ (const K3LayerWeights *)a->weights, (const K3SliceState *)a->state,
		(K3LayerBuffers *)a->buf_a, (K3LayerBuffers *)a->buf_b, (SparkGpuStream)a->stream, 0, 0,
		{ a->rows_a, a->rows_b }, a->first, a->count, a->seqs, a->commit, a->packed, a->ctx, a->sms };
}

static inline SparkGpuStream K3CtxStream(const K3SliceCtx *c, uint32_t s)
{
	if ( s >= K3_STREAM_NONE ) return 0;
	return s == 0u ? c->sm : (s == 1u ? c->sa : c->sb);
}

static inline void *K3CtxCollectiveLane(const K3SliceCtx *c, uint32_t lane)
{
	return lane == 0u ? c->state->collective_context : c->state->collective_pair_context;
}

static inline int32_t K3PairColl(const K3SliceCtx *c, uint32_t ls, uint32_t pc, uint32_t layer, uint32_t phase)
{
	const K3SliceState *st = c->state;
	SparkGpuStream main = c->sm, prod = K3CtxStream(c, pc & 3u);
	SparkGpuStream cons = (pc >> 2) == K3_STREAM_NONE ? 0 : K3CtxStream(c, pc >> 2);
	void *lane = K3CtxCollectiveLane(c, ls & 1u);
	if ( K3PairFence(st, main, prod) != 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	st->layer_collective(lane, main, layer, phase);
	if ( ls >> 1 )
		st->layer_collective(lane, main, layer, phase | K3_COLLECTIVE_FINISH);
	return cons ? K3PairFence(st, cons, main) : 0;
}

static inline uint16_t *K3CtxAccum(const K3LayerBuffers *b, uint32_t acc)
{
	return acc ? b->attnres_partial_bf16 : 0;
}

static inline int32_t K3CtxClearNorm(K3LayerBuffers *b, int32_t status)
{
	b->normed_ready = 0u;
	return status;
}

static inline void K3CtxBind(K3SliceCtx *c, uint32_t lane, uint32_t off, uint32_t layer)
{
	K3BindLayer(&c->weights[off], (lane ? c->b : c->a));
	K3BindLayerState(c->state, layer, (lane ? c->b : c->a));
}

static inline void K3CollA(K3SliceCtx *c, uint32_t layer, uint32_t phase)
{
	c->state->layer_collective(c->state->collective_context, c->sm, layer, phase);
}

static inline int32_t K3CtxAttnRes(K3SliceCtx *c, uint32_t lane, uint32_t site, uint32_t sources, uint32_t s)
{
	K3LayerBuffers *b = (lane ? c->b : c->a);
	const void *w = site == K3_ATTNRES_ATTENTION ? b->attnres_attn_weight : site == K3_ATTNRES_MLP ?
		b->attnres_mlp_weight : b->attnres_out_weight;
	const void *nw = site == K3_ATTNRES_ATTENTION ? b->attn_norm_weight : site == K3_ATTNRES_MLP ?
		b->mlp_norm_weight : 0;
	return K3AttnResWithNorm(b, w, nw, sources, c->rows[lane], K3CtxStream(c, s));
}

static inline int32_t K3CtxLatentMoe(K3SliceCtx *c, uint32_t ls, uint32_t rows, uint32_t packed, uint32_t phase)
{
	K3LayerBuffers *b = ((ls & 1u) ? c->b : c->a);
	if ( phase == 2u )
		b->fuse_shared_out = K3_EXPERT_CELLS(b) && b->tp_sharded &&
			c->state->layer_collective && c->state->fuse_shared_out ? 1u : 0u;
	int32_t st = K3LayerLatentMoeC(b, rows, packed, c->mps, K3CtxStream(c, ls >> 1), phase);
	if ( !phase )
		b->normed_ready = 0u;
	return st;
}

static inline int32_t K3CtxPrefetchRound(K3SliceCtx *c, uint32_t offset, uint32_t layer,
		uint32_t layer_count, uint32_t phase)
{
	K3LayerBuffers *b = c->a;
	b->defer_partial_add = !phase || (!c->state->tap_slab && (offset + 1u < layer_count ||
		layer + 1u == K3_LAYERS)) ? 1u : 0u;
	c->state->layer_collective(c->state->collective_context, c->sm, layer, phase);
	b->defer_partial_add = 0u;
	return 0;
}

static inline int32_t K3CtxTap(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t row_off, uint32_t s)
{
	const K3SliceState *st = c->state;
	const K3LayerBuffers *b = (lane ? c->b : c->a);
	uint32_t rows = c->rows[lane];
	if ( !st->tap_slab || st->tap_output[layer] < 0 ) return 0;
	return NormSkl2_lm_copy_rows_strided_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS,
		LmLaunchGridRows(rows), 1u, 0u, 1u,
		K3CtxStream(c, s), b->attnres_partial_bf16,
		st->tap_slab + (uint64_t)row_off * st->tap_row_stride + (uint64_t)st->tap_output[layer] * K3_HIDDEN,
		rows, K3_HIDDEN, st->tap_row_stride) == 0 ? 0 : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxCopyRows(K3SliceCtx *c, uint32_t lane, uint32_t s)
{
	const K3LayerBuffers *b = (lane ? c->b : c->a);
	return NormSkl2_lm_copy_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS,
		LmLaunchGridRows(c->rows[lane]), 1u, 0u, 1u,
		K3CtxStream(c, s), b->attnres_partial_bf16, b->hidden_bf16, c->rows[lane],
		K3_HIDDEN) == 0 ? 0 : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxPreAttention(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t s,
		uint32_t residual)
{
	int32_t st = layer > 0u && residual ? K3CtxAttnRes(c, lane, K3_ATTNRES_ATTENTION,
		K3_ATTN_SOURCES(layer), s) : 0;
	if ( st == 0 && K3_IS_BOUNDARY(layer) )
	{
		if (!layer) st = K3PartialSet((lane ? c->b : c->a), (lane ? c->b : c->a)->hidden_bf16, c->rows[lane],
		K3CtxStream(c, s));
		if ( !st ) st = K3BankStore((lane ? c->b : c->a), K3_BANK(layer), c->rows[lane],
		K3CtxStream(c, s));
	}
	return st;
}

static inline int32_t K3SchedMlaSelect(K3SliceCtx *c, uint32_t layer, uint32_t first_selected)
{
	SparkGpuStream main = c->sm;
	K3LayerBuffers *a = c->a;
	uint32_t rows = c->rows[0u], chunks = K3LayerIndexChunks(a, rows);
	int32_t status = 0;
	for ( uint32_t chunk = 0u; status == 0 && chunk < chunks; chunk++ )
	{
		a->index_chunk = chunk;
		if ( chunk > 0u || !first_selected ) status = K3LayerMlaIndexSelect(a, rows, main);
		if ( status != 0 ) break;
		K3CollA(c, layer, K3_COLLECTIVE_MLA_INDEX);
		status = K3LayerMlaIndexMerge(a, rows, main);
		if ( !status )
			K3CollA(c, layer, K3_COLLECTIVE_MLA_SELECTED);
	}
	return status;
}

static inline int32_t K3SchedPassOne(K3SliceCtx *c, K3LayerBuffers *a, uint32_t layer, uint32_t w)
{
	uint32_t rows = c->rows[0u];
	SparkGpuStream main = c->sm;
	int32_t st = 0;
	if ( w > 0u && a->shard_gather_windows > 1u ) {
		a->shard_gather_window = w;
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS);
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	}
	if ( a->shard_gather_expanded )
		st = K3LayerMlaExpandValues(a, rows, w, main);
	if ( !st )
		st = K3LayerMlaGatherPartialsC(a, rows, w, main);
	return !st ? K3LayerMlaShardFold(a, rows, w, main) : st;
}

static inline int32_t K3SchedPasses(
		K3SliceCtx *c, K3LayerBuffers *a, uint32_t layer, uint32_t rows, SparkGpuStream main)
{
	int32_t st = 0;
	uint32_t passes = K3LayerMlaPasses(a);
	if ( passes <= 1u ) {
		if ( a->shard_gather_expanded )
			st = K3LayerMlaExpandValues(a, rows, 0u, main);
		if ( !st )
			st = K3LayerMlaGatherPartialsC(a, rows, 0u, main);
		return !st ? K3LayerMlaGatherMerge(a, rows, main) : st;
	}
	for ( uint32_t w = 0u; w < passes && !st; w++ )
		st = K3SchedPassOne(c, a, layer, w);
	return !st ? K3LayerMlaShardFinish(a, rows, main) : st;
}

static inline int32_t K3SchedMlaGather(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	SparkGpuStream main = c->sm;
	K3LayerBuffers *a = c->a;
	uint32_t rows = c->rows[0u], has_keys = a->shard_gather_windows ? 1u : 0u;
	uint32_t first_sel = 0u;
	int32_t status = K3CtxClearNorm(a, K3LayerMlaQueryC(a, rows, c->mps, main));
	if ( status == 0 && has_keys ) status = K3LayerMlaGatherPackC(a, rows, main);
	if ( status != 0 ) return status;
	if ( has_keys ) {
		a->shard_gather_window = 0u;
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS);
	}
	status = K3LayerMlaGate(a, rows, c->mps, main);
	if ( !status ) status = K3LayerMlaIndexC(a, rows, c->mps, main);
	if ( status == 0 && K3LayerIndexChunks(a, rows) > 0u ) {
		a->index_chunk = 0u;
		status = K3LayerMlaIndexSelect(a, rows, main);
		first_sel = 1u;
	}
	if ( has_keys )
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	if ( !status ) status = K3SchedMlaSelect(c, layer, first_sel);
	if ( !status ) status = K3SchedPasses(c, a, layer, rows, main);
	return status != 0
		? status : K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->mps, main);
}

static inline int32_t K3SchedIdx(K3SliceCtx *c, K3LayerBuffers *a, uint32_t layer, uint32_t rows,
	SparkGpuStream main)
{
	int32_t status = K3LayerMlaIndexC(a, rows, c->mps, main);
	if ( status == 0 && K3LayerIndexChunks(a, rows) == 1u ) {
		a->index_chunk = 0u;
		status = K3LayerMlaIndexSelect(a, rows, main);
		K3CollA(c, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
		if ( status != 0 ) return status;
		K3CollA(c, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_BEGIN);
		status = K3LayerMlaGate(a, rows, c->mps, main);
		K3CollA(c, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_FINISH);
		if ( !status ) status = K3LayerMlaIndexMerge(a, rows, main);
		if ( !status )
			K3CollA(c, layer, K3_COLLECTIVE_MLA_SELECTED);
		return status;
	}
	if ( !status ) status = K3LayerMlaGate(a, rows, c->mps, main);
	K3CollA(c, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
	return status == 0 ? K3SchedMlaSelect(c, layer, 0u) : status;
}

static inline int32_t K3SchedMlaShard(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->a;
	uint32_t rows = c->rows[0u];
	SparkGpuStream main = c->sm;
	if ( !c->state->layer_collective ) return LM_LAUNCH_ERR_SHAPE;
	if ( a->shard_gather ) return K3SchedMlaGather(c, layer, accumulate);
	int32_t st = K3_MLA_DOWN_SLICED(a, rows)
		? K3CtxClearNorm(a, K3LayerMlaDownSlice(a, rows, main))
		: K3CtxClearNorm(a, K3LayerMlaDownC(a, rows, c->mps, main));
	if ( st ) return st;
	if ( K3_MLA_DOWN_SLICED(a, rows) )
		K3CollA(c, layer, K3_COLLECTIVE_MLA_DOWN);
	st = K3LayerMlaUpC(a, rows, c->mps, main);
	if ( st ) return st;
	K3CollA(c, layer, K3_COLLECTIVE_MLA_QUERY);
	st = K3SchedIdx(c, a, layer, rows, main);
	if ( !st ) st = K3LayerMlaShardPartialsC(a, rows, main);
	if ( st ) return st;
	K3CollA(c, layer, K3_COLLECTIVE_MLA_PARTIALS);
	st = K3LayerMlaShardMerge(a, rows, main);
	return st ? st : K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->mps, main);
}

static inline int32_t K3SchedMlaMha(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->a;
	uint32_t rows = c->rows[0u];
	SparkGpuStream main = c->sm;
	int32_t st = K3CtxClearNorm(a, K3LayerMlaDownC(a, rows, c->mps, main));
	if ( !st ) st = K3LayerMhaUpC(a, rows, c->mps, main);
	if ( st ) return st;
	K3CollA(c, layer, K3_COLLECTIVE_MLA_MHA_QUERY);
	st = K3LayerMlaGate(a, rows, c->mps, main);
	K3CollA(c, layer, K3_COLLECTIVE_MLA_MHA_QUERY | K3_COLLECTIVE_FINISH);
	if ( !st ) st = K3LayerMhaPartialsC(a, rows, main);
	if ( st ) return st;
	K3CollA(c, layer, K3_COLLECTIVE_MLA_MHA_PARTIALS);
	st = K3LayerMhaMerge(a, rows, main);
	return st ? st : K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->mps, main);
}

static inline int32_t K3SchedAttention(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	SparkGpuStream main = c->sm;
	K3LayerBuffers *a = c->a;
	if ( K3_IS_KDA(layer) ) return K3CtxClearNorm(a, K3LayerKdaC(a, c->rows[0u], c->seqs,
		c->commit, K3CtxAccum(a, accumulate), c->mps, main));
	if ( !K3_IS_MLA(layer) ) return LM_LAUNCH_ERR_SHAPE;
	if ( a->kv_shard.degree > 1u && a->shard_mha ) return K3SchedMlaMha(c, layer, accumulate);
	if ( a->kv_shard.degree > 1u ) return K3SchedMlaShard(c, layer, accumulate);
	return K3CtxClearNorm(a, K3LayerMlaC(a, c->rows[0u], c->ctx, K3CtxAccum(a, accumulate),
		c->mps, main));
}

static inline int32_t K3SchedCellsMoe(K3SliceCtx *c, uint32_t layer)
{
	SparkGpuStream main = c->sm;
	K3LayerBuffers *a = c->a;
	uint32_t rows = c->rows[0u], packed = c->packed;
	if ( !c->state->layer_collective || !a->tp_sharded ) return LM_LAUNCH_ERR_SHAPE;
	int32_t status = K3CtxLatentMoe(c, 0u, rows, packed, 0u);
	if ( status != 0 ) return status;
	K3CollA(c, layer, 2u);
	status = K3LayerSharedUpC(a, rows, a->shared_mid_bf16, c->mps, main);
	K3CollA(c, layer, 2u | K3_COLLECTIVE_FINISH);
	if ( !status ) status = K3LayerMoeSelect(a, rows, packed, main);
	if ( status == 0 &&
		c->state->lazy_acquire ) status = c->state->lazy_acquire(c->state->lazy_context, layer,
		a, main);
	if ( !status ) status = K3CtxLatentMoe(c, 0u, rows, packed, 1u);
	if ( status != 0 ) return status;
	K3CollA(c, layer, 3u);
	status = K3LayerSharedDownC(a, rows, a->shared_mid_bf16, c->mps, main);
	K3CollA(c, layer, 3u | K3_COLLECTIVE_FINISH);
	return status ? status : K3CtxLatentMoe(c, 0u, rows, packed, 2u);
}

static inline int32_t K3SchedMlp(K3SliceCtx *c, uint32_t layer)
{
	SparkGpuStream main = c->sm;
	K3LayerBuffers *a = c->a;
	uint32_t rows = c->rows[0u], packed = c->packed;
	if ( !K3_IS_ROUTED(layer) ) return K3CtxClearNorm(a, K3LayerDenseMlpC(a, rows, c->mps, main));
	if ( K3_EXPERT_CELLS(a) ) return K3SchedCellsMoe(c, layer);
	int32_t status;
	if ( c->state->lazy_acquire )
	{
		status = K3CtxClearNorm(a, K3LayerMoeRouteC(a, rows, packed, c->mps, main));
		if ( !status ) status = c->state->lazy_acquire(c->state->lazy_context, layer,
		a, main);
		if ( !status ) status = K3LayerMoeWeightedC(a, rows, packed, c->mps, main, 0u);
	}
	else status = K3CtxLatentMoe(c, 0u, rows, packed, 0u);
	if ( status == 0 && c->state->layer_collective ) K3CollA(c, layer, 2u);
	if ( !status ) status = K3LayerMoeWeightedC(a, rows, packed, c->mps, main, 1u);
	if ( status == 0 && a->tp_sharded )
	{
		if ( !c->state->layer_collective ) return LM_LAUNCH_ERR_SHAPE;
		K3CollA(c, layer, 3u);
		status = K3CtxLatentMoe(c, 0u, rows, packed, 2u);
	}
	return status;
}

#define K3_PAIR_DO(call) do { if ( !status ) status = (call); } while ( 0 )

static inline int32_t K3PairWinStep(K3SliceCtx *c, uint32_t layer, uint32_t w, uint32_t windows, uint32_t landing)
{
	K3LayerBuffers *a = c->a, *b = c->b;
	SparkGpuStream main = c->sm, sa = c->sa, sb = c->sb;
	int32_t status = a->shard_gather_expanded ? K3LayerMlaExpandValues(a, c->rows[0], w, sa) : 0;
	K3_PAIR_DO(K3LayerMlaGatherPartialsC(a, c->rows[0], w, sa));
	K3_PAIR_DO(K3LayerMlaShardFold(a, c->rows[0], w, sa));
	K3_PAIR_DO(K3PairFence(c->state, sb, sa));
	K3_PAIR_DO(K3LayerMlaGatherPartialsC(b, c->rows[1], w, sb));
	K3_PAIR_DO(K3LayerMlaShardFold(b, c->rows[1], w, sb));
	if ( !status && w + 1u < windows ) {
		K3_PAIR_DO(K3PairFence(c->state, sa, main));
		K3_PAIR_DO(K3PairFence(c->state, sa, sb));
	}
	if ( !status && landing && w + 2u < windows ) {
		status = K3PairFence(c->state, main, sb);
		a->shard_gather_window = w + 2u;
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS);
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	}
	return status;
}

static inline int32_t K3PairMlaWin(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->a, *b = c->b;
	uint32_t windows = K3LayerMlaPasses(a), landing = a->shard_gather_windows > 1u;
	uint32_t ok_w = windows >= 2u && K3LayerMlaPasses(b) == windows;
	if ( !ok_w || b->shard_gather_windows != a->shard_gather_windows ||
			b->shard_gather_expanded != a->shard_gather_expanded )
		return LM_LAUNCH_ERR_SHAPE;
	if ( landing ) {
		a->shard_gather_window = 1u;
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS);
		K3CollA(c, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	}
	int32_t status = 0;
	for ( uint32_t w = 0u; w < windows && !status; w++ )
		status = K3PairWinStep(c, layer, w, windows, landing);
	return status;
}

static inline int32_t K3SliceLayerAttn(K3SliceCtx *c, uint32_t off, uint32_t layer)
{
	K3LayerBuffers *b = c->a;
	K3CtxBind(c, 0u, off, layer);
	int32_t s = K3CtxPreAttention(c, 0u, layer, 0u, 1u);
	if ( s ) return K3SliceFailure(layer, "pre-attention", s);
	s = K3SchedAttention(c, layer, !K3_IS_BOUNDARY(layer));
	if ( s ) return K3SliceFailure(layer, "attention", s);
	if ( K3_IS_BOUNDARY(layer) && !b->tp_sharded ) {
		s = K3PartialSet(b, b->hidden_bf16, c->rows[0], c->sm);
		if ( s ) return K3SliceFailure(layer, "partial-set", s);
	}
	if ( c->state->layer_collective ) {
		s = K3CtxPrefetchRound(c, off, layer, c->count, 0u);
		if ( s ) return K3SliceFailure(layer, "attention-round", s);
	}
	return 0;
}

static inline int32_t K3SliceLayerStep(K3SliceCtx *c, uint32_t off, uint32_t layer)
{
	const K3SliceState *st = c->state;
	if ( layer >= K3_LAYERS ) return K3SliceFailure(layer, "shape", LM_LAUNCH_ERR_SHAPE);
	int32_t s = K3SliceLayerAttn(c, off, layer);
	if ( s ) return s;
	s = K3CtxAttnRes(c, 0u, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), 0u);
	if ( s ) return K3SliceFailure(layer, "mlp-attnres", s);
	s = K3SchedMlp(c, layer);
	if ( s ) {
		const char *ph = st->lazy_acquire ? "routed-lazy" : "routed";
		return K3SliceFailure(layer, K3_IS_ROUTED(layer) ? ph : "dense", s);
	}
	if ( st->layer_collective ) {
		s = K3CtxPrefetchRound(c, off, layer, c->count, 1u);
		if ( s ) return K3SliceFailure(layer, "mlp-round", s);
	}
	if ( st->lazy_release ) st->lazy_release(st->lazy_context, layer);
	s = K3CtxTap(c, 0u, layer, 0u, 0u);
	return s ? K3SliceFailure(layer, "tap", s) : 0;
}

static inline int32_t K3LaunchSliceC(const K3StageArgs *arg)
{
	K3SliceCtx c;
	K3SliceCtxInit(&c, arg);
	for ( uint32_t off = 0u; off < c.count; ++off ) {
		int32_t st = K3SliceLayerStep(&c, off, c.first + off);
		if ( st ) return st;
	}
	return c.first + c.count == K3_LAYERS
		? K3CtxAttnRes(&c, 0u, K3_ATTNRES_OUT, K3_OUT_SOURCES, 0u)
		: K3CtxCopyRows(&c, 0u, 0u);
}

static inline int32_t K3PairMlaTail(K3SliceCtx *c, uint32_t layer, uint32_t row_shard)
{
	SparkGpuStream main = c->sm, sa = c->sa, sb = c->sb;
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->a, *b = c->b;
	uint32_t ra = c->rows[0], rb = c->rows[1], mps = c->mps;
	int32_t status = 0;
	if ( K3LayerMlaPasses(a) <= 1u ) {
		if ( a->shard_gather_windows ) K3_PAIR_DO(K3PairFence(st, sb, main));
		if ( a->shard_gather_expanded ) {
			if ( !a->shard_gather_windows ) K3_PAIR_DO(K3PairFence(st, sa, sb));
			K3_PAIR_DO(K3LayerMlaExpandValues(a, ra, 0u, sa));
		}
		K3_PAIR_DO(K3LayerMlaGatherPartialsC(a, ra, 0u, sa));
		K3_PAIR_DO(K3LayerMlaGatherMerge(a, ra, sa));
		K3_PAIR_DO(K3LayerMlaOutputC(a, ra, 0, 1u, mps, sa));
		K3_PAIR_DO(K3PairFence(st, sb, sa));
		K3_PAIR_DO(K3PairColl(c, 0u, 5u, layer, row_shard));
		K3_PAIR_DO(K3LayerMlaGatherPartialsC(b, rb, 0u, sb));
		K3_PAIR_DO(K3LayerMlaGatherMerge(b, rb, sb));
		return !status ? K3LayerMlaOutputC(b, rb, 0, 1u, mps, sb) : status;
	}
	K3_PAIR_DO(K3PairMlaWin(c, layer));
	K3_PAIR_DO(K3LayerMlaShardFinish(a, ra, sa));
	K3_PAIR_DO(K3LayerMlaOutputC(a, ra, 0, 1u, mps, sa));
	K3_PAIR_DO(K3PairFence(st, sb, sa));
	K3_PAIR_DO(K3PairColl(c, 0u, 5u, layer, row_shard));
	K3_PAIR_DO(K3LayerMlaShardFinish(b, rb, sb));
	return !status ? K3LayerMlaOutputC(b, rb, 0, 1u, mps, sb) : status;
}

static inline int32_t K3PairMla(K3SliceCtx *c, uint32_t layer, uint32_t row_shard)
{
	SparkGpuStream main = c->sm, sa = c->sa, sb = c->sb;
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->a, *b = c->b;
	uint32_t ra = c->rows[0], rb = c->rows[1], mps = c->mps;
	int32_t status = 0;
	K3_PAIR_DO(K3CtxClearNorm(a, K3LayerMlaQueryC(a, ra, mps, sa)));
	K3_PAIR_DO(K3PairFence(st, sb, sa));
	K3_PAIR_DO(K3CtxPreAttention(c, 1u, layer, 2u, !row_shard));
	K3_PAIR_DO(K3CtxClearNorm(b, K3LayerMlaQueryC(b, rb, mps, sb)));
	K3_PAIR_DO(K3LayerMlaGatherPackC(a, ra, sb));
	a->shard_gather_window = 0u;
	if ( a->shard_gather_windows )
		K3_PAIR_DO(a->shard_gather_prefetched ? K3PairFence(st, main, sb) :
			K3PairColl(c, 2u, 14u, layer, K3_COLLECTIVE_MLA_KEYS));
	a->shard_gather_prefetched = 0u;
	K3_PAIR_DO(K3LayerMlaGate(a, ra, mps, sa));
	if ( a->shard_gather_windows ) K3_PAIR_DO(K3PairFence(st, sa, main));
	K3_PAIR_DO(K3LayerMlaGate(b, rb, mps, sb));
	return !status ? K3PairMlaTail(c, layer, row_shard) : status;
}

static inline int32_t K3PairMoeDown(K3SliceCtx *c, uint32_t layer, uint32_t row_shard)
{
	SparkGpuStream sa = c->sa, sb = c->sb;
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->a, *b = c->b;
	uint32_t ra = c->rows[0], rb = c->rows[1], tot = ra + rb, mps = c->mps;
	int32_t status = 0;
	K3_PAIR_DO(K3LayerMoeSelect(a, tot, tot * K3_TOP_K, sa));
	if ( !status && st->lazy_acquire )
		status = st->lazy_acquire(st->lazy_context, layer, a, sa);
	K3_PAIR_DO(K3CtxLatentMoe(c, 2u, tot, tot * K3_TOP_K, 1u));
	K3_PAIR_DO(K3PairColl(c, 2u, 5u, layer, 3u));
	K3_PAIR_DO(K3LayerSharedDownC(b, rb, b->shared_mid_bf16, mps, sb));
	K3_PAIR_DO(K3PairColl(c, 3u, 9u, layer, 3u));
	K3_PAIR_DO(K3LayerSharedDownC(a, ra, a->shared_mid_bf16, mps, sa));
	K3_PAIR_DO(K3CtxLatentMoe(c, 2u, ra, ra * K3_TOP_K, 2u));
	K3_PAIR_DO(K3PairColl(c, 0u, 5u, layer, 1u | row_shard));
	K3_PAIR_DO(K3CtxLatentMoe(c, 5u, rb, rb * K3_TOP_K, 2u));
	K3_PAIR_DO(K3PairColl(c, 1u, 10u, layer, 1u | row_shard));
	return status;
}

static inline int32_t K3PairRouted(K3SliceCtx *c, uint32_t next_mla, uint32_t layer, uint32_t row_shard)
{
	SparkGpuStream main = c->sm, sa = c->sa, sb = c->sb;
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->a, *b = c->b;
	uint32_t ra = c->rows[0], rb = c->rows[1], mps = c->mps;
	int32_t status = 0;
	K3_PAIR_DO(K3CtxLatentMoe(c, 2u, ra, ra * K3_TOP_K, 0u));
	K3_PAIR_DO(K3PairColl(c, 2u, 13u, layer, 2u));
	K3_PAIR_DO(K3LayerSharedUpC(a, ra, a->shared_mid_bf16, mps, sa));
	K3_PAIR_DO(K3PairFence(st, sa, main));
	if ( !row_shard ) K3_PAIR_DO(K3CtxAttnRes(c, 1u, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), 2u));
	K3_PAIR_DO(K3CtxLatentMoe(c, 5u, rb, rb * K3_TOP_K, 0u));
	K3_PAIR_DO(K3PairColl(c, 3u, 14u, layer, 2u));
	K3_PAIR_DO(K3LayerSharedUpC(b, rb, b->shared_mid_bf16, mps, sb));
	K3_PAIR_DO(K3PairFence(st, sa, main));
	K3_PAIR_DO(K3PairFence(st, sa, sb));
	uint32_t pref = a->shard_gather && a->shard_gather_windows > 1u && a->shard_gather_history;
	if ( !status && next_mla && pref ) {
		K3_PAIR_DO(K3LayerMlaPrefetchPackC(a, ra, &st->mla_cache[((layer + 1u) / 4u) - st->first_mla_index], 1u, sb));
		a->shard_gather_window = 0u;
		K3_PAIR_DO(K3PairColl(c, 2u, 14u, layer + 1u, K3_COLLECTIVE_MLA_KEYS));
		if ( !status ) a->shard_gather_prefetched = 1u;
	}
	return !status ? K3PairMoeDown(c, layer, row_shard) : status;
}

static inline int32_t K3PairFinish(K3SliceCtx *c, uint32_t rs)
{
	int32_t status = 0;
	if ( c->first + c->count == K3_LAYERS ) {
		if ( !rs ) {
			K3_PAIR_DO(K3CtxAttnRes(c, 0u, K3_ATTNRES_OUT, K3_OUT_SOURCES, 1u));
			K3_PAIR_DO(K3CtxAttnRes(c, 1u, K3_ATTNRES_OUT, K3_OUT_SOURCES, 2u));
		}
	} else {
		K3_PAIR_DO(K3CtxCopyRows(c, 0u, 1u));
		K3_PAIR_DO(K3CtxCopyRows(c, 1u, 2u));
	}
	K3_PAIR_DO(K3PairFence(c->state, c->sm, c->sa));
	K3_PAIR_DO(K3PairFence(c->state, c->sm, c->sb));
	return status;
}

static inline int32_t K3PairFeed(K3SliceCtx *c, uint32_t nmla, uint32_t layer, uint32_t rs)
{
	K3LayerBuffers *a = c->a, *b = c->b;
	int32_t status = 0;
	if ( !rs ) K3_PAIR_DO(K3CtxAttnRes(c, 0u, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), 1u));
	if ( K3_IS_ROUTED(layer) ) {
		K3_PAIR_DO(K3PairRouted(c, nmla, layer, rs));
		return status ? K3SliceFailure(layer, "pair-routed", status) : status;
	}
	K3_PAIR_DO(K3CtxClearNorm(a, K3LayerDenseMlpC(a, c->rows[0], c->mps, c->sa)));
	K3_PAIR_DO(K3PairColl(c, 0u, 5u, layer, 1u | rs));
	if ( !rs ) K3_PAIR_DO(K3CtxAttnRes(c, 1u, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), 2u));
	K3_PAIR_DO(K3CtxClearNorm(b, K3LayerDenseMlpC(b, c->rows[1], c->mps, c->sb)));
	K3_PAIR_DO(K3PairColl(c, 1u, 10u, layer, 1u | rs));
	return status ? K3SliceFailure(layer, "pair-dense", status) : status;
}

static inline int32_t K3PairStepOff(K3SliceCtx *c, uint32_t off, uint32_t rs)
{
	K3LayerBuffers *a = c->a, *b = c->b;
	const K3SliceState *st = c->state;
	uint32_t layer = c->first + off, ra = c->rows[0], rb = c->rows[1], mps = c->mps;
	int32_t status = 0;
	K3CtxBind(c, 0u, off, layer);
	K3CtxBind(c, 1u, off, layer);
	K3_PAIR_DO(K3CtxPreAttention(c, 0u, layer, 1u, !rs));
	if ( K3_IS_KDA(layer) ) {
		K3_PAIR_DO(K3CtxClearNorm(a, K3LayerKdaC(a, ra, 1u, c->commit, 0, mps, c->sa)));
		K3_PAIR_DO(K3PairFence(st, c->sb, c->sa));
		K3_PAIR_DO(K3PairColl(c, 0u, 5u, layer, rs));
		K3_PAIR_DO(K3CtxPreAttention(c, 1u, layer, 2u, !rs));
		K3_PAIR_DO(K3CtxClearNorm(b, K3LayerKdaC(b, rb, 1u, c->commit, 0, mps, c->sb)));
	} else
		K3_PAIR_DO(K3PairMla(c, layer, rs));
	K3_PAIR_DO(K3PairColl(c, 1u, 10u, layer, rs));
	if ( status ) return K3SliceFailure(layer, "pair-attention", status);
	a->attnres_next_weight = off + 1u < c->count ? c->weights[off + 1u].attnres_attn_weight : a->attnres_out_weight;
	b->attnres_next_weight = a->attnres_next_weight;
	status = K3PairFeed(c, off + 1u < c->count && K3_IS_MLA(layer + 1u), layer, rs);
	if ( status ) return status;
	if ( st->lazy_release ) st->lazy_release(st->lazy_context, layer);
	if ( !rs ) {
		K3_PAIR_DO(K3CtxTap(c, 0u, layer, 0u, 1u));
		K3_PAIR_DO(K3CtxTap(c, 1u, layer, ra, 2u));
	}
	return status;
}

static inline int32_t K3RunSlicePair(const K3StageArgs *arg)
{
	K3SliceCtx c;
	K3SliceCtxInit(&c, arg);
	K3LayerBuffers *a = c.a, *b = c.b;
	uint32_t full = !c.first && c.count == K3_LAYERS;
	uint32_t rs = (full && a->attnres_score_f32 && b->attnres_score_f32) ? K3_COLLECTIVE_ROWS : 0u;
	c.sa = (SparkGpuStream)(uintptr_t)c.state->pair_stream_a;
	c.sb = (SparkGpuStream)(uintptr_t)c.state->pair_stream_b;
	if ( !K3PairReady(c.state, a, b, c.rows[0], c.rows[1]) ) return LM_LAUNCH_ERR_SHAPE;
	int32_t status = 0;
	K3_PAIR_DO(K3PairFence(c.state, c.sa, c.sm));
	K3_PAIR_DO(K3PairFence(c.state, c.sb, c.sm));
	for ( uint32_t off = 0u; off < c.count && !status; ++off ) {
		if ( c.first + off >= K3_LAYERS ) return K3SliceFailure(c.first + off, "shape", LM_LAUNCH_ERR_SHAPE);
		status = K3PairStepOff(&c, off, rs);
	}
	return status ? status : K3PairFinish(&c, rs);
}
#undef K3_PAIR_DO

static inline int32_t K3RunSliceHalf(const K3StageArgs *arg)
{
	K3SliceCtx c;
	K3SliceCtxInit(&c, arg);
	K3LayerBuffers *b = c.a;
	uint32_t layer = c.first, ph = c.count, rows = c.rows[0];
	if ( !ph ) {
		K3CtxBind(&c, 0u, 0u, layer);
		int32_t st = K3CtxPreAttention(&c, 0u, layer, 0u, 1u);
		if ( !st ) st = K3SchedAttention(&c, layer, !K3_IS_BOUNDARY(layer));
		if ( st ) return st;
		return K3_IS_BOUNDARY(layer) && !b->tp_sharded
			? K3PartialSet(b, b->hidden_bf16, rows, c.sm) : 0;
	}
	if ( !K3_IS_ROUTED(layer) || ph == 1u ) {
		int32_t st = K3CtxAttnRes(&c, 0u, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), 0u);
		if ( st ) return st;
		return !K3_IS_ROUTED(layer)
			? K3CtxClearNorm(b, K3LayerDenseMlpC(b, rows, c.mps, c.sm))
			: K3CtxLatentMoe(&c, 0u, rows, c.packed, 0u);
	}
	return K3CtxLatentMoe(&c, 0u, rows, c.packed, ph == 2u ? 1u : 2u);
}

static inline uint32_t K3FoldValid(const K3StageArgs *a, const K3SliceState *st)
{
	if ( !a->weights || !st || !a->buf_a || !a->row_begin ) return 0u;
	if ( !a->accepted || a->first > K3_LAYERS || a->count > K3_LAYERS - a->first ) return 0u;
	if ( !a->seqs || a->seqs > st->sequences || !st->verify_rows || !st->replay_active ) return 0u;
	if ( !st->replay_conv_q || !st->replay_conv_k || !st->replay_conv_v ) return 0u;
	if ( !st->replay_retention || !st->replay_write_gate ) return 0u;
	return a->rows_a && a->rows_a <= st->verify_rows ? 1u : 0u;
}

static inline int32_t K3FoldAcceptedC(const K3StageArgs *a)
{
	const K3LayerWeights *weights = (const K3LayerWeights *)a->weights;
	const K3SliceState *state = (const K3SliceState *)a->state;
	K3LayerBuffers *buffers = (K3LayerBuffers *)a->buf_a;
	SparkGpuStream stream = (SparkGpuStream)a->stream;
	if ( !K3FoldValid(a, state) || state->kda_state_bf16 != 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	for ( uint32_t layer = a->first; layer < a->first + a->count; ++layer ) {
		if ( !K3_IS_KDA(layer) ) continue;
		K3BindLayer(&weights[layer - a->first], buffers);
		K3BindLayerState(state, layer, buffers);
		uint32_t rh = K3_RANK_DIM(buffers, kda_heads_rank, K3_KDA_HEADS);
		uint32_t rqk = rh * K3_KDA_KEY_DIM, rv = rh * K3_KDA_VALUE_DIM;
		uint32_t sb = (uint32_t)K3_KDA_RANK_STATE_SLOT_BYTES(rh, 0u);
		if ( buffers->tp_rank * rh + rh > K3_KDA_HEADS || rh != state->kda_rank_heads )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		const LmCausalConvStreamsC cv = {
			{ buffers->kda_q_window, buffers->kda_k_window, buffers->kda_v_window },
			{ buffers->replay_conv_q, buffers->replay_conv_k, buffers->replay_conv_v },
			{ buffers->kda_q_conv_weight, buffers->kda_k_conv_weight, buffers->kda_v_conv_weight },
			{ buffers->query_bf16, buffers->key_bf16, buffers->value_bf16 }, { rqk, rqk, rv } };
		uint32_t ok_c = LmCausalConvStreamsLaunchC(K3_KDA_CONV_KERNEL, LM_CONV_SWISH, 1u, &cv,
			buffers->kda_state_index, a->row_begin, a->accepted, a->seqs, 1u,
			a->row_indices, a->rows_a, stream, 0) == 0;
		uint32_t ok_n = ok_c && K3Skl2_k3_fold_l2_norm_128(a->rows_a, rh, 1u, 0u, 1u, stream,
			buffers->query_bf16, buffers->key_bf16, rh, a->rows_a, (float)K3_RMS_EPSILON) == 0;
		if ( !ok_n || LmDeltaRuleColumnLaunchC(K3_KDA_VALUE_DIM, buffers->kda_state_pool, sb, buffers->kda_state_index,
				a->row_begin, a->accepted, buffers->query_bf16, buffers->key_bf16, buffers->value_bf16,
				buffers->replay_retention, buffers->replay_write_gate, buffers->attention_out_bf16,
				rh, 1u, a->seqs, 1u, a->row_indices, stream, 0, 0, 0) )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return 0;
}
