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
	const uint32_t mla_i = (layer / 4u) - st->first_mla_index,
		kda_i = (layer - (layer / 4u)) - st->first_kda_index;
	const uint64_t seqs = st->sequences, heads = st->kda_rank_heads, kseq = (uint64_t)kda_i * seqs;
	const uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(st->kda_rank_heads, st->kda_state_bf16);
	const uint64_t rrows = st->replay_active ? st->verify_rows : 0u, krh = (uint64_t)kda_i * rrows * heads;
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
	return SparkGpuEventRecord(f, signaler) == SPARK_GPU_SUCCESS && SparkGpuStreamWaitEvent(waiter, f,
		0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3PairRound(const K3SliceState *st, void *lane, SparkGpuStream main,
		SparkGpuStream prod, SparkGpuStream cons, uint32_t layer, uint32_t phase, uint32_t split)
{
	if ( K3PairFence(st, main, prod) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	st->layer_collective(lane, main, layer, phase);
	if ( split ) st->layer_collective(lane, main, layer, phase | K3_COLLECTIVE_FINISH);
	return cons != 0 ? K3PairFence(st, cons, main) : LM_LAUNCH_OK;
}

typedef struct K3SliceCtx
{
	const K3LayerWeights *weights;
	const K3SliceState *state;
	K3LayerBuffers *buffers[2];
	SparkGpuStream streams[3];
	uint32_t rows[2], sequences, commit, packed_rows, context, multiprocessors;
} K3SliceCtx;

static inline void K3SliceCtxInit(K3SliceCtx *c, const K3LayerWeights *w, const K3SliceState *st,
		K3LayerBuffers *a, K3LayerBuffers *b,
	uint32_t ra, uint32_t rb, uint32_t seqs, uint32_t commit, uint32_t packed, uint32_t ctx,
		uint32_t mps, SparkGpuStream stream)
{
	memset(c, 0, sizeof(*c));
	c->weights = w;
	c->state = st;
	c->buffers[K3_LANE_A] = a;
	c->buffers[K3_LANE_B] = b;
	c->streams[K3_STREAM_MAIN] = stream;
	c->rows[K3_LANE_A] = ra;
	c->rows[K3_LANE_B] = rb;
	c->sequences = seqs;
	c->commit = commit;
	c->packed_rows = packed;
	c->context = ctx;
	c->multiprocessors = mps;
}

static inline SparkGpuStream K3CtxStream(const K3SliceCtx *c,
		uint32_t s) { return s == K3_STREAM_NONE ? 0 : c->streams[s]; }
static inline void *K3CtxCollectiveLane(const K3SliceCtx *c,
		uint32_t lane) { return lane == K3_LANE_A ? c->state->collective_context :
		c->state->collective_pair_context; }
static inline uint16_t *K3CtxAccum(const K3LayerBuffers *b, uint32_t acc) { return acc ?
		b->attnres_partial_bf16 : (uint16_t *)0; }
static inline int32_t K3CtxClearNorm(K3LayerBuffers *b, int32_t status)
{
	b->normed_ready = 0u;
	return status;
}
static inline void K3CtxBind(K3SliceCtx *c, uint32_t lane, uint32_t off,
		uint32_t layer) { K3BindLayer(&c->weights[off], c->buffers[lane]); K3BindLayerState(c->state, layer,
		c->buffers[lane]); }
static inline void K3CtxCollective(K3SliceCtx *c, uint32_t lane, uint32_t s, uint32_t layer,
		uint32_t phase) { c->state->layer_collective(K3CtxCollectiveLane(c, lane), K3CtxStream(c, s), layer,
		phase); }

static inline int32_t K3CtxAttnRes(K3SliceCtx *c, uint32_t lane, uint32_t site, uint32_t sources, uint32_t s)
{
	K3LayerBuffers *b = c->buffers[lane];
	const void *w = site == K3_ATTNRES_ATTENTION ? b->attnres_attn_weight : site == K3_ATTNRES_MLP ?
		b->attnres_mlp_weight : b->attnres_out_weight;
	const void *nw = site == K3_ATTNRES_ATTENTION ? b->attn_norm_weight : site == K3_ATTNRES_MLP ?
		b->mlp_norm_weight : (const void *)0;
	return K3AttnResWithNorm(b, w, nw, sources, c->rows[lane], K3CtxStream(c, s));
}

static inline int32_t K3CtxLatentMoe(K3SliceCtx *c, uint32_t lane, uint32_t rows, uint32_t packed,
		uint32_t phase, uint32_t s)
{
	K3LayerBuffers *b = c->buffers[lane];
	if ( phase == 2u ) b->fuse_shared_out = K3_EXPERT_CELLS(b) && b->tp_sharded &&
		c->state->layer_collective && c->state->fuse_shared_out ? 1u : 0u;
	const int32_t st = K3LayerLatentMoeC(b, rows, packed, c->multiprocessors, K3CtxStream(c, s), phase);
	if (!phase) b->normed_ready = 0u;
	return st;
}

static inline int32_t K3CtxPrefetchRound(K3SliceCtx *c, uint32_t offset, uint32_t layer,
		uint32_t layer_count, uint32_t phase)
{
	K3LayerBuffers *b = c->buffers[K3_LANE_A];
	b->defer_partial_add = !phase || (!c->state->tap_slab && (offset + 1u < layer_count ||
		layer + 1u == K3_LAYERS)) ? 1u : 0u;
	c->state->layer_collective(c->state->collective_context, K3CtxStream(c, K3_STREAM_MAIN), layer, phase);
	b->defer_partial_add = 0u;
	return LM_LAUNCH_OK;
}

static inline int32_t K3CtxTap(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t row_off, uint32_t s)
{
	const K3SliceState *st = c->state;
	const K3LayerBuffers *b = c->buffers[lane];
	const uint32_t rows = c->rows[lane];
	if ( !st->tap_slab || st->tap_output[layer] < 0 ) return LM_LAUNCH_OK;
	return NormSkl2_lm_copy_rows_strided_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS,
		LmLaunchGridRows(rows), 1u, 0u, 1u,
		K3CtxStream(c, s), b->attnres_partial_bf16,
		st->tap_slab + (uint64_t)row_off * st->tap_row_stride + (uint64_t)st->tap_output[layer] * K3_HIDDEN,
		rows, K3_HIDDEN, st->tap_row_stride) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxCopyRows(K3SliceCtx *c, uint32_t lane, uint32_t s)
{
	const K3LayerBuffers *b = c->buffers[lane];
	return NormSkl2_lm_copy_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS,
		LmLaunchGridRows(c->rows[lane]), 1u, 0u, 1u,
		K3CtxStream(c, s), b->attnres_partial_bf16, b->hidden_bf16, c->rows[lane],
		K3_HIDDEN) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxPreAttention(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t s,
		uint32_t residual)
{
	int32_t st = layer > 0u && residual ? K3CtxAttnRes(c, lane, K3_ATTNRES_ATTENTION,
		K3_ATTN_SOURCES(layer), s) : LM_LAUNCH_OK;
	if ( st == 0 && K3_IS_BOUNDARY(layer) )
	{
		if (!layer) st = K3PartialSet(c->buffers[lane], c->buffers[lane]->hidden_bf16, c->rows[lane],
		K3CtxStream(c, s));
		if ( st == 0 ) st = K3BankStore(c->buffers[lane], K3_BANK(layer), c->rows[lane],
		K3CtxStream(c, s));
	}
	return st;
}

static inline int32_t K3SchedMlaSelect(K3SliceCtx *c, uint32_t layer, uint32_t first_selected)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], chunks = K3LayerIndexChunks(a, rows);
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status = LM_LAUNCH_OK;
	for ( uint32_t chunk = 0u; status == 0 && chunk < chunks; chunk++ )
	{
		a->index_chunk = chunk;
		if ( chunk > 0u || !first_selected ) status = K3LayerMlaIndexSelect(a, rows, main);
		if ( status != LM_LAUNCH_OK ) break;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX);
		if ( (status = K3LayerMlaIndexMerge(a, rows, main)) == 0 )
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_SELECTED);
	}
	return status;
}

static inline int32_t K3SchedPasses(K3SliceCtx *c, K3LayerBuffers *a, uint32_t layer, uint32_t rows,
	SparkGpuStream main)
{
	int32_t status = LM_LAUNCH_OK;
	const uint32_t passes = K3LayerMlaPasses(a);
	if ( passes <= 1u ) {
		if ( a->shard_gather_expanded ) status = K3LayerMlaExpandValues(a, rows, 0u, main);
		if ( status == 0 ) status = K3LayerMlaGatherPartialsC(a, rows, 0u, main);
		if ( status == 0 ) status = K3LayerMlaGatherMerge(a, rows, main);
		return status;
	}
	for ( uint32_t w = 0u; w < passes && status == 0; w++ ) {
		if ( w > 0u && a->shard_gather_windows > 1u ) {
			a->shard_gather_window = w;
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
		}
		if ( a->shard_gather_expanded ) status = K3LayerMlaExpandValues(a, rows, w, main);
		if ( status == 0 ) status = K3LayerMlaGatherPartialsC(a, rows, w, main);
		if ( status == 0 ) status = K3LayerMlaShardFold(a, rows, w, main);
	}
	return status == 0 ? K3LayerMlaShardFinish(a, rows, main) : status;
}

static inline int32_t K3SchedMlaGather(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], has_keys = a->shard_gather_windows ? 1u : 0u;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	uint32_t first_sel = 0u;
	int32_t status = K3CtxClearNorm(a, K3LayerMlaQueryC(a, rows, c->multiprocessors, main));
	if ( status == 0 && has_keys ) status = K3LayerMlaGatherPackC(a, rows, main);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( has_keys ) {
		a->shard_gather_window = 0u;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
	}
	status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
	if ( status == 0 ) status = K3LayerMlaIndexC(a, rows, c->multiprocessors, main);
	if ( status == 0 && K3LayerIndexChunks(a, rows) > 0u ) {
		a->index_chunk = 0u;
		status = K3LayerMlaIndexSelect(a, rows, main);
		first_sel = 1u;
	}
	if ( has_keys )
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	if ( status == 0 ) status = K3SchedMlaSelect(c, layer, first_sel);
	if ( status == 0 ) status = K3SchedPasses(c, a, layer, rows, main);
	return status != LM_LAUNCH_OK
		? status : K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedIdx(K3SliceCtx *c, K3LayerBuffers *a, uint32_t layer, uint32_t rows,
	SparkGpuStream main)
{
	int32_t status = K3LayerMlaIndexC(a, rows, c->multiprocessors, main);
	if ( status == 0 && K3LayerIndexChunks(a, rows) == 1u ) {
		a->index_chunk = 0u;
		status = K3LayerMlaIndexSelect(a, rows, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
		if ( status != LM_LAUNCH_OK ) return status;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_BEGIN);
		status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_FINISH);
		if ( status == 0 ) status = K3LayerMlaIndexMerge(a, rows, main);
		if ( status == 0 )
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_SELECTED);
		return status;
	}
	if ( status == 0 ) status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
	return status == 0 ? K3SchedMlaSelect(c, layer, 0u) : status;
}

static inline int32_t K3SchedMlaShard(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( !c->state->layer_collective ) return LM_LAUNCH_ERR_SHAPE;
	if ( a->shard_gather ) return K3SchedMlaGather(c, layer, accumulate);
	int32_t status;
	if ( K3_MLA_DOWN_SLICED(a, rows) ) {
		if ( (status = K3CtxClearNorm(a, K3LayerMlaDownSlice(a, rows, main))) != LM_LAUNCH_OK ) return status;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_DOWN);
	} else if ( (status = K3CtxClearNorm(a, K3LayerMlaDownC(a, rows, c->multiprocessors,
		main))) != LM_LAUNCH_OK ) {
		return status;
	}
	if ( (status = K3LayerMlaUpC(a, rows, c->multiprocessors, main)) != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY);
	status = K3SchedIdx(c, a, layer, rows, main);
	if ( status != LM_LAUNCH_OK || (status = K3LayerMlaShardPartialsC(a, rows,
		main)) != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_PARTIALS);
	if ( (status = K3LayerMlaShardMerge(a, rows, main)) != LM_LAUNCH_OK ) return status;
	return K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedMlaMha(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status = K3CtxClearNorm(a, K3LayerMlaDownC(a, rows, c->multiprocessors, main));
	if ( status == 0 ) status = K3LayerMhaUpC(a, rows, c->multiprocessors, main);
	if ( status != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_MHA_QUERY);
	status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_MHA_QUERY | K3_COLLECTIVE_FINISH);
	if ( status != LM_LAUNCH_OK || (status = K3LayerMhaPartialsC(a, rows, main)) != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_MHA_PARTIALS);
	if ( (status = K3LayerMhaMerge(a, rows, main)) != LM_LAUNCH_OK ) return status;
	return K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedAttention(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( K3_IS_KDA(layer) ) return K3CtxClearNorm(a, K3LayerKdaC(a, c->rows[K3_LANE_A], c->sequences,
		c->commit, K3CtxAccum(a, accumulate), c->multiprocessors, main));
	if ( !K3_IS_MLA(layer) ) return LM_LAUNCH_ERR_SHAPE;
	if ( a->kv_shard.degree > 1u && a->shard_mha ) return K3SchedMlaMha(c, layer, accumulate);
	if ( a->kv_shard.degree > 1u ) return K3SchedMlaShard(c, layer, accumulate);
	return K3CtxClearNorm(a, K3LayerMlaC(a, c->rows[K3_LANE_A], c->context, K3CtxAccum(a, accumulate),
		c->multiprocessors, main));
}

static inline int32_t K3SchedCellsMoe(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( !c->state->layer_collective || !a->tp_sharded ) return LM_LAUNCH_ERR_SHAPE;
	int32_t status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 0u, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u);
	status = K3LayerSharedUpC(a, rows, a->shared_mid_bf16, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u | K3_COLLECTIVE_FINISH);
	if ( status == 0 ) status = K3LayerMoeSelect(a, rows, packed, main);
	if ( status == 0 &&
		c->state->lazy_acquire ) status = c->state->lazy_acquire(c->state->lazy_context, layer,
		(void *)a, (void *)main);
	if ( status == 0 ) status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 1u, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
	status = K3LayerSharedDownC(a, rows, a->shared_mid_bf16, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u | K3_COLLECTIVE_FINISH);
	return status ? status : K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 2u, K3_STREAM_MAIN);
}

static inline int32_t K3SchedMlp(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( !K3_IS_ROUTED(layer) ) return K3CtxClearNorm(a, K3LayerDenseMlpC(a, rows, c->multiprocessors, main));
	if ( K3_EXPERT_CELLS(a) ) return K3SchedCellsMoe(c, layer);
	int32_t status;
	if ( c->state->lazy_acquire )
	{
		status = K3CtxClearNorm(a, K3LayerMoeRouteC(a, rows, packed, c->multiprocessors, main));
		if ( status == 0 ) status = c->state->lazy_acquire(c->state->lazy_context, layer,
		(void *)a, (void *)main);
		if ( status == 0 ) status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 0u);
	}
	else status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 0u, K3_STREAM_MAIN);
	if ( status == 0 && c->state->layer_collective ) K3CtxCollective(c, K3_LANE_A,
		K3_STREAM_MAIN, layer, 2u);
	if ( status == 0 ) status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 1u);
	if ( status == 0 && a->tp_sharded )
	{
		if ( !c->state->layer_collective ) return LM_LAUNCH_ERR_SHAPE;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
		status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 2u, K3_STREAM_MAIN);
	}
	return status;
}

static inline int32_t K3PairMlaWin(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t rows_a = c->rows[K3_LANE_A], rows_b = c->rows[K3_LANE_B],
		windows = K3LayerMlaPasses(a), landing = a->shard_gather_windows > 1u ? 1u : 0u;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN), sa = K3CtxStream(c, K3_STREAM_A),
		sb = K3CtxStream(c, K3_STREAM_B);
	int32_t status = LM_LAUNCH_OK;
	if ( windows < 2u || K3LayerMlaPasses(b) != windows ||
		b->shard_gather_windows != a->shard_gather_windows ||
		b->shard_gather_expanded != a->shard_gather_expanded )
		return LM_LAUNCH_ERR_SHAPE;
	if ( landing )
	{
		a->shard_gather_window = 1u;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	}
	for ( uint32_t w = 0u; w < windows && status == 0; w++ )
	{
		if ( a->shard_gather_expanded ) status = K3LayerMlaExpandValues(a, rows_a, w, sa);
		if ( status == 0 ) status = K3LayerMlaGatherPartialsC(a, rows_a, w, sa);
		if ( status == 0 ) status = K3LayerMlaShardFold(a, rows_a, w, sa);
		if ( status == 0 ) status = K3PairFence(c->state, sb, sa);
		if ( status == 0 ) status = K3LayerMlaGatherPartialsC(b, rows_b, w, sb);
		if ( status == 0 ) status = K3LayerMlaShardFold(b, rows_b, w, sb);
		if ( status == 0 && w + 1u < windows )
			status = K3PairFence(c->state, sa, main) == 0 ? K3PairFence(c->state, sa, sb) :
		LM_LAUNCH_ERR_LAUNCH;
		if ( status == 0 && landing && w + 2u < windows )
		{
			status = K3PairFence(c->state, main, sb);
			a->shard_gather_window = w + 2u;
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
		}
	}
	return status;
}

static inline int32_t K3LaunchSliceC(const K3LayerWeights *weights, const K3SliceState *state,
		K3LayerBuffers *buffers,
	uint32_t first_layer, uint32_t layer_count, uint32_t rows, uint32_t sequences, uint32_t commit,
		uint32_t packed_rows,
	uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	int32_t status;
	K3SliceCtxInit(&c, weights, state, buffers, 0, rows, 0u, sequences, commit,
		packed_rows, context, multiprocessors, stream);
	for ( uint32_t off = 0u; off < layer_count; ++off )
	{
		const uint32_t layer = first_layer + off;
		if ( layer >= K3_LAYERS ) return K3SliceFailure(layer, "shape", LM_LAUNCH_ERR_SHAPE);
		K3CtxBind(&c, K3_LANE_A, off, layer);
		if ( (status = K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_MAIN, 1u)) != LM_LAUNCH_OK
		) return K3SliceFailure(layer, "pre-attention", status);
		if ( (status = K3SchedAttention(&c, layer, K3_IS_BOUNDARY(layer) ? 0u : 1u)) != LM_LAUNCH_OK
		) return K3SliceFailure(layer, "attention", status);
		if ( K3_IS_BOUNDARY(layer) && !buffers->tp_sharded && (status = K3PartialSet(buffers,
		buffers->hidden_bf16, rows, stream)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "partial-set", status);
		if ( state->layer_collective && (status = K3CtxPrefetchRound(&c, off, layer, layer_count,
		0u)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "attention-round", status);
		if ( (status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer),
		K3_STREAM_MAIN)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "mlp-attnres", status);
		if ( (status = K3SchedMlp(&c, layer)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, !K3_IS_ROUTED(layer) ? "dense" : state->lazy_acquire ?
		"routed-lazy" : "routed", status);
		if ( state->layer_collective && (status = K3CtxPrefetchRound(&c, off, layer, layer_count,
		1u)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "mlp-round", status);
		if (state->lazy_release) state->lazy_release(state->lazy_context, layer);
		if ( (status = K3CtxTap(&c, K3_LANE_A, layer, 0u, K3_STREAM_MAIN)) != LM_LAUNCH_OK
		) return K3SliceFailure(layer, "tap", status);
	}
	return first_layer + layer_count == K3_LAYERS ? K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_OUT,
		K3_OUT_SOURCES, K3_STREAM_MAIN) : K3CtxCopyRows(&c, K3_LANE_A, K3_STREAM_MAIN);
}

#define K3_PAIR_DO(call) \
	do { if ( status == 0 ) status = (call); } while ( 0 )
static inline int32_t K3PairMlaTail(K3SliceCtx *c, uint32_t layer, uint32_t row_shard)
{
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t ra = c->rows[K3_LANE_A], rb = c->rows[K3_LANE_B], mps = c->multiprocessors;
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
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
		K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
		K3_PAIR_DO(K3LayerMlaGatherPartialsC(b, rb, 0u, sb));
		K3_PAIR_DO(K3LayerMlaGatherMerge(b, rb, sb));
		return status == 0 ? K3LayerMlaOutputC(b, rb, 0, 1u, mps, sb) : status;
	}
	K3_PAIR_DO(K3PairMlaWin(c, layer));
	K3_PAIR_DO(K3LayerMlaShardFinish(a, ra, sa));
	K3_PAIR_DO(K3LayerMlaOutputC(a, ra, 0, 1u, mps, sa));
	K3_PAIR_DO(K3PairFence(st, sb, sa));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
	K3_PAIR_DO(K3LayerMlaShardFinish(b, rb, sb));
	return status == 0 ? K3LayerMlaOutputC(b, rb, 0, 1u, mps, sb) : status;
}

static inline int32_t K3PairMla(K3SliceCtx *c, uint32_t layer, uint32_t row_shard)
{
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t ra = c->rows[K3_LANE_A], rb = c->rows[K3_LANE_B], mps = c->multiprocessors;
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
	K3_PAIR_DO(K3CtxClearNorm(a, K3LayerMlaQueryC(a, ra, mps, sa)));
	K3_PAIR_DO(K3PairFence(st, sb, sa));
	K3_PAIR_DO(K3CtxPreAttention(c, K3_LANE_B, layer, K3_STREAM_B, !row_shard ? 1u : 0u));
	K3_PAIR_DO(K3CtxClearNorm(b, K3LayerMlaQueryC(b, rb, mps, sb)));
	K3_PAIR_DO(K3LayerMlaGatherPackC(a, ra, sb));
	a->shard_gather_window = 0u;
	if ( a->shard_gather_windows )
		K3_PAIR_DO(a->shard_gather_prefetched ? K3PairFence(st, main, sb) :
			K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sb, 0, layer,
		K3_COLLECTIVE_MLA_KEYS, 1u));
	a->shard_gather_prefetched = 0u;
	K3_PAIR_DO(K3LayerMlaGate(a, ra, mps, sa));
	if ( a->shard_gather_windows ) K3_PAIR_DO(K3PairFence(st, sa, main));
	K3_PAIR_DO(K3LayerMlaGate(b, rb, mps, sb));
	return status == 0 ? K3PairMlaTail(c, layer, row_shard) : status;
}

static inline int32_t K3PairMoeDown(K3SliceCtx *c, uint32_t layer, uint32_t row_shard)
{
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t ra = c->rows[K3_LANE_A], rb = c->rows[K3_LANE_B], tot = ra + rb, mps = c->multiprocessors;
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
	K3_PAIR_DO(K3LayerMoeSelect(a, tot, tot * K3_TOP_K, sa));
	if ( status == 0 && st->lazy_acquire )
		status = st->lazy_acquire(st->lazy_context, layer, (void *)a, (void *)sa);
	K3_PAIR_DO(K3CtxLatentMoe(c, K3_LANE_A, tot, tot * K3_TOP_K, 1u, K3_STREAM_A));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, sa, layer, 3u, 1u));
	K3_PAIR_DO(K3LayerSharedDownC(b, rb, b->shared_mid_bf16, mps, sb));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_B), main, sa, sb, layer, 3u, 1u));
	K3_PAIR_DO(K3LayerSharedDownC(a, ra, a->shared_mid_bf16, mps, sa));
	K3_PAIR_DO(K3CtxLatentMoe(c, K3_LANE_A, ra, ra * K3_TOP_K, 2u, K3_STREAM_A));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, sa, layer, 1u | row_shard, 0u));
	K3_PAIR_DO(K3CtxLatentMoe(c, K3_LANE_B, rb, rb * K3_TOP_K, 2u, K3_STREAM_B));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_B), main, sb, sb, layer, 1u | row_shard, 0u));
	return status;
}

static inline int32_t K3PairRouted(K3SliceCtx *c, uint32_t next_mla, uint32_t layer, uint32_t row_shard)
{
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t ra = c->rows[K3_LANE_A], rb = c->rows[K3_LANE_B], mps = c->multiprocessors;
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
	K3_PAIR_DO(K3CtxLatentMoe(c, K3_LANE_A, ra, ra * K3_TOP_K, 0u, K3_STREAM_A));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, 0, layer, 2u, 1u));
	K3_PAIR_DO(K3LayerSharedUpC(a, ra, a->shared_mid_bf16, mps, sa));
	K3_PAIR_DO(K3PairFence(st, sa, main));
	if (!row_shard) K3_PAIR_DO(K3CtxAttnRes(c, K3_LANE_B, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer),
		K3_STREAM_B));
	K3_PAIR_DO(K3CtxLatentMoe(c, K3_LANE_B, rb, rb * K3_TOP_K, 0u, K3_STREAM_B));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_B), main, sb, 0, layer, 2u, 1u));
	K3_PAIR_DO(K3LayerSharedUpC(b, rb, b->shared_mid_bf16, mps, sb));
	K3_PAIR_DO(K3PairFence(st, sa, main));
	K3_PAIR_DO(K3PairFence(st, sa, sb));
	if ( status == 0 && next_mla && a->shard_gather && a->shard_gather_windows > 1u &&
		a->shard_gather_history ) {
		K3_PAIR_DO(K3LayerMlaPrefetchPackC(a, ra, &st->mla_cache[((layer + 1u) / 4u) - st->first_mla_index],
		1u, sb));
		a->shard_gather_window = 0u;
		K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sb, 0, layer + 1u,
			K3_COLLECTIVE_MLA_KEYS, 1u));
		if ( status == 0 ) a->shard_gather_prefetched = 1u;
	}
	return status == 0 ? K3PairMoeDown(c, layer, row_shard) : status;
}

static inline int32_t K3PairFinish(K3SliceCtx *c, uint32_t first_layer, uint32_t layer_count, uint32_t row_shard)
{
	const K3SliceState *state = c->state;
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
	if ( first_layer + layer_count == K3_LAYERS ) {
		if (!row_shard) {
			K3_PAIR_DO(K3CtxAttnRes(c, K3_LANE_A, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_A));
			K3_PAIR_DO(K3CtxAttnRes(c, K3_LANE_B, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_B));
		}
	} else {
		K3_PAIR_DO(K3CtxCopyRows(c, K3_LANE_A, K3_STREAM_A));
		K3_PAIR_DO(K3CtxCopyRows(c, K3_LANE_B, K3_STREAM_B));
	}
	K3_PAIR_DO(K3PairFence(state, main, sa));
	K3_PAIR_DO(K3PairFence(state, main, sb));
	return status;
}

static inline int32_t K3PairFeed(K3SliceCtx *c, uint32_t nmla, uint32_t layer, uint32_t rs)
{
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
	if ( !rs ) K3_PAIR_DO(K3CtxAttnRes(c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_A));
	if ( K3_IS_ROUTED(layer) ) {
		K3_PAIR_DO(K3PairRouted(c, nmla, layer, rs));
		return status != LM_LAUNCH_OK ? K3SliceFailure(layer, "pair-routed", status) : status;
	}
	K3_PAIR_DO(K3CtxClearNorm(a, K3LayerDenseMlpC(a, c->rows[K3_LANE_A], c->multiprocessors, sa)));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, sa, layer, 1u | rs, 0u));
	if ( !rs ) K3_PAIR_DO(K3CtxAttnRes(c, K3_LANE_B, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_B));
	K3_PAIR_DO(K3CtxClearNorm(b, K3LayerDenseMlpC(b, c->rows[K3_LANE_B], c->multiprocessors, sb)));
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_B), main, sb, sb, layer, 1u | rs, 0u));
	return status != LM_LAUNCH_OK ? K3SliceFailure(layer, "pair-dense", status) : status;
}

static inline int32_t K3PairStepOff(K3SliceCtx *c, const K3LayerWeights *weights, uint32_t off,
	uint32_t layer_count, uint32_t layer, uint32_t row_shard)
{
	const K3SliceState *st = c->state;
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t ra = c->rows[K3_LANE_A], rb = c->rows[K3_LANE_B], mps = c->multiprocessors;
	const SparkGpuStream main = c->streams[K3_STREAM_MAIN], sa = c->streams[K3_STREAM_A],
		sb = c->streams[K3_STREAM_B];
	int32_t status = LM_LAUNCH_OK;
	K3CtxBind(c, K3_LANE_A, off, layer);
	K3CtxBind(c, K3_LANE_B, off, layer);
	K3_PAIR_DO(K3CtxPreAttention(c, K3_LANE_A, layer, K3_STREAM_A, !row_shard ? 1u : 0u));
	if ( K3_IS_KDA(layer) ) {
		K3_PAIR_DO(K3CtxClearNorm(a, K3LayerKdaC(a, ra, 1u, c->commit, 0, mps, sa)));
		K3_PAIR_DO(K3PairFence(st, sb, sa));
		K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
		K3_PAIR_DO(K3CtxPreAttention(c, K3_LANE_B, layer, K3_STREAM_B, !row_shard ? 1u : 0u));
		K3_PAIR_DO(K3CtxClearNorm(b, K3LayerKdaC(b, rb, 1u, c->commit, 0, mps, sb)));
	} else {
		K3_PAIR_DO(K3PairMla(c, layer, row_shard));
	}
	K3_PAIR_DO(K3PairRound(st, K3CtxCollectiveLane(c, K3_LANE_B), main, sb, sb, layer, row_shard, 0u));
	if ( status != LM_LAUNCH_OK ) return K3SliceFailure(layer, "pair-attention", status);
	a->attnres_next_weight = off + 1u < layer_count ? weights[off + 1u].attnres_attn_weight :
		a->attnres_out_weight;
	b->attnres_next_weight = a->attnres_next_weight;
	status = K3PairFeed(c, off + 1u < layer_count && K3_IS_MLA(layer + 1u) ? 1u : 0u, layer, row_shard);
	if ( status != LM_LAUNCH_OK ) return status;
	if (st->lazy_release) st->lazy_release(st->lazy_context, layer);
	if (!row_shard) {
		K3_PAIR_DO(K3CtxTap(c, K3_LANE_A, layer, 0u, K3_STREAM_A));
		K3_PAIR_DO(K3CtxTap(c, K3_LANE_B, layer, ra, K3_STREAM_B));
	}
	return status;
}

static inline int32_t K3RunSlicePair(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *a,
	K3LayerBuffers *b, uint32_t first_layer, uint32_t layer_count, uint32_t rows_a, uint32_t rows_b,
		uint32_t commit,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	const uint32_t rs = !first_layer && layer_count == K3_LAYERS && a->attnres_score_f32 &&
		b->attnres_score_f32
		? K3_COLLECTIVE_ROWS : 0u;
	int32_t status = LM_LAUNCH_OK;
	K3SliceCtxInit(&c, weights, state, a, b, rows_a, rows_b, 1u, commit, 0u, 0u, multiprocessors, stream);
	c.streams[K3_STREAM_A] = (SparkGpuStream)(uintptr_t)state->pair_stream_a;
	c.streams[K3_STREAM_B] = (SparkGpuStream)(uintptr_t)state->pair_stream_b;
	if ( K3PairReady(state, a, b, rows_a, rows_b) == 0u ) return LM_LAUNCH_ERR_SHAPE;
	K3_PAIR_DO(K3PairFence(state, c.streams[K3_STREAM_A], stream));
	K3_PAIR_DO(K3PairFence(state, c.streams[K3_STREAM_B], stream));
	for ( uint32_t off = 0u; off < layer_count && status == 0; ++off ) {
		if ( first_layer + off >= K3_LAYERS ) return K3SliceFailure(first_layer + off, "shape",
		LM_LAUNCH_ERR_SHAPE);
		status = K3PairStepOff(&c, weights, off, layer_count, first_layer + off, rs);
	}
	return status ? status : K3PairFinish(&c, first_layer, layer_count, rs);
}

#undef K3_PAIR_DO

static inline int32_t K3RunSliceHalf(const K3LayerWeights *weights, const K3SliceState *state,
		K3LayerBuffers *buffers,
	uint32_t layer, uint32_t phase, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows,
	uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	int32_t status;
	K3SliceCtxInit(&c, weights, state, buffers, 0, rows, 0u, sequences, commit,
		packed_rows, context, multiprocessors, stream);
	if (!phase)
	{
		K3CtxBind(&c, K3_LANE_A, 0u, layer);
		status = K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_MAIN, 1u);
		if ( status == 0 ) status = K3SchedAttention(&c, layer, K3_IS_BOUNDARY(layer) ? 0u : 1u);
		if ( status != LM_LAUNCH_OK ) return status;
		return K3_IS_BOUNDARY(layer) && !buffers->tp_sharded ? K3PartialSet(buffers,
		buffers->hidden_bf16, rows, stream) : LM_LAUNCH_OK;
	}
	if ( !K3_IS_ROUTED(layer) )
	{
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		return status == 0 ? K3CtxClearNorm(buffers, K3LayerDenseMlpC(buffers, rows,
		multiprocessors, stream)) : status;
	}
	if ( phase == 1u )
	{
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		return status == 0 ? K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, 0u,
		K3_STREAM_MAIN) : status;
	}
	return K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, phase == 2u ? 1u : 2u, K3_STREAM_MAIN);
}

static inline int32_t K3FoldAcceptedC(const K3LayerWeights *weights, const K3SliceState *state,
		K3LayerBuffers *buffers,
	uint32_t first_layer, uint32_t layer_count, uint32_t sequences, const uint32_t *verify_row_begin,
	const uint32_t *verify_row_indices, const uint32_t *accepted, uint32_t slab_rows,
		uint32_t multiprocessors, SparkGpuStream stream)
{
	(void)multiprocessors;
	if ( weights == 0 || !state || !buffers || !verify_row_begin || !accepted ||
		first_layer > K3_LAYERS || layer_count > K3_LAYERS - first_layer || !sequences ||
		sequences > state->sequences ||
		!state->verify_rows || !state->replay_active || !state->replay_conv_q ||
		!state->replay_conv_k ||
		!state->replay_conv_v || !state->replay_retention || !state->replay_write_gate ||
		!slab_rows || slab_rows > state->verify_rows || state->kda_state_bf16 != 0u ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	for ( uint32_t layer = first_layer; layer < first_layer + layer_count; ++layer ) {
		if ( !K3_IS_KDA(layer) ) continue;
		K3BindLayer(&weights[layer - first_layer], buffers);
		K3BindLayerState(state, layer, buffers);
		const uint32_t rank_heads = K3_RANK_DIM(buffers, kda_heads_rank, K3_KDA_HEADS);
		const uint32_t rank_qk = rank_heads * K3_KDA_KEY_DIM, rank_v = rank_heads * K3_KDA_VALUE_DIM;
		const uint32_t slot_bytes = (uint32_t)K3_KDA_RANK_STATE_SLOT_BYTES(rank_heads, 0u);
		if ( buffers->tp_rank * rank_heads + rank_heads > K3_KDA_HEADS || rank_heads != state->kda_rank_heads )
			SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		const LmCausalConvStreamsC conv = {
			{ buffers->kda_q_window, buffers->kda_k_window, buffers->kda_v_window },
			{ buffers->replay_conv_q, buffers->replay_conv_k, buffers->replay_conv_v },
			{ buffers->kda_q_conv_weight, buffers->kda_k_conv_weight, buffers->kda_v_conv_weight },
			{ buffers->query_bf16, buffers->key_bf16, buffers->value_bf16 }, { rank_qk, rank_qk, rank_v } };
		if ( LmCausalConvStreamsLaunchC(K3_KDA_CONV_KERNEL, LM_CONV_SWISH, 1u, &conv, buffers->kda_state_index,
		verify_row_begin,
				accepted, sequences, 1u, verify_row_indices, slab_rows, stream,
		0) != SPARK_GPU_SUCCESS ||
			K3Skl2_k3_fold_l2_norm_128(slab_rows, rank_heads, 1u, 0u, 1u, stream, buffers->query_bf16, buffers->key_bf16,
		rank_heads, slab_rows, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
			LmDeltaRuleColumnLaunchC(K3_KDA_VALUE_DIM, buffers->kda_state_pool, slot_bytes, buffers->kda_state_index,
		verify_row_begin,
			accepted, buffers->query_bf16, buffers->key_bf16, buffers->value_bf16,
			buffers->replay_retention, buffers->replay_write_gate,
				buffers->attention_out_bf16, rank_heads, 1u, sequences, 1u, verify_row_indices, stream,
		0, 0, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}
