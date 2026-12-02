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

#define K3_SLICE_ASSERT(cond, msg) static_assert(cond, msg)
#define K3_ALIGNOF(type) alignof(type)
#define K3_L2_LOAD_RANGES 8u
#define K3_L2_LOAD_BYTES (12u << 20)
#define K3_L2_LOAD_BLOCKS 48u

#define K3_IS_KDA(layer) (K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT)
#define K3_IS_MLA(layer) (K3_LAYER_KIND(layer) == LM_LAYER_LATENT)
#define K3_IS_ROUTED(layer) ((layer) >= K3_FIRST_ROUTED_LAYER)
#define K3_IS_BOUNDARY(layer) (((layer) % K3_ATTNRES_BLOCK_SIZE) == 0u)
#define K3_BANK(layer) ((layer) / K3_ATTNRES_BLOCK_SIZE)
#define K3_ATTN_SOURCES(layer) ((((layer) - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u)
#define K3_MLP_SOURCES(layer) (((layer) / K3_ATTNRES_BLOCK_SIZE) + 2u)
#define K3_OUT_SOURCES ((((K3_LAYERS) - 1u) / K3_ATTNRES_BLOCK_SIZE) + 2u)

typedef struct LmL2LoadPlan
{
	const uint8_t *base[K3_L2_LOAD_RANGES];
	uint32_t bytes[K3_L2_LOAD_RANGES];
	uint32_t count, total, cap;
} LmL2LoadPlan;

K3_SLICE_ASSERT(sizeof(LmL2LoadPlan) == 112u && K3_ALIGNOF(LmL2LoadPlan) == 8u, "L2 load plan ABI");

static inline void LmL2LoadBegin(LmL2LoadPlan *plan, uint32_t cap)
{
	memset(plan, 0, sizeof(*plan));
	plan->cap = cap;
}

static inline void LmL2LoadAdd(LmL2LoadPlan *plan, const void *base, uint64_t bytes)
{
	if ( base == 0 || ((uintptr_t)base % 16u) != 0u || plan->count == K3_L2_LOAD_RANGES || plan->total >= plan->cap ) return;
	const uint64_t room = plan->cap - plan->total;
	bytes = (bytes < room ? bytes : room) & ~(uint64_t)15u;
	if ( bytes == 0u ) return;
	plan->base[plan->count] = (const uint8_t *)base; plan->bytes[plan->count++] = (uint32_t)bytes; plan->total += (uint32_t)bytes;
}

static inline SparkGpuError LmL2LoadLaunch(const LmL2LoadPlan *plan, uint32_t blocks, SparkGpuStream stream)
{
	return plan->count == 0u ? SPARK_GPU_SUCCESS : K3Skl2_k3_l2_load_256(blocks, 1u, 1u, 0u, 1u, stream, plan);
}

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
	void (*layer_collective)(void *context, void *stream, uint32_t layer, uint32_t phase);
	uint32_t (*collective_published)(void *context);
	void *collective_context, *collective_pair_context;
	void *pair_stream_a, *pair_stream_b, *pair_fence, *load_stream, *load_fork, *load_join, *lazy_context;
	int32_t (*lazy_acquire)(void *context, uint32_t layer, void *buffers, void *stream);
	void (*lazy_release)(void *context, uint32_t layer);
	uint32_t fuse_shared_out;
} K3SliceState;

K3_SLICE_ASSERT(K3_KDA_LAYER_COUNT + K3_MLA_LAYER_COUNT == K3_LAYERS &&
	(90u - (90u / 4u)) == K3_KDA_LAYER_COUNT - 1u && ((K3_LAYERS - 1u) / 4u) == K3_MLA_LAYER_COUNT - 1u,
	"k3 layer partition invariants");

static inline void K3BindLayer(const K3LayerWeights *w, K3LayerBuffers *b)
{
#define K3_BF(f) b->f = w->f
	K3_BF(attn_norm_weight); K3_BF(mlp_norm_weight); K3_BF(kda_qkv_beta_weight); K3_BF(kda_decay_down_weight);
	K3_BF(kda_q_conv_weight); K3_BF(kda_k_conv_weight); K3_BF(kda_v_conv_weight); K3_BF(kda_decay_up_weight);
	K3_BF(kda_decay_bias); K3_BF(kda_head_log_scale); K3_BF(kda_gate_weight); K3_BF(kda_out_norm_weight);
	K3_BF(kda_out_weight); K3_BF(kda_out_scale); K3_BF(mla_q_down_weight); K3_BF(mla_q_down_scale);
	K3_BF(mla_q_norm_weight); K3_BF(mla_q_up_weight); K3_BF(mla_q_up_scale); K3_BF(mla_kv_a_weight);
	K3_BF(mla_kv_a_scale); K3_BF(mla_kv_a_norm_weight); K3_BF(mla_kv_b_value_weight); K3_BF(mla_q_b_weight);
	K3_BF(mla_kv_b_key_full_weight); K3_BF(mla_kv_b_value_full_weight); K3_BF(mla_kv_b_scale); K3_BF(mla_gate_weight);
	K3_BF(mla_out_weight); K3_BF(mla_out_scale); K3_BF(mla_index_query_weight); K3_BF(mla_index_key_weight);
	K3_BF(mla_index_head_weight); K3_BF(mla_index_norm_weight); K3_BF(mla_index_norm_bias); K3_BF(router_weight);
	K3_BF(router_bias); K3_BF(routed_down_weight); K3_BF(routed_down_scale); K3_BF(routed_up_weight);
	K3_BF(routed_up_scale); K3_BF(routed_norm_weight); K3_BF(expert_w1_weight); K3_BF(expert_w2_weight);
	K3_BF(expert_interleave); K3_BF(expert_tile_k); K3_BF(shared_w1_weight); K3_BF(shared_w1_scale);
	K3_BF(shared_w2_weight); K3_BF(shared_w2_scale); K3_BF(dense_gate_up_weight); K3_BF(dense_gate_up_scale);
	K3_BF(dense_down_weight); K3_BF(dense_down_scale); K3_BF(attnres_attn_weight); K3_BF(attnres_mlp_weight);
#undef K3_BF
}

static inline void K3BindLayerState(const K3SliceState *st, uint32_t layer, K3LayerBuffers *b)
{
	const uint32_t mla_i = (layer / 4u) - st->first_mla_index, kda_i = (layer - (layer / 4u)) - st->first_kda_index;
	const uint64_t seqs = st->sequences, heads = st->kda_rank_heads, kseq = (uint64_t)kda_i * seqs;
	const uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(st->kda_rank_heads, st->kda_state_bf16);
	const uint64_t rrows = st->replay_active != 0u ? st->verify_rows : 0u, krh = (uint64_t)kda_i * rrows * heads;
	b->kda_state_bf16 = st->kda_state_bf16;
	b->kda_state_pool = st->kda_state + kseq * slot_bytes;
	b->kda_q_window = st->kda_q_window + kseq * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL;
	b->kda_k_window = st->kda_k_window + kseq * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL;
	b->kda_v_window = st->kda_v_window + kseq * heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
	b->replay_conv_q = st->replay_conv_q != 0 && rrows != 0u ? st->replay_conv_q + krh * K3_KDA_KEY_DIM : 0;
	b->replay_conv_k = st->replay_conv_k != 0 && rrows != 0u ? st->replay_conv_k + krh * K3_KDA_KEY_DIM : 0;
	b->replay_conv_v = st->replay_conv_v != 0 && rrows != 0u ? st->replay_conv_v + krh * K3_KDA_VALUE_DIM : 0;
	b->replay_retention = st->replay_retention != 0 && rrows != 0u ? st->replay_retention + krh * K3_KDA_KEY_DIM : 0;
	b->replay_write_gate = st->replay_write_gate != 0 && rrows != 0u ? st->replay_write_gate + krh : 0;
	if ( K3_IS_MLA(layer) )
	{
		b->cache = st->mla_cache[mla_i]; b->cache_shard.pages = b->cache; b->cache_shard.shard = b->kv_shard;
		if ( st->index_cache != 0 ) { b->index_cache = st->index_cache[mla_i]; b->index_shard.pages = b->index_cache; b->index_shard.shard = b->kv_shard; }
	}
}

static inline void K3L2PlanMoe(const K3LayerBuffers *b, uint32_t layer, LmL2LoadPlan *plan)
{
	const uint64_t row = (uint64_t)K3_HIDDEN * sizeof(uint16_t);
	const uint32_t moe_in = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	const uint32_t experts = K3_EXPERT_CELLS(b) ? K3_EXPERTS / (K3_ROUTED_EXPERT_HIDDEN / moe_in) : K3_EXPERTS;
	LmL2LoadBegin(plan, K3_L2_LOAD_BYTES);
	LmL2LoadAdd(plan, b->mlp_norm_weight, row);
	if ( layer < K3_FIRST_ROUTED_LAYER )
		{ LmL2LoadAdd(plan, b->dense_gate_up_weight, (uint64_t)K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u) * row); return; }
	LmL2LoadAdd(plan, (const uint8_t *)b->router_weight + (K3_EXPERT_CELLS(b) ? (uint64_t)b->tp_rank * experts * row : 0u), (uint64_t)experts * row);
	LmL2LoadAdd(plan, b->routed_down_weight, (uint64_t)moe_in * row);
	LmL2LoadAdd(plan, b->shared_w1_weight, (uint64_t)K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u) * row);
	LmL2LoadAdd(plan, b->shared_w2_weight, (uint64_t)K3_HIDDEN * K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE) * sizeof(uint16_t));
}

static inline void K3L2PlanAttention(const K3LayerBuffers *b, uint32_t layer, LmL2LoadPlan *plan)
{
	const uint64_t row = (uint64_t)K3_HIDDEN * sizeof(uint16_t);
	LmL2LoadBegin(plan, K3_L2_LOAD_BYTES);
	LmL2LoadAdd(plan, b->attn_norm_weight, row);
	if ( K3_IS_KDA(layer) )
	{
		LmL2LoadAdd(plan, b->kda_qkv_beta_weight, (uint64_t)K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS) * row);
		LmL2LoadAdd(plan, b->kda_gate_weight, (uint64_t)K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM) * row);
	}
	else
	{
		LmL2LoadAdd(plan, b->mla_q_down_weight, (uint64_t)K3_Q_LORA_RANK * row);
		LmL2LoadAdd(plan, b->mla_kv_a_weight, (uint64_t)K3_MLA_KV_A_DIM * row);
	}
}

static inline int32_t K3L2LoadRound(const K3SliceState *st, uint32_t layer, uint32_t phase, const LmL2LoadPlan *plan, SparkGpuStream stream)
{
	void *sw = (void *)(uintptr_t)stream;
	SparkGpuStream side = (SparkGpuStream)(uintptr_t)st->load_stream;
	uint32_t forked = 0u;
	SparkGpuError err = SPARK_GPU_SUCCESS;
	st->layer_collective(st->collective_context, sw, layer, phase | K3_COLLECTIVE_BEGIN);
	if ( plan != 0 && plan->count != 0u && side != 0 && st->collective_published != 0 && st->collective_published(st->collective_context) != 0u )
	{
		err = SparkGpuEventRecord((SparkGpuEvent)st->load_fork, stream);
		if ( err == SPARK_GPU_SUCCESS ) err = SparkGpuStreamWaitEvent(side, (SparkGpuEvent)st->load_fork, 0u);
		if ( err == SPARK_GPU_SUCCESS ) err = LmL2LoadLaunch(plan, K3_L2_LOAD_BLOCKS, side);
		if ( err == SPARK_GPU_SUCCESS ) err = SparkGpuEventRecord((SparkGpuEvent)st->load_join, side);
		forked = err == SPARK_GPU_SUCCESS ? 1u : 0u;
	}
	st->layer_collective(st->collective_context, sw, layer, phase | K3_COLLECTIVE_FINISH);
	if ( forked != 0u ) err = SparkGpuStreamWaitEvent(stream, (SparkGpuEvent)st->load_join, 0u);
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3SliceFailure(uint32_t layer, const char *phase, int32_t status)
{
	fprintf(stderr, "k3 slice failed layer=%u phase=%s status=%d\n", layer, phase, status);
	return status;
}

static inline uint32_t K3PairReady(const K3SliceState *st, const K3LayerBuffers *a, const K3LayerBuffers *b, uint32_t ra, uint32_t rb)
{
	return st->layer_collective != 0 && st->collective_pair_context != 0 && st->pair_stream_a != 0 && st->pair_stream_b != 0 && st->pair_fence != 0 &&
		a->tp_sharded != 0u && b->tp_sharded != 0u && K3_EXPERT_CELLS(a) && a->kv_shard.degree > 1u &&
		K3LayerMlaGatherReady(a, ra) != 0u && K3LayerMlaGatherReady(b, rb) != 0u ? 1u : 0u;
}

static inline int32_t K3PairFence(const K3SliceState *st, SparkGpuStream waiter, SparkGpuStream signaler)
{
	SparkGpuEvent f = (SparkGpuEvent)st->pair_fence;
	return SparkGpuEventRecord(f, signaler) == SPARK_GPU_SUCCESS && SparkGpuStreamWaitEvent(waiter, f, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3PairRound(const K3SliceState *st, void *lane, SparkGpuStream main, SparkGpuStream prod, SparkGpuStream cons, uint32_t layer, uint32_t phase, uint32_t split)
{
	void *const word = (void *)(uintptr_t)main;
	if ( K3PairFence(st, main, prod) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	st->layer_collective(lane, word, layer, phase);
	if ( split != 0u ) st->layer_collective(lane, word, layer, phase | K3_COLLECTIVE_FINISH);
	return cons != 0 ? K3PairFence(st, cons, main) : LM_LAUNCH_OK;
}

typedef struct K3SliceCtx
{
	const K3LayerWeights *weights;
	const K3SliceState *state;
	K3LayerBuffers *buffers[2];
	SparkGpuStream streams[3];
	uint32_t rows[2], sequences, commit, packed_rows, context, multiprocessors;
	LmL2LoadPlan load;
} K3SliceCtx;

static inline void K3SliceCtxInit(K3SliceCtx *c, const K3LayerWeights *w, const K3SliceState *st, K3LayerBuffers *a, K3LayerBuffers *b,
	uint32_t ra, uint32_t rb, uint32_t seqs, uint32_t commit, uint32_t packed, uint32_t ctx, uint32_t mps, SparkGpuStream stream)
{
	memset(c, 0, sizeof(*c));
	c->weights = w; c->state = st; c->buffers[K3_LANE_A] = a; c->buffers[K3_LANE_B] = b; c->streams[K3_STREAM_MAIN] = stream;
	c->rows[K3_LANE_A] = ra; c->rows[K3_LANE_B] = rb; c->sequences = seqs; c->commit = commit;
	c->packed_rows = packed; c->context = ctx; c->multiprocessors = mps;
}

static inline SparkGpuStream K3CtxStream(const K3SliceCtx *c, uint32_t s) { return s == K3_STREAM_NONE ? (SparkGpuStream)0 : c->streams[s]; }
static inline void *K3CtxCollectiveLane(const K3SliceCtx *c, uint32_t lane) { return lane == K3_LANE_A ? c->state->collective_context : c->state->collective_pair_context; }
static inline uint16_t *K3CtxAccum(const K3LayerBuffers *b, uint32_t acc) { return acc != 0u ? b->attnres_partial_bf16 : (uint16_t *)0; }
static inline int32_t K3CtxClearNorm(K3LayerBuffers *b, int32_t status) { b->normed_ready = 0u; return status; }
static inline void K3CtxBind(K3SliceCtx *c, uint32_t lane, uint32_t off, uint32_t layer) { K3BindLayer(&c->weights[off], c->buffers[lane]); K3BindLayerState(c->state, layer, c->buffers[lane]); }
static inline void K3CtxCollective(K3SliceCtx *c, uint32_t lane, uint32_t s, uint32_t layer, uint32_t phase) { c->state->layer_collective(K3CtxCollectiveLane(c, lane), (void *)(uintptr_t)K3CtxStream(c, s), layer, phase); }

static inline int32_t K3CtxAttnRes(K3SliceCtx *c, uint32_t lane, uint32_t site, uint32_t sources, uint32_t s)
{
	K3LayerBuffers *b = c->buffers[lane];
	const void *w = site == K3_ATTNRES_ATTENTION ? b->attnres_attn_weight : site == K3_ATTNRES_MLP ? b->attnres_mlp_weight : b->attnres_out_weight;
	const void *nw = site == K3_ATTNRES_ATTENTION ? b->attn_norm_weight : site == K3_ATTNRES_MLP ? b->mlp_norm_weight : (const void *)0;
	return K3AttnResWithNorm(b, w, nw, sources, c->rows[lane], K3CtxStream(c, s));
}

static inline int32_t K3CtxLatentMoe(K3SliceCtx *c, uint32_t lane, uint32_t rows, uint32_t packed, uint32_t phase, uint32_t s)
{
	K3LayerBuffers *b = c->buffers[lane];
	if ( phase == 2u ) b->fuse_shared_out = K3_EXPERT_CELLS(b) && b->tp_sharded != 0u && c->state->layer_collective != 0 && c->state->fuse_shared_out != 0u ? 1u : 0u;
	const int32_t st = K3LayerLatentMoeC(b, rows, packed, c->multiprocessors, K3CtxStream(c, s), phase);
	if ( phase == 0u ) b->normed_ready = 0u;
	return st;
}

static inline int32_t K3CtxPrefetchRound(K3SliceCtx *c, uint32_t offset, uint32_t layer, uint32_t layer_count, uint32_t phase)
{
	K3LayerBuffers *b = c->buffers[K3_LANE_A];
	if ( phase == 0u ) { K3L2PlanMoe(b, layer, &c->load); b->defer_partial_add = 1u; }
	else
	{
		c->load.count = 0u;
		if ( offset + 1u < layer_count ) { K3LayerBuffers next = *b; K3BindLayer(&c->weights[offset + 1u], &next); K3L2PlanAttention(&next, layer + 1u, &c->load); }
		b->defer_partial_add = c->state->tap_slab == 0 && (offset + 1u < layer_count || layer + 1u == K3_LAYERS) ? 1u : 0u;
	}
	const int32_t st = K3L2LoadRound(c->state, layer, phase, &c->load, K3CtxStream(c, K3_STREAM_MAIN));
	b->defer_partial_add = 0u;
	return st;
}

static inline int32_t K3CtxTap(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t row_off, uint32_t s)
{
	const K3SliceState *st = c->state;
	const K3LayerBuffers *b = c->buffers[lane];
	const uint32_t rows = c->rows[lane];
	if ( st->tap_slab == 0 || st->tap_output[layer] < 0 ) return LM_LAUNCH_OK;
	return NormSkl2_lm_copy_rows_strided_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(rows), 1u, 0u, 1u,
		K3CtxStream(c, s), b->attnres_partial_bf16, st->tap_slab + (uint64_t)row_off * st->tap_row_stride + (uint64_t)st->tap_output[layer] * K3_HIDDEN,
		rows, K3_HIDDEN, st->tap_row_stride) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxCopyRows(K3SliceCtx *c, uint32_t lane, uint32_t s)
{
	const K3LayerBuffers *b = c->buffers[lane];
	return NormSkl2_lm_copy_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(c->rows[lane]), 1u, 0u, 1u,
		K3CtxStream(c, s), b->attnres_partial_bf16, b->hidden_bf16, c->rows[lane], K3_HIDDEN) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxPreAttention(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t s, uint32_t residual)
{
	int32_t st = layer > 0u && residual != 0u ? K3CtxAttnRes(c, lane, K3_ATTNRES_ATTENTION, K3_ATTN_SOURCES(layer), s) : LM_LAUNCH_OK;
	if ( st == LM_LAUNCH_OK && K3_IS_BOUNDARY(layer) )
	{
		if ( layer == 0u ) st = K3PartialSet(c->buffers[lane], c->buffers[lane]->hidden_bf16, c->rows[lane], K3CtxStream(c, s));
		if ( st == LM_LAUNCH_OK ) st = K3BankStore(c->buffers[lane], K3_BANK(layer), c->rows[lane], K3CtxStream(c, s));
	}
	return st;
}

static inline int32_t K3SchedMlaSelect(K3SliceCtx *c, uint32_t layer, uint32_t first_selected)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], chunks = K3LayerIndexChunks(a, rows);
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status = LM_LAUNCH_OK;
	for ( uint32_t chunk = 0u; status == LM_LAUNCH_OK && chunk < chunks; chunk++ )
	{
		a->index_chunk = chunk;
		if ( chunk > 0u || first_selected == 0u ) status = K3LayerMlaIndexSelect(a, rows, main);
		if ( status != LM_LAUNCH_OK ) break;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX);
		if ( (status = K3LayerMlaIndexMerge(a, rows, main)) == LM_LAUNCH_OK )
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_SELECTED);
	}
	return status;
}

static inline int32_t K3SchedMlaGather(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], has_keys = a->shard_gather_windows != 0u ? 1u : 0u;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	uint32_t first_selected = 0u;
	int32_t status = K3CtxClearNorm(a, K3LayerMlaQueryC(a, rows, c->multiprocessors, main));
	if ( status == LM_LAUNCH_OK && has_keys != 0u ) status = K3LayerMlaGatherPackC(a, rows, main);
	if ( status != LM_LAUNCH_OK ) return status;
	if ( has_keys != 0u ) { a->shard_gather_window = 0u; K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS); }
	status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
	if ( status == LM_LAUNCH_OK ) status = K3LayerMlaIndexC(a, rows, c->multiprocessors, main);
	if ( status == LM_LAUNCH_OK && K3LayerIndexChunks(a, rows) > 0u ) { a->index_chunk = 0u; status = K3LayerMlaIndexSelect(a, rows, main); first_selected = 1u; }
	if ( has_keys != 0u ) K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	if ( status == LM_LAUNCH_OK ) status = K3SchedMlaSelect(c, layer, first_selected);
	if ( status != LM_LAUNCH_OK ) return status;
	const uint32_t passes = K3LayerMlaPasses(a);
	if ( passes <= 1u )
	{
		if ( a->shard_gather_expanded != 0u ) status = K3LayerMlaExpandValues(a, rows, 0u, main);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaGatherPartialsC(a, rows, 0u, main);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaGatherMerge(a, rows, main);
	}
	else
	{
		for ( uint32_t w = 0u; w < passes && status == LM_LAUNCH_OK; w++ )
		{
			if ( w > 0u && a->shard_gather_windows > 1u )
			{
				a->shard_gather_window = w;
				K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
				K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
			}
			if ( a->shard_gather_expanded != 0u ) status = K3LayerMlaExpandValues(a, rows, w, main);
			if ( status == LM_LAUNCH_OK ) status = K3LayerMlaGatherPartialsC(a, rows, w, main);
			if ( status == LM_LAUNCH_OK ) status = K3LayerMlaShardFold(a, rows, w, main);
		}
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaShardFinish(a, rows, main);
	}
	return status != LM_LAUNCH_OK ? status : K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedMlaShard(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( c->state->layer_collective == 0 ) return LM_LAUNCH_ERR_SHAPE;
	if ( a->shard_gather != 0u ) return K3SchedMlaGather(c, layer, accumulate);
	int32_t status;
	if ( K3_MLA_DOWN_SLICED(a, rows) )
	{
		if ( (status = K3CtxClearNorm(a, K3LayerMlaDownSlice(a, rows, main))) != LM_LAUNCH_OK ) return status;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_DOWN);
	}
	else if ( (status = K3CtxClearNorm(a, K3LayerMlaDownC(a, rows, c->multiprocessors, main))) != LM_LAUNCH_OK ) return status;
	if ( (status = K3LayerMlaUpC(a, rows, c->multiprocessors, main)) != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY);
	status = K3LayerMlaIndexC(a, rows, c->multiprocessors, main);
	if ( status == LM_LAUNCH_OK && K3LayerIndexChunks(a, rows) == 1u )
	{
		a->index_chunk = 0u; status = K3LayerMlaIndexSelect(a, rows, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
		if ( status != LM_LAUNCH_OK ) return status;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_BEGIN);
		status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_FINISH);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaIndexMerge(a, rows, main);
		if ( status == LM_LAUNCH_OK ) K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_SELECTED);
	}
	else
	{
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
		if ( status == LM_LAUNCH_OK ) status = K3SchedMlaSelect(c, layer, 0u);
	}
	if ( status != LM_LAUNCH_OK || (status = K3LayerMlaShardPartialsC(a, rows, main)) != LM_LAUNCH_OK ) return status;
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
	if ( status == LM_LAUNCH_OK ) status = K3LayerMhaUpC(a, rows, c->multiprocessors, main);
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
	if ( K3_IS_KDA(layer) ) return K3CtxClearNorm(a, K3LayerKdaC(a, c->rows[K3_LANE_A], c->sequences, c->commit, K3CtxAccum(a, accumulate), c->multiprocessors, main));
	if ( !K3_IS_MLA(layer) ) return LM_LAUNCH_ERR_SHAPE;
	if ( a->kv_shard.degree > 1u && a->shard_mha != 0u ) return K3SchedMlaMha(c, layer, accumulate);
	if ( a->kv_shard.degree > 1u ) return K3SchedMlaShard(c, layer, accumulate);
	return K3CtxClearNorm(a, K3LayerMlaC(a, c->rows[K3_LANE_A], c->context, K3CtxAccum(a, accumulate), c->multiprocessors, main));
}

static inline int32_t K3SchedCellsMoe(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( c->state->layer_collective == 0 || a->tp_sharded == 0u ) return LM_LAUNCH_ERR_SHAPE;
	int32_t status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 0u, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u);
	status = K3LayerSharedUpC(a, rows, a->shared_mid_bf16, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u | K3_COLLECTIVE_FINISH);
	if ( status == LM_LAUNCH_OK ) status = K3LayerMoeSelect(a, rows, packed, main);
	if ( status == LM_LAUNCH_OK && c->state->lazy_acquire != 0 ) status = c->state->lazy_acquire(c->state->lazy_context, layer, (void *)a, (void *)main);
	if ( status == LM_LAUNCH_OK ) status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 1u, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK ) return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
	status = K3LayerSharedDownC(a, rows, a->shared_mid_bf16, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u | K3_COLLECTIVE_FINISH);
	return status != LM_LAUNCH_OK ? status : K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 2u, K3_STREAM_MAIN);
}

static inline int32_t K3SchedMlp(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	if ( !K3_IS_ROUTED(layer) ) return K3CtxClearNorm(a, K3LayerDenseMlpC(a, rows, c->multiprocessors, main));
	if ( K3_EXPERT_CELLS(a) ) return K3SchedCellsMoe(c, layer);
	int32_t status;
	if ( c->state->lazy_acquire != 0 )
	{
		status = K3CtxClearNorm(a, K3LayerMoeRouteC(a, rows, packed, c->multiprocessors, main));
		if ( status == LM_LAUNCH_OK ) status = c->state->lazy_acquire(c->state->lazy_context, layer, (void *)a, (void *)main);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 0u);
	}
	else status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 0u, K3_STREAM_MAIN);
	if ( status == LM_LAUNCH_OK && c->state->layer_collective != 0 ) K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u);
	if ( status == LM_LAUNCH_OK ) status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 1u);
	if ( status == LM_LAUNCH_OK && a->tp_sharded != 0u )
	{
		if ( c->state->layer_collective == 0 ) return LM_LAUNCH_ERR_SHAPE;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
		status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 2u, K3_STREAM_MAIN);
	}
	return status;
}

static inline int32_t K3SchedPairMlaWindows(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t rows_a = c->rows[K3_LANE_A], rows_b = c->rows[K3_LANE_B], windows = K3LayerMlaPasses(a), landing = a->shard_gather_windows > 1u ? 1u : 0u;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN), sa = K3CtxStream(c, K3_STREAM_A), sb = K3CtxStream(c, K3_STREAM_B);
	int32_t status = LM_LAUNCH_OK;
	if ( windows < 2u || K3LayerMlaPasses(b) != windows || b->shard_gather_windows != a->shard_gather_windows || b->shard_gather_expanded != a->shard_gather_expanded )
		return LM_LAUNCH_ERR_SHAPE;
	if ( landing != 0u )
	{
		a->shard_gather_window = 1u;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	}
	for ( uint32_t w = 0u; w < windows && status == LM_LAUNCH_OK; w++ )
	{
		if ( a->shard_gather_expanded != 0u ) status = K3LayerMlaExpandValues(a, rows_a, w, sa);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaGatherPartialsC(a, rows_a, w, sa);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaShardFold(a, rows_a, w, sa);
		if ( status == LM_LAUNCH_OK ) status = K3PairFence(c->state, sb, sa);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaGatherPartialsC(b, rows_b, w, sb);
		if ( status == LM_LAUNCH_OK ) status = K3LayerMlaShardFold(b, rows_b, w, sb);
		if ( status == LM_LAUNCH_OK && w + 1u < windows )
			status = K3PairFence(c->state, sa, main) == LM_LAUNCH_OK ? K3PairFence(c->state, sa, sb) : LM_LAUNCH_ERR_LAUNCH;
		if ( status == LM_LAUNCH_OK && landing != 0u && w + 2u < windows )
		{
			status = K3PairFence(c->state, main, sb);
			a->shard_gather_window = w + 2u;
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
		}
	}
	return status;
}

static inline int32_t K3LaunchSliceC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers,
	uint32_t first_layer, uint32_t layer_count, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows,
	uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	int32_t status;
	K3SliceCtxInit(&c, weights, state, buffers, (K3LayerBuffers *)0, rows, 0u, sequences, commit, packed_rows, context, multiprocessors, stream);
	for ( uint32_t off = 0u; off < layer_count; ++off )
	{
		const uint32_t layer = first_layer + off;
		if ( layer >= K3_LAYERS ) return K3SliceFailure(layer, "shape", LM_LAUNCH_ERR_SHAPE);
		K3CtxBind(&c, K3_LANE_A, off, layer);
		if ( (status = K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_MAIN, 1u)) != LM_LAUNCH_OK ) return K3SliceFailure(layer, "pre-attention", status);
		if ( (status = K3SchedAttention(&c, layer, K3_IS_BOUNDARY(layer) ? 0u : 1u)) != LM_LAUNCH_OK ) return K3SliceFailure(layer, "attention", status);
		if ( K3_IS_BOUNDARY(layer) && buffers->tp_sharded == 0u && (status = K3PartialSet(buffers, buffers->hidden_bf16, rows, stream)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "partial-set", status);
		if ( state->layer_collective != 0 && (status = K3CtxPrefetchRound(&c, off, layer, layer_count, 0u)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "attention-round", status);
		if ( (status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "mlp-attnres", status);
		if ( (status = K3SchedMlp(&c, layer)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, !K3_IS_ROUTED(layer) ? "dense" : state->lazy_acquire != 0 ? "routed-lazy" : "routed", status);
		if ( state->layer_collective != 0 && (status = K3CtxPrefetchRound(&c, off, layer, layer_count, 1u)) != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "mlp-round", status);
		if ( state->lazy_release != 0 ) state->lazy_release(state->lazy_context, layer);
		if ( (status = K3CtxTap(&c, K3_LANE_A, layer, 0u, K3_STREAM_MAIN)) != LM_LAUNCH_OK ) return K3SliceFailure(layer, "tap", status);
	}
	return first_layer + layer_count == K3_LAYERS ? K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_MAIN) : K3CtxCopyRows(&c, K3_LANE_A, K3_STREAM_MAIN);
}

static inline int32_t K3LaunchSlicePairC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *a, K3LayerBuffers *b,
	uint32_t first_layer, uint32_t layer_count, uint32_t rows_a, uint32_t rows_b, uint32_t commit, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	const uint32_t row_shard = first_layer == 0u && layer_count == K3_LAYERS && a->attnres_score_f32 != 0 && b->attnres_score_f32 != 0 ? K3_COLLECTIVE_ROWS : 0u;
	const uint32_t total = rows_a + rows_b;
	uint32_t layer = first_layer;
	int32_t status = LM_LAUNCH_OK;
	K3SliceCtxInit(&c, weights, state, a, b, rows_a, rows_b, 1u, commit, 0u, 0u, multiprocessors, stream);
	c.streams[K3_STREAM_A] = (SparkGpuStream)(uintptr_t)state->pair_stream_a;
	c.streams[K3_STREAM_B] = (SparkGpuStream)(uintptr_t)state->pair_stream_b;
	const SparkGpuStream main = stream, sa = c.streams[K3_STREAM_A], sb = c.streams[K3_STREAM_B];
	if ( K3PairReady(state, a, b, rows_a, rows_b) == 0u ) return LM_LAUNCH_ERR_SHAPE;
#define K3_PAIR_DO(call) do { if ( status == LM_LAUNCH_OK ) status = (call); } while ( 0 )
	K3_PAIR_DO(K3PairFence(state, sa, main));
	K3_PAIR_DO(K3PairFence(state, sb, main));
	for ( uint32_t off = 0u; off < layer_count && status == LM_LAUNCH_OK; ++off )
	{
		layer = first_layer + off;
		if ( layer >= K3_LAYERS ) return K3SliceFailure(layer, "shape", LM_LAUNCH_ERR_SHAPE);
		K3CtxBind(&c, K3_LANE_A, off, layer); K3CtxBind(&c, K3_LANE_B, off, layer);
		K3_PAIR_DO(K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_A, row_shard == 0u ? 1u : 0u));
		if ( K3_IS_KDA(layer) )
		{
			K3_PAIR_DO(K3CtxClearNorm(a, K3LayerKdaC(a, rows_a, 1u, commit, 0, multiprocessors, sa)));
			K3_PAIR_DO(K3PairFence(state, sb, sa));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
			K3_PAIR_DO(K3CtxPreAttention(&c, K3_LANE_B, layer, K3_STREAM_B, row_shard == 0u ? 1u : 0u));
			K3_PAIR_DO(K3CtxClearNorm(b, K3LayerKdaC(b, rows_b, 1u, commit, 0, multiprocessors, sb)));
		}
		else
		{
			K3_PAIR_DO(K3CtxClearNorm(a, K3LayerMlaQueryC(a, rows_a, multiprocessors, sa)));
			K3_PAIR_DO(K3PairFence(state, sb, sa));
			K3_PAIR_DO(K3CtxPreAttention(&c, K3_LANE_B, layer, K3_STREAM_B, row_shard == 0u ? 1u : 0u));
			K3_PAIR_DO(K3CtxClearNorm(b, K3LayerMlaQueryC(b, rows_b, multiprocessors, sb)));
			K3_PAIR_DO(K3LayerMlaGatherPackC(a, rows_a, sb));
			a->shard_gather_window = 0u;
			if ( a->shard_gather_windows != 0u )
				K3_PAIR_DO(a->shard_gather_prefetched != 0u ? K3PairFence(state, main, sb) :
					K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sb, (SparkGpuStream)0, layer, K3_COLLECTIVE_MLA_KEYS, 1u));
			a->shard_gather_prefetched = 0u;
			K3_PAIR_DO(K3LayerMlaGate(a, rows_a, multiprocessors, sa));
			if ( a->shard_gather_windows != 0u ) K3_PAIR_DO(K3PairFence(state, sa, main));
			K3_PAIR_DO(K3LayerMlaGate(b, rows_b, multiprocessors, sb));
			if ( K3LayerMlaPasses(a) <= 1u )
			{
				if ( a->shard_gather_windows != 0u ) K3_PAIR_DO(K3PairFence(state, sb, main));
				if ( a->shard_gather_expanded != 0u )
				{
					if ( a->shard_gather_windows == 0u ) K3_PAIR_DO(K3PairFence(state, sa, sb));
					K3_PAIR_DO(K3LayerMlaExpandValues(a, rows_a, 0u, sa));
				}
				K3_PAIR_DO(K3LayerMlaGatherPartialsC(a, rows_a, 0u, sa)); K3_PAIR_DO(K3LayerMlaGatherMerge(a, rows_a, sa));
				K3_PAIR_DO(K3LayerMlaOutputC(a, rows_a, 0, 1u, multiprocessors, sa));
				K3_PAIR_DO(K3PairFence(state, sb, sa));
				K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
				K3_PAIR_DO(K3LayerMlaGatherPartialsC(b, rows_b, 0u, sb)); K3_PAIR_DO(K3LayerMlaGatherMerge(b, rows_b, sb));
				K3_PAIR_DO(K3LayerMlaOutputC(b, rows_b, 0, 1u, multiprocessors, sb));
			}
			else
			{
				K3_PAIR_DO(K3SchedPairMlaWindows(&c, layer));
				K3_PAIR_DO(K3LayerMlaShardFinish(a, rows_a, sa)); K3_PAIR_DO(K3LayerMlaOutputC(a, rows_a, 0, 1u, multiprocessors, sa));
				K3_PAIR_DO(K3PairFence(state, sb, sa));
				K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
				K3_PAIR_DO(K3LayerMlaShardFinish(b, rows_b, sb)); K3_PAIR_DO(K3LayerMlaOutputC(b, rows_b, 0, 1u, multiprocessors, sb));
			}
		}
		K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, sb, layer, row_shard, 0u));
		if ( status != LM_LAUNCH_OK ) return K3SliceFailure(layer, "pair-attention", status);
		a->attnres_next_weight = off + 1u < layer_count ? weights[off + 1u].attnres_attn_weight : a->attnres_out_weight;
		b->attnres_next_weight = off + 1u < layer_count ? weights[off + 1u].attnres_attn_weight : b->attnres_out_weight;
		if ( row_shard == 0u ) K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_A));
		if ( !K3_IS_ROUTED(layer) )
		{
			K3_PAIR_DO(K3CtxClearNorm(a, K3LayerDenseMlpC(a, rows_a, multiprocessors, sa)));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, 1u | row_shard, 0u));
			if ( row_shard == 0u ) K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_B, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_B));
			K3_PAIR_DO(K3CtxClearNorm(b, K3LayerDenseMlpC(b, rows_b, multiprocessors, sb)));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, sb, layer, 1u | row_shard, 0u));
			if ( status != LM_LAUNCH_OK ) return K3SliceFailure(layer, "pair-dense", status);
		}
		else
		{
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_A, rows_a, rows_a * K3_TOP_K, 0u, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, (SparkGpuStream)0, layer, 2u, 1u));
			K3_PAIR_DO(K3LayerSharedUpC(a, rows_a, a->shared_mid_bf16, multiprocessors, sa));
			K3_PAIR_DO(K3PairFence(state, sa, main));
			if ( row_shard == 0u ) K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_B, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_B));
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_B, rows_b, rows_b * K3_TOP_K, 0u, K3_STREAM_B));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, (SparkGpuStream)0, layer, 2u, 1u));
			K3_PAIR_DO(K3LayerSharedUpC(b, rows_b, b->shared_mid_bf16, multiprocessors, sb));
			K3_PAIR_DO(K3PairFence(state, sa, main)); K3_PAIR_DO(K3PairFence(state, sa, sb));
			if ( status == LM_LAUNCH_OK && off + 1u < layer_count && K3_IS_MLA(layer + 1u) && a->shard_gather != 0u && a->shard_gather_windows > 1u && a->shard_gather_history != 0u )
			{
				K3_PAIR_DO(K3LayerMlaPrefetchPackC(a, rows_a, &state->mla_cache[((layer + 1u) / 4u) - state->first_mla_index], 1u, sb));
				a->shard_gather_window = 0u;
				K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sb, (SparkGpuStream)0, layer + 1u, K3_COLLECTIVE_MLA_KEYS, 1u));
				if ( status == LM_LAUNCH_OK ) a->shard_gather_prefetched = 1u;
			}
			K3_PAIR_DO(K3LayerMoeSelect(a, total, total * K3_TOP_K, sa));
			if ( status == LM_LAUNCH_OK && state->lazy_acquire != 0 ) status = state->lazy_acquire(state->lazy_context, layer, (void *)a, (void *)sa);
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_A, total, total * K3_TOP_K, 1u, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, 3u, 1u));
			K3_PAIR_DO(K3LayerSharedDownC(b, rows_b, b->shared_mid_bf16, multiprocessors, sb));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sa, sb, layer, 3u, 1u));
			K3_PAIR_DO(K3LayerSharedDownC(a, rows_a, a->shared_mid_bf16, multiprocessors, sa));
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_A, rows_a, rows_a * K3_TOP_K, 2u, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, 1u | row_shard, 0u));
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_B, rows_b, rows_b * K3_TOP_K, 2u, K3_STREAM_B));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, sb, layer, 1u | row_shard, 0u));
			if ( status != LM_LAUNCH_OK ) return K3SliceFailure(layer, "pair-routed", status);
		}
		if ( state->lazy_release != 0 ) state->lazy_release(state->lazy_context, layer);
		if ( row_shard == 0u ) { K3_PAIR_DO(K3CtxTap(&c, K3_LANE_A, layer, 0u, K3_STREAM_A)); K3_PAIR_DO(K3CtxTap(&c, K3_LANE_B, layer, rows_a, K3_STREAM_B)); }
	}
	if ( status != LM_LAUNCH_OK ) return K3SliceFailure(layer, "pair", status);
	if ( first_layer + layer_count == K3_LAYERS )
	{
		if ( row_shard == 0u ) { K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_A)); K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_B, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_B)); }
	}
	else { K3_PAIR_DO(K3CtxCopyRows(&c, K3_LANE_A, K3_STREAM_A)); K3_PAIR_DO(K3CtxCopyRows(&c, K3_LANE_B, K3_STREAM_B)); }
	K3_PAIR_DO(K3PairFence(state, main, sa)); K3_PAIR_DO(K3PairFence(state, main, sb));
#undef K3_PAIR_DO
	return status;
}

static inline int32_t K3LaunchSliceHalfC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers,
	uint32_t layer, uint32_t phase, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows,
	uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	int32_t status;
	K3SliceCtxInit(&c, weights, state, buffers, (K3LayerBuffers *)0, rows, 0u, sequences, commit, packed_rows, context, multiprocessors, stream);
	if ( phase == 0u )
	{
		K3CtxBind(&c, K3_LANE_A, 0u, layer);
		status = K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_MAIN, 1u);
		if ( status == LM_LAUNCH_OK ) status = K3SchedAttention(&c, layer, K3_IS_BOUNDARY(layer) ? 0u : 1u);
		if ( status != LM_LAUNCH_OK ) return status;
		return K3_IS_BOUNDARY(layer) && buffers->tp_sharded == 0u ? K3PartialSet(buffers, buffers->hidden_bf16, rows, stream) : LM_LAUNCH_OK;
	}
	if ( !K3_IS_ROUTED(layer) )
	{
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		return status == LM_LAUNCH_OK ? K3CtxClearNorm(buffers, K3LayerDenseMlpC(buffers, rows, multiprocessors, stream)) : status;
	}
	if ( phase == 1u )
	{
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		return status == LM_LAUNCH_OK ? K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, 0u, K3_STREAM_MAIN) : status;
	}
	return K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, phase == 2u ? 1u : 2u, K3_STREAM_MAIN);
}

static inline int32_t K3FoldAcceptedC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers,
	uint32_t first_layer, uint32_t layer_count, uint32_t sequences, const uint32_t *verify_row_begin,
	const uint32_t *verify_row_indices, const uint32_t *accepted, uint32_t slab_rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	(void)multiprocessors;
	if ( weights == 0 || state == 0 || buffers == 0 || verify_row_begin == 0 || accepted == 0 ||
		first_layer > K3_LAYERS || layer_count > K3_LAYERS - first_layer || sequences == 0u || sequences > state->sequences ||
		state->verify_rows == 0u || state->replay_active == 0u || state->replay_conv_q == 0 || state->replay_conv_k == 0 ||
		state->replay_conv_v == 0 || state->replay_retention == 0 || state->replay_write_gate == 0 ||
		slab_rows == 0u || slab_rows > state->verify_rows || state->kda_state_bf16 != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	for ( uint32_t layer = first_layer; layer < first_layer + layer_count; ++layer )
	{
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
		if ( LmCausalConvStreamsLaunchC(K3_KDA_CONV_KERNEL, LM_CONV_SWISH, 1u, &conv, buffers->kda_state_index, verify_row_begin,
				accepted, sequences, 1u, verify_row_indices, slab_rows, stream, (const uint32_t *)0) != SPARK_GPU_SUCCESS ||
			K3Skl2_k3_fold_l2_norm_128(slab_rows, rank_heads, 1u, 0u, 1u, stream, buffers->query_bf16, buffers->key_bf16, rank_heads, slab_rows, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
			LmDeltaRuleColumnLaunchC(K3_KDA_VALUE_DIM, buffers->kda_state_pool, slot_bytes, buffers->kda_state_index, verify_row_begin,
				accepted, buffers->query_bf16, buffers->key_bf16, buffers->value_bf16, buffers->replay_retention, buffers->replay_write_gate,
				buffers->attention_out_bf16, rank_heads, 1u, sequences, 1u, verify_row_indices, stream, (const uint32_t *)0, (const uint32_t *)0, (float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}
