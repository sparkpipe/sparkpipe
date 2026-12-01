#pragma once
#define SPARKPIPE_K3_SLICE_H 1
#include <stdio.h>
#include <string.h>
#include "model-families/k3/source/layer.h"
#include "sparkpipe/spark_k3_family.h"
#include "sparkpipe/spark_k3_resident_decode_stage_cuda.h"
#include "sparkpipe/spark_gpu.h"

#ifdef __cplusplus
#define K3_SLICE_ASSERT(cond, msg) static_assert(cond, msg)
#define K3_ALIGNOF(type) alignof(type)
#else
#define K3_SLICE_ASSERT(cond, msg) _Static_assert(cond, msg)
#define K3_ALIGNOF(type) _Alignof(type)
#endif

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
	uint32_t count;
	uint32_t total;
	uint32_t cap;
} LmL2LoadPlan;

K3_SLICE_ASSERT(sizeof(LmL2LoadPlan) == 112u && K3_ALIGNOF(LmL2LoadPlan) == 8u, "L2 load plan ABI");

static inline void LmL2LoadBegin(LmL2LoadPlan *plan, uint32_t cap)
{
	for ( uint32_t r = 0u; r < K3_L2_LOAD_RANGES; r++ ) { plan->base[r] = 0; plan->bytes[r] = 0u; }
	plan->count = 0u; plan->total = 0u; plan->cap = cap;
}

static inline void LmL2LoadAdd(LmL2LoadPlan *plan, const void *base, uint64_t bytes)
{
	if ( base == 0 || ((uintptr_t)base % 16u) != 0u || plan->count == K3_L2_LOAD_RANGES || plan->total >= plan->cap )
		return;
	const uint64_t room = plan->cap - plan->total;
	bytes = (bytes < room ? bytes : room) & ~(uint64_t)15u;
	if ( bytes == 0u )
		return;
	plan->base[plan->count] = (const uint8_t *)base;
	plan->bytes[plan->count] = (uint32_t)bytes;
	plan->count++;
	plan->total += (uint32_t)bytes;
}

static inline SparkGpuError LmL2LoadLaunch(const LmL2LoadPlan *plan, uint32_t blocks, SparkGpuStream stream)
{
	if ( plan->count == 0u )
		return SPARK_GPU_SUCCESS;
	return K3Skl2_k3_l2_load_256(blocks, 1u, 1u, 0u, 1u, stream, plan);
}

typedef struct K3SliceState
{
	uint8_t *kda_state;
	uint16_t *kda_q_window;
	uint16_t *kda_k_window;
	uint16_t *kda_v_window;
	const LmKvView *mla_cache;
	const LmKvView *index_cache;
	uint16_t *replay_conv_q;
	uint16_t *replay_conv_k;
	uint16_t *replay_conv_v;
	float *replay_retention;
	float *replay_write_gate;
	uint32_t verify_rows;
	uint32_t replay_active;
	uint16_t *tap_slab;
	uint64_t tap_row_stride;
	uint32_t tap_active;
	int16_t tap_output[K3_LAYERS];
	uint32_t sequences;
	uint32_t kda_rank_heads;
	uint32_t kda_state_bf16;
	uint32_t first_mla_index;
	uint32_t first_kda_index;
	void (*layer_collective)(void *context, void *stream, uint32_t layer,
		uint32_t phase);
	uint32_t (*collective_published)(void *context);
	void *collective_context;
	void *collective_pair_context;
	void *pair_stream_a;
	void *pair_stream_b;
	void *pair_fence;
	void *load_stream;
	void *load_fork;
	void *load_join;
	void *lazy_context;
	int32_t (*lazy_acquire)(void *context, uint32_t layer, void *buffers, void *stream);
	void (*lazy_release)(void *context, uint32_t layer);
	uint32_t fuse_shared_out;
} K3SliceState;

K3_SLICE_ASSERT(K3_KDA_LAYER_COUNT + K3_MLA_LAYER_COUNT == K3_LAYERS,
	"every layer is exactly one of the two kinds");
K3_SLICE_ASSERT((90u - (90u / 4u)) == K3_KDA_LAYER_COUNT - 1u,
	"the last KDA layer must land on the last KDA pool slot");
K3_SLICE_ASSERT(((K3_LAYERS - 1u) / 4u) == K3_MLA_LAYER_COUNT - 1u,
	"the trailing MLA layer must land on the last cache view");

static inline void K3BindLayer(const K3LayerWeights *weights, K3LayerBuffers *buffers)
{
	buffers->attn_norm_weight = weights->attn_norm_weight;
	buffers->mlp_norm_weight = weights->mlp_norm_weight;
	buffers->kda_qkv_beta_weight = weights->kda_qkv_beta_weight;
	buffers->kda_decay_down_weight = weights->kda_decay_down_weight;
	buffers->kda_q_conv_weight = weights->kda_q_conv_weight;
	buffers->kda_k_conv_weight = weights->kda_k_conv_weight;
	buffers->kda_v_conv_weight = weights->kda_v_conv_weight;
	buffers->kda_decay_up_weight = weights->kda_decay_up_weight;
	buffers->kda_decay_bias = weights->kda_decay_bias;
	buffers->kda_head_log_scale = weights->kda_head_log_scale;
	buffers->kda_gate_weight = weights->kda_gate_weight;
	buffers->kda_out_norm_weight = weights->kda_out_norm_weight;
	buffers->kda_out_weight = weights->kda_out_weight;
	buffers->kda_out_scale = weights->kda_out_scale;
	buffers->mla_q_down_weight = weights->mla_q_down_weight;
	buffers->mla_q_down_scale = weights->mla_q_down_scale;
	buffers->mla_q_norm_weight = weights->mla_q_norm_weight;
	buffers->mla_q_up_weight = weights->mla_q_up_weight;
	buffers->mla_q_up_scale = weights->mla_q_up_scale;
	buffers->mla_kv_a_weight = weights->mla_kv_a_weight;
	buffers->mla_kv_a_scale = weights->mla_kv_a_scale;
	buffers->mla_kv_a_norm_weight = weights->mla_kv_a_norm_weight;
	buffers->mla_kv_b_value_weight = weights->mla_kv_b_value_weight;
	buffers->mla_q_b_weight = weights->mla_q_b_weight;
	buffers->mla_kv_b_key_full_weight = weights->mla_kv_b_key_full_weight;
	buffers->mla_kv_b_value_full_weight = weights->mla_kv_b_value_full_weight;
	buffers->mla_kv_b_scale = weights->mla_kv_b_scale;
	buffers->mla_gate_weight = weights->mla_gate_weight;
	buffers->mla_out_weight = weights->mla_out_weight;
	buffers->mla_out_scale = weights->mla_out_scale;
	buffers->mla_index_query_weight = weights->mla_index_query_weight;
	buffers->mla_index_key_weight = weights->mla_index_key_weight;
	buffers->mla_index_head_weight = weights->mla_index_head_weight;
	buffers->mla_index_norm_weight = weights->mla_index_norm_weight;
	buffers->mla_index_norm_bias = weights->mla_index_norm_bias;
	buffers->router_weight = weights->router_weight;
	buffers->router_bias = weights->router_bias;
	buffers->routed_down_weight = weights->routed_down_weight;
	buffers->routed_down_scale = weights->routed_down_scale;
	buffers->routed_up_weight = weights->routed_up_weight;
	buffers->routed_up_scale = weights->routed_up_scale;
	buffers->routed_norm_weight = weights->routed_norm_weight;
	buffers->expert_w1_weight = weights->expert_w1_weight;
	buffers->expert_w2_weight = weights->expert_w2_weight;
	buffers->expert_interleave = weights->expert_interleave;
	buffers->expert_tile_k = weights->expert_tile_k;
	buffers->shared_w1_weight = weights->shared_w1_weight;
	buffers->shared_w1_scale = weights->shared_w1_scale;
	buffers->shared_w2_weight = weights->shared_w2_weight;
	buffers->shared_w2_scale = weights->shared_w2_scale;
	buffers->dense_gate_up_weight = weights->dense_gate_up_weight;
	buffers->dense_gate_up_scale = weights->dense_gate_up_scale;
	buffers->dense_down_weight = weights->dense_down_weight;
	buffers->dense_down_scale = weights->dense_down_scale;
	buffers->attnres_attn_weight = weights->attnres_attn_weight;
	buffers->attnres_mlp_weight = weights->attnres_mlp_weight;
}

static inline void K3BindLayerState(const K3SliceState *state, uint32_t layer, K3LayerBuffers *buffers)
{
	uint32_t mla_index = (layer / 4u) - state->first_mla_index;
	uint32_t kda_index = (layer - (layer / 4u)) - state->first_kda_index;
	uint64_t sequences = state->sequences;
	uint64_t heads = state->kda_rank_heads;
	uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(state->kda_rank_heads,
		state->kda_state_bf16);
	buffers->kda_state_bf16 = state->kda_state_bf16;
	buffers->kda_state_pool = state->kda_state
		+ ((uint64_t)kda_index * sequences * slot_bytes);
	buffers->kda_q_window = state->kda_q_window
		+ ((uint64_t)kda_index * sequences * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	buffers->kda_k_window = state->kda_k_window
		+ ((uint64_t)kda_index * sequences * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	buffers->kda_v_window = state->kda_v_window
		+ ((uint64_t)kda_index * sequences * heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL);
	const uint64_t replay_rows = state->replay_active != 0u ? state->verify_rows : 0u;
	buffers->replay_conv_q = state->replay_conv_q == 0 || replay_rows == 0u ? 0 : state->replay_conv_q
		+ ((uint64_t)kda_index * replay_rows * heads * K3_KDA_KEY_DIM);
	buffers->replay_conv_k = state->replay_conv_k == 0 || replay_rows == 0u ? 0 : state->replay_conv_k
		+ ((uint64_t)kda_index * replay_rows * heads * K3_KDA_KEY_DIM);
	buffers->replay_conv_v = state->replay_conv_v == 0 || replay_rows == 0u ? 0 : state->replay_conv_v
		+ ((uint64_t)kda_index * replay_rows * heads * K3_KDA_VALUE_DIM);
	buffers->replay_retention = state->replay_retention == 0 || replay_rows == 0u ? 0 : state->replay_retention
		+ ((uint64_t)kda_index * replay_rows * heads * K3_KDA_KEY_DIM);
	buffers->replay_write_gate = state->replay_write_gate == 0 || replay_rows == 0u ? 0 : state->replay_write_gate
		+ ((uint64_t)kda_index * replay_rows * heads);
	if ( K3_LAYER_KIND(layer) == LM_LAYER_LATENT )
	{
		buffers->cache = state->mla_cache[mla_index];
		buffers->cache_shard.pages = buffers->cache;
		buffers->cache_shard.shard = buffers->kv_shard;
		if ( state->index_cache != 0 )
		{
			buffers->index_cache = state->index_cache[mla_index];
			buffers->index_shard.pages = buffers->index_cache;
			buffers->index_shard.shard = buffers->kv_shard;
		}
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
	{
		LmL2LoadAdd(plan, b->dense_gate_up_weight, (uint64_t)K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u) * row);
		return;
	}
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
	if ( K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT )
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

static inline int32_t K3L2LoadRound(const K3SliceState *state, uint32_t layer, uint32_t phase, const LmL2LoadPlan *plan, SparkGpuStream stream)
{
	void *stream_word = (void *)(uintptr_t)stream;
	SparkGpuStream side = (SparkGpuStream)(uintptr_t)state->load_stream;
	uint32_t forked = 0u;
	SparkGpuError error = SPARK_GPU_SUCCESS;
	state->layer_collective(state->collective_context, stream_word, layer, phase | K3_COLLECTIVE_BEGIN);
	if ( plan != 0 && plan->count != 0u && side != 0 && state->collective_published != 0 &&
		state->collective_published(state->collective_context) != 0u )
	{
		error = SparkGpuEventRecord((SparkGpuEvent)state->load_fork, stream);
		if ( error == SPARK_GPU_SUCCESS )
			error = SparkGpuStreamWaitEvent(side, (SparkGpuEvent)state->load_fork, 0u);
		if ( error == SPARK_GPU_SUCCESS )
			error = LmL2LoadLaunch(plan, K3_L2_LOAD_BLOCKS, side);
		if ( error == SPARK_GPU_SUCCESS )
			error = SparkGpuEventRecord((SparkGpuEvent)state->load_join, side);
		forked = error == SPARK_GPU_SUCCESS ? 1u : 0u;
	}
	state->layer_collective(state->collective_context, stream_word, layer, phase | K3_COLLECTIVE_FINISH);
	if ( forked != 0u )
		error = SparkGpuStreamWaitEvent(stream, (SparkGpuEvent)state->load_join, 0u);
	if ( error != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t K3SliceFailure(uint32_t layer, const char *phase, int32_t status)
{
	fprintf(stderr, "k3 slice failed layer=%u phase=%s status=%d\n", layer, phase, status);
	return status;
}

static inline uint32_t K3PairReady(const K3SliceState *state, const K3LayerBuffers *a, const K3LayerBuffers *b, uint32_t rows_a, uint32_t rows_b)
{
	return state->layer_collective != 0 && state->collective_pair_context != 0 &&
		state->pair_stream_a != 0 && state->pair_stream_b != 0 && state->pair_fence != 0 &&
		a->tp_sharded != 0u && b->tp_sharded != 0u && K3_EXPERT_CELLS(a) && a->kv_shard.degree > 1u &&
		K3LayerMlaGatherReady(a, rows_a) != 0u && K3LayerMlaGatherReady(b, rows_b) != 0u ? 1u : 0u;
}

static inline int32_t K3PairFence(const K3SliceState *state, SparkGpuStream waiter, SparkGpuStream signaler)
{
	SparkGpuEvent fence = (SparkGpuEvent)state->pair_fence;
	if ( SparkGpuEventRecord(fence, signaler) != SPARK_GPU_SUCCESS || SparkGpuStreamWaitEvent(waiter, fence, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t K3PairRound(const K3SliceState *state, void *lane, SparkGpuStream main, SparkGpuStream producer, SparkGpuStream consumer, uint32_t layer, uint32_t phase, uint32_t split)
{
	void *const word = (void *)(uintptr_t)main;
	if ( K3PairFence(state, main, producer) != LM_LAUNCH_OK )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	state->layer_collective(lane, word, layer, phase);
	if ( split != 0u )
		state->layer_collective(lane, word, layer, phase | K3_COLLECTIVE_FINISH);
	return consumer != 0 ? K3PairFence(state, consumer, main) : LM_LAUNCH_OK;
}

typedef struct K3SliceCtx
{
	const K3LayerWeights *weights;
	const K3SliceState *state;
	K3LayerBuffers *buffers[2];
	SparkGpuStream streams[3];
	uint32_t rows[2];
	uint32_t sequences;
	uint32_t commit;
	uint32_t packed_rows;
	uint32_t context;
	uint32_t multiprocessors;
	LmL2LoadPlan load;
} K3SliceCtx;

static inline void K3SliceCtxInit(K3SliceCtx *c, const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *a,
	K3LayerBuffers *b, uint32_t rows_a, uint32_t rows_b, uint32_t sequences, uint32_t commit, uint32_t packed_rows, uint32_t context,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	memset(c, 0, sizeof(*c));
	c->weights = weights;
	c->state = state;
	c->buffers[K3_LANE_A] = a;
	c->buffers[K3_LANE_B] = b;
	c->streams[K3_STREAM_MAIN] = stream;
	c->rows[K3_LANE_A] = rows_a;
	c->rows[K3_LANE_B] = rows_b;
	c->sequences = sequences;
	c->commit = commit;
	c->packed_rows = packed_rows;
	c->context = context;
	c->multiprocessors = multiprocessors;
}

static inline SparkGpuStream K3CtxStream(const K3SliceCtx *c, uint32_t stream)
{
	return stream == K3_STREAM_NONE ? (SparkGpuStream)0 : c->streams[stream];
}

static inline void *K3CtxCollectiveLane(const K3SliceCtx *c, uint32_t lane)
{
	return lane == K3_LANE_A ? c->state->collective_context : c->state->collective_pair_context;
}

static inline uint16_t *K3CtxAccum(const K3LayerBuffers *b, uint32_t accumulate)
{
	return accumulate != 0u ? b->attnres_partial_bf16 : (uint16_t *)0;
}

static inline void K3CtxBind(K3SliceCtx *c, uint32_t lane, uint32_t offset, uint32_t layer)
{
	K3BindLayer(&c->weights[offset], c->buffers[lane]);
	K3BindLayerState(c->state, layer, c->buffers[lane]);
}

static inline void K3CtxSetNextAttnRes(K3SliceCtx *c, uint32_t lane, uint32_t offset, uint32_t layer_count)
{
	K3LayerBuffers *b = c->buffers[lane];
	b->attnres_next_weight = offset + 1u < layer_count ? c->weights[offset + 1u].attnres_attn_weight : b->attnres_out_weight;
}

static inline int32_t K3CtxAttnRes(K3SliceCtx *c, uint32_t lane, uint32_t site, uint32_t sources, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const void *weight = site == K3_ATTNRES_ATTENTION ? b->attnres_attn_weight : site == K3_ATTNRES_MLP ? b->attnres_mlp_weight : b->attnres_out_weight;
	const void *norm = site == K3_ATTNRES_ATTENTION ? b->attn_norm_weight : site == K3_ATTNRES_MLP ? b->mlp_norm_weight : (const void *)0;
	return K3AttnResWithNorm(b, weight, norm, sources, c->rows[lane], K3CtxStream(c, stream));
}

static inline int32_t K3CtxPartialSet(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	const K3LayerBuffers *b = c->buffers[lane];
	return K3PartialSet(b, b->hidden_bf16, c->rows[lane], K3CtxStream(c, stream));
}

static inline int32_t K3CtxBankStore(K3SliceCtx *c, uint32_t lane, uint32_t bank, uint32_t stream)
{
	return K3BankStore(c->buffers[lane], bank, c->rows[lane], K3CtxStream(c, stream));
}

static inline void K3CtxCollective(K3SliceCtx *c, uint32_t lane, uint32_t stream, uint32_t layer, uint32_t phase)
{
	c->state->layer_collective(K3CtxCollectiveLane(c, lane), (void *)(uintptr_t)K3CtxStream(c, stream), layer, phase);
}

static inline int32_t K3CtxKda(K3SliceCtx *c, uint32_t lane, uint32_t sequences, uint32_t accumulate, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerKdaC(b, c->rows[lane], sequences, c->commit, K3CtxAccum(b, accumulate), c->multiprocessors, K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxMlaLocal(K3SliceCtx *c, uint32_t lane, uint32_t accumulate, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerMlaC(b, c->rows[lane], c->context, K3CtxAccum(b, accumulate), c->multiprocessors, K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxMlaQuery(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerMlaQueryC(b, c->rows[lane], c->multiprocessors, K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxMlaDownSlice(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerMlaDownSlice(b, c->rows[lane], K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxMlaDown(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerMlaDownC(b, c->rows[lane], c->multiprocessors, K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxDense(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerDenseMlpC(b, c->rows[lane], c->multiprocessors, K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxLatentMoe(K3SliceCtx *c, uint32_t lane, uint32_t rows, uint32_t packed_rows, uint32_t phase, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	if ( phase == 2u )
		b->fuse_shared_out = K3_EXPERT_CELLS(b) && b->tp_sharded != 0u && c->state->layer_collective != 0 && c->state->fuse_shared_out != 0u ? 1u : 0u;
	const int32_t status = K3LayerLatentMoeC(b, rows, packed_rows, c->multiprocessors, K3CtxStream(c, stream), phase);
	if ( phase == 0u )
		b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxMoeRoute(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	K3LayerBuffers *b = c->buffers[lane];
	const int32_t status = K3LayerMoeRouteC(b, c->rows[lane], c->packed_rows, c->multiprocessors, K3CtxStream(c, stream));
	b->normed_ready = 0u;
	return status;
}

static inline int32_t K3CtxMlpPrefetchRound(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *b = c->buffers[K3_LANE_A];
	K3L2PlanMoe(b, layer, &c->load);
	b->defer_partial_add = 1u;
	const int32_t status = K3L2LoadRound(c->state, layer, 0u, &c->load, K3CtxStream(c, K3_STREAM_MAIN));
	b->defer_partial_add = 0u;
	return status;
}

static inline int32_t K3CtxAttentionPrefetchRound(K3SliceCtx *c, uint32_t offset, uint32_t layer, uint32_t layer_count)
{
	K3LayerBuffers *b = c->buffers[K3_LANE_A];
	c->load.count = 0u;
	if ( offset + 1u < layer_count )
	{
		K3LayerBuffers next = *b;
		K3BindLayer(&c->weights[offset + 1u], &next);
		K3L2PlanAttention(&next, layer + 1u, &c->load);
	}
	b->defer_partial_add = c->state->tap_slab == 0 && (offset + 1u < layer_count || layer + 1u == K3_LAYERS) ? 1u : 0u;
	const int32_t status = K3L2LoadRound(c->state, layer, 1u, &c->load, K3CtxStream(c, K3_STREAM_MAIN));
	b->defer_partial_add = 0u;
	return status;
}

static inline int32_t K3CtxTap(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t row_offset, uint32_t stream)
{
	const K3SliceState *state = c->state;
	const K3LayerBuffers *b = c->buffers[lane];
	const uint32_t rows = c->rows[lane];
	if ( state->tap_slab != 0 && state->tap_output[layer] >= 0 )
		return NormSkl2_lm_copy_rows_strided_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(rows), 1u, 0u, 1u,
			K3CtxStream(c, stream), b->attnres_partial_bf16, state->tap_slab + (uint64_t)row_offset * state->tap_row_stride +
			((uint64_t)state->tap_output[layer] * K3_HIDDEN), rows, K3_HIDDEN, state->tap_row_stride) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_OK;
}

static inline int32_t K3CtxCopyRows(K3SliceCtx *c, uint32_t lane, uint32_t stream)
{
	const K3LayerBuffers *b = c->buffers[lane];
	const uint32_t rows = c->rows[lane];
	return NormSkl2_lm_copy_rows_pdl_bf16x8((K3_HIDDEN + K3_LAYER_THREADS - 1u) / K3_LAYER_THREADS, LmLaunchGridRows(rows), 1u, 0u, 1u,
		K3CtxStream(c, stream), b->attnres_partial_bf16, b->hidden_bf16, rows, K3_HIDDEN) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3CtxPreAttention(K3SliceCtx *c, uint32_t lane, uint32_t layer, uint32_t stream, uint32_t residual)
{
	int32_t status = LM_LAUNCH_OK;
	if ( layer > 0u && residual != 0u )
		status = K3CtxAttnRes(c, lane, K3_ATTNRES_ATTENTION, K3_ATTN_SOURCES(layer), stream);
	if ( status == LM_LAUNCH_OK && K3_IS_BOUNDARY(layer) )
	{
		if ( layer == 0u )
			status = K3CtxPartialSet(c, lane, stream);
		if ( status == LM_LAUNCH_OK )
			status = K3CtxBankStore(c, lane, K3_BANK(layer), stream);
	}
	return status;
}

static inline int32_t K3SchedMlaSelect(K3SliceCtx *c, uint32_t layer, uint32_t first_selected)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	const uint32_t chunks = K3LayerIndexChunks(a, rows);
	int32_t status = LM_LAUNCH_OK;
	for ( uint32_t chunk = 0u; status == LM_LAUNCH_OK && chunk < chunks; chunk++ )
	{
		a->index_chunk = chunk;
		if ( chunk > 0u || first_selected == 0u )
			status = K3LayerMlaIndexSelect(a, rows, main);
		if ( status != LM_LAUNCH_OK )
			break;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX);
		status = K3LayerMlaIndexMerge(a, rows, main);
		if ( status == LM_LAUNCH_OK )
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_SELECTED);
	}
	return status;
}

static inline int32_t K3SchedMlaGather(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	const uint32_t has_keys = a->shard_gather_windows != 0u ? 1u : 0u;
	uint32_t window, first_selected = 0u;
	int32_t status = K3CtxMlaQuery(c, K3_LANE_A, K3_STREAM_MAIN);
	if ( status == LM_LAUNCH_OK && has_keys != 0u )
		status = K3LayerMlaGatherPackC(a, rows, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( has_keys != 0u )
	{
		a->shard_gather_window = 0u;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
	}
	status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
	if ( status == LM_LAUNCH_OK )
		status = K3LayerMlaIndexC(a, rows, c->multiprocessors, main);
	if ( status == LM_LAUNCH_OK && K3LayerIndexChunks(a, rows) > 0u )
	{
		a->index_chunk = 0u;
		status = K3LayerMlaIndexSelect(a, rows, main);
		first_selected = 1u;
	}
	if ( has_keys != 0u )
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	if ( status == LM_LAUNCH_OK )
		status = K3SchedMlaSelect(c, layer, first_selected);
	if ( status != LM_LAUNCH_OK )
		return status;
	if ( K3LayerMlaPasses(a) <= 1u )
	{
		if ( status == LM_LAUNCH_OK && a->shard_gather_expanded != 0u )
			status = K3LayerMlaExpandValues(a, rows, 0u, main);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaGatherPartialsC(a, rows, 0u, main);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaGatherMerge(a, rows, main);
	}
	else
	{
		const uint32_t passes = K3LayerMlaPasses(a);
		for ( window = 0u; window < passes && status == LM_LAUNCH_OK; window++ )
		{
			if ( window > 0u && a->shard_gather_windows > 1u )
			{
				a->shard_gather_window = window;
				K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
				K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
			}
			if ( a->shard_gather_expanded != 0u )
				status = K3LayerMlaExpandValues(a, rows, window, main);
			if ( status == LM_LAUNCH_OK )
				status = K3LayerMlaGatherPartialsC(a, rows, window, main);
			if ( status == LM_LAUNCH_OK )
				status = K3LayerMlaShardFold(a, rows, window, main);
		}
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaShardFinish(a, rows, main);
	}
	if ( status != LM_LAUNCH_OK )
		return status;
	return K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedMlaShard(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status;
	if ( c->state->layer_collective == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( a->shard_gather != 0u )
		return K3SchedMlaGather(c, layer, accumulate);
	if ( K3_MLA_DOWN_SLICED(a, rows) )
	{
		status = K3CtxMlaDownSlice(c, K3_LANE_A, K3_STREAM_MAIN);
		if ( status != LM_LAUNCH_OK )
			return status;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_DOWN);
	}
	else
		status = K3CtxMlaDown(c, K3_LANE_A, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK )
		return status;
	status = K3LayerMlaUpC(a, rows, c->multiprocessors, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY);
	status = K3LayerMlaIndexC(a, rows, c->multiprocessors, main);
	if ( status == LM_LAUNCH_OK && K3LayerIndexChunks(a, rows) == 1u )
	{
		a->index_chunk = 0u;
		status = K3LayerMlaIndexSelect(a, rows, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
		if ( status != LM_LAUNCH_OK )
			return status;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_BEGIN);
		status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_INDEX | K3_COLLECTIVE_FINISH);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaIndexMerge(a, rows, main);
		if ( status == LM_LAUNCH_OK )
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_SELECTED);
	}
	else
	{
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_QUERY | K3_COLLECTIVE_FINISH);
		if ( status == LM_LAUNCH_OK )
			status = K3SchedMlaSelect(c, layer, 0u);
	}
	if ( status != LM_LAUNCH_OK )
		return status;
	status = K3LayerMlaShardPartialsC(a, rows, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_PARTIALS);
	status = K3LayerMlaShardMerge(a, rows, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	return K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedMlaMha(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status = K3CtxMlaDown(c, K3_LANE_A, K3_STREAM_MAIN);
	if ( status == LM_LAUNCH_OK )
		status = K3LayerMhaUpC(a, rows, c->multiprocessors, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_MHA_QUERY);
	status = K3LayerMlaGate(a, rows, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_MHA_QUERY | K3_COLLECTIVE_FINISH);
	if ( status != LM_LAUNCH_OK )
		return status;
	status = K3LayerMhaPartialsC(a, rows, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_MHA_PARTIALS);
	status = K3LayerMhaMerge(a, rows, main);
	if ( status != LM_LAUNCH_OK )
		return status;
	return K3LayerMlaOutputC(a, rows, K3CtxAccum(a, accumulate), 1u, c->multiprocessors, main);
}

static inline int32_t K3SchedAttention(K3SliceCtx *c, uint32_t layer, uint32_t accumulate)
{
	const K3LayerBuffers *a = c->buffers[K3_LANE_A];
	if ( K3_IS_KDA(layer) )
		return K3CtxKda(c, K3_LANE_A, c->sequences, accumulate, K3_STREAM_MAIN);
	if ( K3_IS_MLA(layer) )
	{
		if ( a->kv_shard.degree > 1u && a->shard_mha != 0u )
			return K3SchedMlaMha(c, layer, accumulate);
		if ( a->kv_shard.degree > 1u )
			return K3SchedMlaShard(c, layer, accumulate);
		return K3CtxMlaLocal(c, K3_LANE_A, accumulate, K3_STREAM_MAIN);
	}
	return LM_LAUNCH_ERR_SHAPE;
}

static inline int32_t K3SchedCellsMoe(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status;
	if ( c->state->layer_collective == 0 || a->tp_sharded == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 0u, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK )
		return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u);
	status = K3LayerSharedUpC(a, rows, a->shared_mid_bf16, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u | K3_COLLECTIVE_FINISH);
	if ( status == LM_LAUNCH_OK )
		status = K3LayerMoeSelect(a, rows, packed, main);
	if ( status == LM_LAUNCH_OK && c->state->lazy_acquire != 0 )
		status = c->state->lazy_acquire(c->state->lazy_context, layer, (void *)a, (void *)main);
	if ( status == LM_LAUNCH_OK )
		status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 1u, K3_STREAM_MAIN);
	if ( status != LM_LAUNCH_OK )
		return status;
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
	status = K3LayerSharedDownC(a, rows, a->shared_mid_bf16, c->multiprocessors, main);
	K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u | K3_COLLECTIVE_FINISH);
	if ( status != LM_LAUNCH_OK )
		return status;
	return K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 2u, K3_STREAM_MAIN);
}

static inline int32_t K3SchedLazyMoe(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	int32_t status = K3CtxMoeRoute(c, K3_LANE_A, K3_STREAM_MAIN);
	if ( status == LM_LAUNCH_OK )
		status = c->state->lazy_acquire(c->state->lazy_context, layer, (void *)a, (void *)main);
	if ( status == LM_LAUNCH_OK )
		status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 0u);
	if ( status == LM_LAUNCH_OK && c->state->layer_collective != 0 )
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u);
	if ( status == LM_LAUNCH_OK )
		status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 1u);
	if ( status == LM_LAUNCH_OK && a->tp_sharded != 0u )
	{
		if ( c->state->layer_collective == 0 )
			status = LM_LAUNCH_ERR_SHAPE;
		else
		{
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
			status = K3LayerMoeWeightedC(a, rows, packed, c->multiprocessors, main, 2u);
		}
	}
	return status;
}

static inline int32_t K3SchedResidentMoe(K3SliceCtx *c, uint32_t layer)
{
	const K3LayerBuffers *a = c->buffers[K3_LANE_A];
	const uint32_t rows = c->rows[K3_LANE_A], packed = c->packed_rows;
	int32_t status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 0u, K3_STREAM_MAIN);
	if ( status == LM_LAUNCH_OK && c->state->layer_collective != 0 )
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 2u);
	if ( status == LM_LAUNCH_OK )
		status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 1u, K3_STREAM_MAIN);
	if ( status == LM_LAUNCH_OK && a->tp_sharded != 0u )
	{
		if ( c->state->layer_collective == 0 )
			status = LM_LAUNCH_ERR_SHAPE;
		else
		{
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, 3u);
			status = K3CtxLatentMoe(c, K3_LANE_A, rows, packed, 2u, K3_STREAM_MAIN);
		}
	}
	return status;
}

static inline int32_t K3SchedMlp(K3SliceCtx *c, uint32_t layer)
{
	const K3LayerBuffers *a = c->buffers[K3_LANE_A];
	if ( !K3_IS_ROUTED(layer) )
		return K3CtxDense(c, K3_LANE_A, K3_STREAM_MAIN);
	if ( K3_EXPERT_CELLS(a) )
		return K3SchedCellsMoe(c, layer);
	if ( c->state->lazy_acquire != 0 )
		return K3SchedLazyMoe(c, layer);
	return K3SchedResidentMoe(c, layer);
}

static inline int32_t K3SchedPairMlaWindows(K3SliceCtx *c, uint32_t layer)
{
	K3LayerBuffers *a = c->buffers[K3_LANE_A], *b = c->buffers[K3_LANE_B];
	const uint32_t rows_a = c->rows[K3_LANE_A], rows_b = c->rows[K3_LANE_B];
	const SparkGpuStream main = K3CtxStream(c, K3_STREAM_MAIN);
	const SparkGpuStream sa = K3CtxStream(c, K3_STREAM_A);
	const SparkGpuStream sb = K3CtxStream(c, K3_STREAM_B);
	const uint32_t windows = K3LayerMlaPasses(a), landing = a->shard_gather_windows > 1u ? 1u : 0u;
	uint32_t window;
	int32_t status = LM_LAUNCH_OK;
	if ( windows < 2u || K3LayerMlaPasses(b) != windows || b->shard_gather_windows != a->shard_gather_windows ||
		b->shard_gather_expanded != a->shard_gather_expanded )
		return LM_LAUNCH_ERR_SHAPE;
	if ( landing != 0u )
	{
		a->shard_gather_window = 1u;
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
		K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
	}
	for ( window = 0u; window < windows && status == LM_LAUNCH_OK; window++ )
	{
		if ( a->shard_gather_expanded != 0u )
			status = K3LayerMlaExpandValues(a, rows_a, window, sa);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaGatherPartialsC(a, rows_a, window, sa);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaShardFold(a, rows_a, window, sa);
		if ( status == LM_LAUNCH_OK )
			status = K3PairFence(c->state, sb, sa);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaGatherPartialsC(b, rows_b, window, sb);
		if ( status == LM_LAUNCH_OK )
			status = K3LayerMlaShardFold(b, rows_b, window, sb);
		if ( status == LM_LAUNCH_OK && window + 1u < windows )
		{
			status = K3PairFence(c->state, sa, main);
			if ( status == LM_LAUNCH_OK )
				status = K3PairFence(c->state, sa, sb);
		}
		if ( status == LM_LAUNCH_OK && landing != 0u && window + 2u < windows )
		{
			status = K3PairFence(c->state, main, sb);
			a->shard_gather_window = window + 2u;
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS);
			K3CtxCollective(c, K3_LANE_A, K3_STREAM_MAIN, layer, K3_COLLECTIVE_MLA_KEYS | K3_COLLECTIVE_FINISH);
		}
	}
	return status;
}

static inline int32_t K3LaunchSliceC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers, uint32_t first_layer, uint32_t layer_count, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows, uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	uint32_t offset, layer;
	int32_t status;
	K3SliceCtxInit(&c, weights, state, buffers, (K3LayerBuffers *)0, rows, 0u, sequences, commit, packed_rows, context, multiprocessors, stream);
	for ( offset = 0u; offset < layer_count; ++offset )
	{
		layer = first_layer + offset;
		if ( layer >= K3_LAYERS )
			return K3SliceFailure(layer, "shape", LM_LAUNCH_ERR_SHAPE);
		K3CtxBind(&c, K3_LANE_A, offset, layer);
		status = K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_MAIN, 1u);
		if ( status != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "pre-attention", status);
		status = K3SchedAttention(&c, layer, K3_IS_BOUNDARY(layer) ? 0u : 1u);
		if ( status != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "attention", status);
		if ( K3_IS_BOUNDARY(layer) && buffers->tp_sharded == 0u )
		{
			status = K3CtxPartialSet(&c, K3_LANE_A, K3_STREAM_MAIN);
			if ( status != LM_LAUNCH_OK )
				return K3SliceFailure(layer, "partial-set", status);
		}
		if ( state->layer_collective != 0 )
		{
			status = K3CtxMlpPrefetchRound(&c, layer);
			if ( status != LM_LAUNCH_OK )
				return K3SliceFailure(layer, "attention-round", status);
		}
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		if ( status != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "mlp-attnres", status);
		status = K3SchedMlp(&c, layer);
		if ( status != LM_LAUNCH_OK )
			return K3SliceFailure(layer, !K3_IS_ROUTED(layer) ? "dense" : state->lazy_acquire != 0 ? "routed-lazy" : "routed", status);
		if ( state->layer_collective != 0 )
		{
			status = K3CtxAttentionPrefetchRound(&c, offset, layer, layer_count);
			if ( status != LM_LAUNCH_OK )
				return K3SliceFailure(layer, "mlp-round", status);
		}
		if ( state->lazy_release != 0 )
			state->lazy_release(state->lazy_context, layer);
		status = K3CtxTap(&c, K3_LANE_A, layer, 0u, K3_STREAM_MAIN);
		if ( status != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "tap", status);
	}
	if ( first_layer + layer_count == K3_LAYERS )
		return K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_MAIN);
	return K3CtxCopyRows(&c, K3_LANE_A, K3_STREAM_MAIN);
}

static inline int32_t K3LaunchSlicePairC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *a, K3LayerBuffers *b, uint32_t first_layer, uint32_t layer_count, uint32_t rows_a, uint32_t rows_b, uint32_t commit, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	const uint32_t row_shard = first_layer == 0u && layer_count == K3_LAYERS && a->attnres_score_f32 != 0 && b->attnres_score_f32 != 0 ? K3_COLLECTIVE_ROWS : 0u;
	const uint32_t total = rows_a + rows_b;
	uint32_t offset, layer = first_layer;
	int32_t status = LM_LAUNCH_OK;
	K3SliceCtxInit(&c, weights, state, a, b, rows_a, rows_b, 1u, commit, 0u, 0u, multiprocessors, stream);
	c.streams[K3_STREAM_A] = (SparkGpuStream)(uintptr_t)state->pair_stream_a;
	c.streams[K3_STREAM_B] = (SparkGpuStream)(uintptr_t)state->pair_stream_b;
	const SparkGpuStream main = stream, sa = c.streams[K3_STREAM_A], sb = c.streams[K3_STREAM_B];
	if ( K3PairReady(state, a, b, rows_a, rows_b) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
#define K3_PAIR_DO(call) do { if ( status == LM_LAUNCH_OK ) status = (call); } while ( 0 )
	K3_PAIR_DO(K3PairFence(state, sa, main));
	K3_PAIR_DO(K3PairFence(state, sb, main));
	for ( offset = 0u; offset < layer_count && status == LM_LAUNCH_OK; ++offset )
	{
		layer = first_layer + offset;
		if ( layer >= K3_LAYERS )
			return K3SliceFailure(layer, "shape", LM_LAUNCH_ERR_SHAPE);
		K3CtxBind(&c, K3_LANE_A, offset, layer);
		K3CtxBind(&c, K3_LANE_B, offset, layer);
		K3_PAIR_DO(K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_A, row_shard == 0u ? 1u : 0u));
		if ( K3_IS_KDA(layer) )
			K3_PAIR_DO(K3CtxKda(&c, K3_LANE_A, 1u, 0u, K3_STREAM_A));
		else
			K3_PAIR_DO(K3CtxMlaQuery(&c, K3_LANE_A, K3_STREAM_A));
		K3_PAIR_DO(K3PairFence(state, sb, sa));
		if ( K3_IS_KDA(layer) )
		{
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
			K3_PAIR_DO(K3CtxPreAttention(&c, K3_LANE_B, layer, K3_STREAM_B, row_shard == 0u ? 1u : 0u));
			K3_PAIR_DO(K3CtxKda(&c, K3_LANE_B, 1u, 0u, K3_STREAM_B));
		}
		else
		{
			K3_PAIR_DO(K3CtxPreAttention(&c, K3_LANE_B, layer, K3_STREAM_B, row_shard == 0u ? 1u : 0u));
			K3_PAIR_DO(K3CtxMlaQuery(&c, K3_LANE_B, K3_STREAM_B));
			K3_PAIR_DO(K3LayerMlaGatherPackC(a, rows_a, sb));
			a->shard_gather_window = 0u;
			if ( a->shard_gather_windows != 0u )
			{
				if ( a->shard_gather_prefetched != 0u )
					K3_PAIR_DO(K3PairFence(state, main, sb));
				else
					K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sb, (SparkGpuStream)0, layer, K3_COLLECTIVE_MLA_KEYS, 1u));
			}
			a->shard_gather_prefetched = 0u;
			K3_PAIR_DO(K3LayerMlaGate(a, rows_a, multiprocessors, sa));
			if ( a->shard_gather_windows != 0u )
				K3_PAIR_DO(K3PairFence(state, sa, main));
			K3_PAIR_DO(K3LayerMlaGate(b, rows_b, multiprocessors, sb));
			if ( K3LayerMlaPasses(a) <= 1u )
			{
				if ( a->shard_gather_windows != 0u )
					K3_PAIR_DO(K3PairFence(state, sb, main));
				if ( a->shard_gather_expanded != 0u )
				{
					if ( a->shard_gather_windows == 0u )
						K3_PAIR_DO(K3PairFence(state, sa, sb));
					K3_PAIR_DO(K3LayerMlaExpandValues(a, rows_a, 0u, sa));
				}
				K3_PAIR_DO(K3LayerMlaGatherPartialsC(a, rows_a, 0u, sa));
				K3_PAIR_DO(K3LayerMlaGatherMerge(a, rows_a, sa));
				K3_PAIR_DO(K3LayerMlaOutputC(a, rows_a, (uint16_t *)0, 1u, multiprocessors, sa));
				K3_PAIR_DO(K3PairFence(state, sb, sa));
				K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
				K3_PAIR_DO(K3LayerMlaGatherPartialsC(b, rows_b, 0u, sb));
				K3_PAIR_DO(K3LayerMlaGatherMerge(b, rows_b, sb));
				K3_PAIR_DO(K3LayerMlaOutputC(b, rows_b, (uint16_t *)0, 1u, multiprocessors, sb));
			}
			else
			{
				K3_PAIR_DO(K3SchedPairMlaWindows(&c, layer));
				K3_PAIR_DO(K3LayerMlaShardFinish(a, rows_a, sa));
				K3_PAIR_DO(K3LayerMlaOutputC(a, rows_a, (uint16_t *)0, 1u, multiprocessors, sa));
				K3_PAIR_DO(K3PairFence(state, sb, sa));
				K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, row_shard, 0u));
				K3_PAIR_DO(K3LayerMlaShardFinish(b, rows_b, sb));
				K3_PAIR_DO(K3LayerMlaOutputC(b, rows_b, (uint16_t *)0, 1u, multiprocessors, sb));
			}
		}
		K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, sb, layer, row_shard, 0u));
		if ( status != LM_LAUNCH_OK )
			return K3SliceFailure(layer, "pair-attention", status);
		K3CtxSetNextAttnRes(&c, K3_LANE_A, offset, layer_count);
		K3CtxSetNextAttnRes(&c, K3_LANE_B, offset, layer_count);
		if ( row_shard == 0u )
			K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_A));
		if ( !K3_IS_ROUTED(layer) )
		{
			K3_PAIR_DO(K3CtxDense(&c, K3_LANE_A, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, 1u | row_shard, 0u));
			if ( row_shard == 0u )
				K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_B, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_B));
			K3_PAIR_DO(K3CtxDense(&c, K3_LANE_B, K3_STREAM_B));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, sb, layer, 1u | row_shard, 0u));
			if ( status != LM_LAUNCH_OK )
				return K3SliceFailure(layer, "pair-dense", status);
		}
		else
		{
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_A, rows_a, rows_a * K3_TOP_K, 0u, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, (SparkGpuStream)0, layer, 2u, 1u));
			K3_PAIR_DO(K3LayerSharedUpC(a, rows_a, a->shared_mid_bf16, multiprocessors, sa));
			K3_PAIR_DO(K3PairFence(state, sa, main));
			if ( row_shard == 0u )
				K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_B, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_B));
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_B, rows_b, rows_b * K3_TOP_K, 0u, K3_STREAM_B));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, (SparkGpuStream)0, layer, 2u, 1u));
			K3_PAIR_DO(K3LayerSharedUpC(b, rows_b, b->shared_mid_bf16, multiprocessors, sb));
			K3_PAIR_DO(K3PairFence(state, sa, main));
			K3_PAIR_DO(K3PairFence(state, sa, sb));
			if ( status == LM_LAUNCH_OK && offset + 1u < layer_count && K3_IS_MLA(layer + 1u) && a->shard_gather != 0u &&
				a->shard_gather_windows > 1u && a->shard_gather_history != 0u )
			{
				K3_PAIR_DO(K3LayerMlaPrefetchPackC(a, rows_a, &state->mla_cache[((layer + 1u) / 4u) - state->first_mla_index], 1u, sb));
				a->shard_gather_window = 0u;
				K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sb, (SparkGpuStream)0, layer + 1u, K3_COLLECTIVE_MLA_KEYS, 1u));
				if ( status == LM_LAUNCH_OK )
					a->shard_gather_prefetched = 1u;
			}
			K3_PAIR_DO(K3LayerMoeSelect(a, total, total * K3_TOP_K, sa));
			if ( status == LM_LAUNCH_OK && state->lazy_acquire != 0 )
				status = state->lazy_acquire(state->lazy_context, layer, (void *)a, (void *)sa);
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_A, total, total * K3_TOP_K, 1u, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, 3u, 1u));
			K3_PAIR_DO(K3LayerSharedDownC(b, rows_b, b->shared_mid_bf16, multiprocessors, sb));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sa, sb, layer, 3u, 1u));
			K3_PAIR_DO(K3LayerSharedDownC(a, rows_a, a->shared_mid_bf16, multiprocessors, sa));
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_A, rows_a, rows_a * K3_TOP_K, 2u, K3_STREAM_A));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_A), main, sa, sa, layer, 1u | row_shard, 0u));
			K3_PAIR_DO(K3CtxLatentMoe(&c, K3_LANE_B, rows_b, rows_b * K3_TOP_K, 2u, K3_STREAM_B));
			K3_PAIR_DO(K3PairRound(state, K3CtxCollectiveLane(&c, K3_LANE_B), main, sb, sb, layer, 1u | row_shard, 0u));
			if ( status != LM_LAUNCH_OK )
				return K3SliceFailure(layer, "pair-routed", status);
		}
		if ( state->lazy_release != 0 )
			state->lazy_release(state->lazy_context, layer);
		if ( row_shard == 0u )
		{
			K3_PAIR_DO(K3CtxTap(&c, K3_LANE_A, layer, 0u, K3_STREAM_A));
			K3_PAIR_DO(K3CtxTap(&c, K3_LANE_B, layer, rows_a, K3_STREAM_B));
		}
	}
	if ( status != LM_LAUNCH_OK )
		return K3SliceFailure(layer, "pair", status);
	if ( first_layer + layer_count == K3_LAYERS )
	{
		if ( row_shard == 0u )
		{
			K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_A));
			K3_PAIR_DO(K3CtxAttnRes(&c, K3_LANE_B, K3_ATTNRES_OUT, K3_OUT_SOURCES, K3_STREAM_B));
		}
	}
	else
	{
		K3_PAIR_DO(K3CtxCopyRows(&c, K3_LANE_A, K3_STREAM_A));
		K3_PAIR_DO(K3CtxCopyRows(&c, K3_LANE_B, K3_STREAM_B));
	}
	K3_PAIR_DO(K3PairFence(state, main, sa));
	K3_PAIR_DO(K3PairFence(state, main, sb));
#undef K3_PAIR_DO
	return status;
}

static inline int32_t K3LaunchSliceHalfC(const K3LayerWeights *weights, const K3SliceState *state,
	K3LayerBuffers *buffers, uint32_t layer, uint32_t phase, uint32_t rows,
	uint32_t sequences, uint32_t commit, uint32_t packed_rows, uint32_t context,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	K3SliceCtx c;
	int32_t status;
	K3SliceCtxInit(&c, weights, state, buffers, (K3LayerBuffers *)0, rows, 0u, sequences, commit, packed_rows, context, multiprocessors, stream);
	if ( phase == 0u )
	{
		K3CtxBind(&c, K3_LANE_A, 0u, layer);
		status = K3CtxPreAttention(&c, K3_LANE_A, layer, K3_STREAM_MAIN, 1u);
		if ( status == LM_LAUNCH_OK )
			status = K3SchedAttention(&c, layer, K3_IS_BOUNDARY(layer) ? 0u : 1u);
		if ( status != LM_LAUNCH_OK )
			return status;
		if ( K3_IS_BOUNDARY(layer) && buffers->tp_sharded == 0u )
			return K3CtxPartialSet(&c, K3_LANE_A, K3_STREAM_MAIN);
		return LM_LAUNCH_OK;
	}
	if ( !K3_IS_ROUTED(layer) )
	{
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		return status == LM_LAUNCH_OK ? K3CtxDense(&c, K3_LANE_A, K3_STREAM_MAIN) : status;
	}
	if ( phase == 1u )
	{
		status = K3CtxAttnRes(&c, K3_LANE_A, K3_ATTNRES_MLP, K3_MLP_SOURCES(layer), K3_STREAM_MAIN);
		return status == LM_LAUNCH_OK ? K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, 0u, K3_STREAM_MAIN) : status;
	}
	if ( phase == 2u )
		return K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, 1u, K3_STREAM_MAIN);
	return K3CtxLatentMoe(&c, K3_LANE_A, rows, packed_rows, 2u, K3_STREAM_MAIN);
}

static inline int32_t K3FoldAcceptedC(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers, uint32_t first_layer, uint32_t layer_count, uint32_t sequences, const uint32_t *verify_row_begin, const uint32_t *verify_row_indices, const uint32_t *accepted, uint32_t slab_rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	uint32_t layer;
	(void)multiprocessors;
	if ( weights == 0 || state == 0 || buffers == 0
		|| verify_row_begin == 0 || accepted == 0
		|| first_layer > K3_LAYERS || layer_count > K3_LAYERS - first_layer
		|| sequences == 0u || sequences > state->sequences
		|| state->verify_rows == 0u || state->replay_active == 0u
		|| state->replay_conv_q == 0 || state->replay_conv_k == 0
		|| state->replay_conv_v == 0 || state->replay_retention == 0
		|| state->replay_write_gate == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( slab_rows == 0u || slab_rows > state->verify_rows )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( state->kda_state_bf16 != 0u )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	for ( layer = first_layer; layer < first_layer + layer_count; ++layer )
	{
		if ( !K3_IS_KDA(layer) )
			continue;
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
			{ buffers->query_bf16, buffers->key_bf16, buffers->value_bf16 },
			{ rank_qk, rank_qk, rank_v } };
		if ( LmCausalConvStreamsLaunchC(K3_KDA_CONV_KERNEL, LM_CONV_SWISH, 1u, &conv, buffers->kda_state_index, verify_row_begin, accepted, sequences, 1u, verify_row_indices, slab_rows, stream, (const uint32_t *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( K3Skl2_k3_fold_l2_norm_128(slab_rows, rank_heads, 1u, 0u, 1u, stream,
			buffers->query_bf16, buffers->key_bf16, rank_heads, slab_rows, (float)K3_RMS_EPSILON) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( LmDeltaRuleColumnLaunchC(K3_KDA_VALUE_DIM,
				buffers->kda_state_pool, slot_bytes, buffers->kda_state_index, verify_row_begin, accepted, buffers->query_bf16, buffers->key_bf16, buffers->value_bf16, buffers->replay_retention, buffers->replay_write_gate, buffers->attention_out_bf16, rank_heads, 1u, sequences, 1u, verify_row_indices, stream, (const uint32_t *)0, (const uint32_t *)0, (float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}
