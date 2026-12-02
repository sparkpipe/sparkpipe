#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "model-families/k3/source/streamed.h"
#include "tests/cuda/k3_test_bridge.cuh"
#include "tests/cuda/node_collective_emulation.cuh"
#include "inference/kernels/dtype.cuh"
#include "tests/cuda/legacy_cpp_shims.cuh"

#define KDA_SHARDS 16u
#ifndef KDA_ROWS
#define KDA_ROWS 256u
#endif
#define KDA_RANK_HEADS (K3_KDA_HEADS / KDA_SHARDS)
#define KDA_RANK_QK (KDA_RANK_HEADS * K3_KDA_KEY_DIM)
#define KDA_RANK_V (KDA_RANK_HEADS * K3_KDA_VALUE_DIM)
#define KDA_RANK_QKVB (2u * KDA_RANK_QK + KDA_RANK_V + KDA_RANK_HEADS)

#define KDA_CUDA(call) do { cudaError_t kda_error = (call); if ( kda_error != cudaSuccess ) { printf("FAIL cuda %s: %s\n",#call,cudaGetErrorString(kda_error)); exit(1); } } while (0)

static int kda_failures;

static void KdaCheck(int condition,const char *what)
{
	if ( condition )
		return;
	printf("FAIL %s\n",what);
	kda_failures++;
}

__global__ void KdaFillBf16(uint16_t *data,uint64_t count,uint32_t salt,float scale,float offset)
{
	for (uint64_t index = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; index < count; index += (uint64_t)gridDim.x * blockDim.x)
	{
		uint32_t x = (uint32_t)(index * 2654435761u) ^ (salt * 0x9e3779b9u);
		x ^= x >> 13u; x *= 0x5bd1e995u; x ^= x >> 15u;
		data[index] = LmFloatToBf16(offset + scale * (((float)(x & 0xffffu) - 32768.0f) / 32768.0f));
	}
}

__global__ void KdaFillF32(float *data,uint64_t count,uint32_t salt,float scale,float offset)
{
	for (uint64_t index = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; index < count; index += (uint64_t)gridDim.x * blockDim.x)
	{
		uint32_t x = (uint32_t)(index * 2654435761u) ^ (salt * 0x9e3779b9u);
		x ^= x >> 13u; x *= 0x5bd1e995u; x ^= x >> 15u;
		data[index] = offset + scale * (((float)(x & 0xffffu) - 32768.0f) / 32768.0f);
	}
}

static double KdaHostFloat(uint16_t value)
{
	uint32_t bits = (uint32_t)value << 16u;
	float result;
	memcpy(&result,&bits,4u);
	return result;
}

template<class T>
static T *KdaAlloc(uint64_t count)
{
	T *device;
	KDA_CUDA(cudaMalloc((void **)&device,count * sizeof(T) + 256u));
	KDA_CUDA(cudaMemset(device,0,count * sizeof(T) + 256u));
	return device;
}

static K3StreamedKdaState KdaState(void)
{
	K3StreamedKdaState state;
	state.state_pool = KdaAlloc<uint8_t>(K3_KDA_RANK_STATE_SLOT_BYTES(KDA_RANK_HEADS,0u));
	state.q_window = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL);
	state.k_window = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL);
	state.v_window = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL);
	return state;
}

static void KdaBuffers(K3LayerBuffers *b,uint32_t rank,const uint32_t *state_index,const uint32_t *row_begin,const K3StreamedKdaState *state)
{
	memset(b,0,sizeof(*b));
	b->hidden_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN);
	b->normed_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN);
	b->fused_qkvb_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_QKVB);
	b->query_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_QK);
	b->key_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_QK);
	b->value_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_V);
	b->kda_beta_logit = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_HEADS);
	b->latent_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_KDA_KEY_DIM);
	b->gate_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_V);
	b->decay_logit_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_QK);
	b->kda_retention = KdaAlloc<float>((uint64_t)KDA_ROWS * KDA_RANK_QK);
	b->kda_write_gate_out = KdaAlloc<float>((uint64_t)KDA_ROWS * KDA_RANK_HEADS);
	b->attention_out_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_V);
	b->attnres_partial_bf16 = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN);
	uint32_t *dense_offsets = KdaAlloc<uint32_t>(2u),offsets[2] = {0u,KDA_ROWS};
	KDA_CUDA(cudaMemcpy(dense_offsets,offsets,sizeof(offsets),cudaMemcpyHostToDevice));
	b->dense_row_offset = dense_offsets;
	b->dense_tile_prefix = KdaAlloc<uint32_t>(2u);
	b->kda_state_index = state_index;
	b->sequence_row_begin = row_begin;
	if ( state != 0 )
	{
		b->kda_state_pool = state->state_pool;
		b->kda_q_window = state->q_window;
		b->kda_k_window = state->k_window;
		b->kda_v_window = state->v_window;
	}
	b->tp_sharded = 1u;
	b->tp_rank = rank;
	b->kda_heads_rank = KDA_RANK_HEADS;
	b->kda_qkvb_rows = KDA_RANK_QKVB;
	b->kda_gate_rows = KDA_RANK_V;
	b->kda_decay_up_rows = KDA_RANK_QK;
	b->kda_out_input = KDA_RANK_V;
}

#ifndef KDA_NODES
#define KDA_NODES 4u
#endif
#define KDA_PASSES 2u
#define KDA_NODE_ROWS (KDA_ROWS / (KDA_NODES * KDA_PASSES))
#define KDA_NODE_CHUNKS 2u
#ifndef KDA_TOKENS
#define KDA_TOKENS KDA_ROWS
#endif
#define KDA_PASS_ROWS (KDA_NODES * KDA_NODE_ROWS)
static_assert(KDA_TOKENS > (KDA_PASSES - 1u) * KDA_PASS_ROWS && KDA_TOKENS <= KDA_ROWS, "the last pass carries at least one real token");

struct KdaNode
{
	uint32_t node;
	const K3LayerWeights *shards;
	K3StreamedKdaState states[KDA_SHARDS];
	K3StreamedKdaExchange exchange;
	NodeEmulationNode peer;
	K3StreamedJoin join;
	K3LayerBuffers buffers;
	uint16_t *partial;
	const uint16_t *hidden;
	const uint16_t *residual;
	uint16_t *gathered;
	int32_t status;
	cudaStream_t stream;
};

static NodeEmulationWorld kda_world,kda_alone_world;


static double KdaContributionRms(const uint16_t *want_device,const uint16_t *got_device,const uint16_t *before_device,uint64_t count)
{
	std::vector<uint16_t> want(count),got(count),before(count);
	double squared = 0.0,error = 0.0;
	KDA_CUDA(cudaMemcpy(want.data(),want_device,count * 2u,cudaMemcpyDeviceToHost));
	KDA_CUDA(cudaMemcpy(got.data(),got_device,count * 2u,cudaMemcpyDeviceToHost));
	KDA_CUDA(cudaMemcpy(before.data(),before_device,count * 2u,cudaMemcpyDeviceToHost));
	for (uint64_t index = 0u; index < count; index++)
	{
		const double r = KdaHostFloat(want[index]),c = KdaHostFloat(got[index]),b = KdaHostFloat(before[index]);
		if ( isfinite(r) && isfinite(c) )
		{
			squared += (r - b) * (r - b);
			error += (r - c) * (r - c);
		}
	}
	return sqrt(error / (squared > 0.0 ? squared : 1.0));
}

static void *KdaNodeThread(void *argument)
{
	KdaNode *n = (KdaNode *)argument;
	const uint64_t row_bytes = (uint64_t)K3_HIDDEN * 2u;
	n->status = LM_LAUNCH_OK;
	for (uint32_t pass = 0u; pass < KDA_PASSES && n->status == LM_LAUNCH_OK; pass++)
	{
		const uint64_t first = (uint64_t)pass * KDA_NODES * KDA_NODE_ROWS + (uint64_t)n->node * KDA_NODE_ROWS;
		KDA_CUDA(cudaMemcpyAsync(n->buffers.hidden_bf16,n->hidden + first * K3_HIDDEN,KDA_NODE_ROWS * row_bytes,cudaMemcpyDeviceToDevice,n->stream));
		KDA_CUDA(cudaMemcpyAsync(n->buffers.attnres_partial_bf16,n->residual + first * K3_HIDDEN,KDA_NODE_ROWS * row_bytes,cudaMemcpyDeviceToDevice,n->stream));
		n->exchange.pass_tokens = pass + 1u < KDA_PASSES ? KDA_PASS_ROWS : KDA_TOKENS - (KDA_PASSES - 1u) * KDA_PASS_ROWS;
		n->status = K3StreamedKdaNode<LmMxfp4>(&n->buffers,n->shards,n->states,KDA_SHARDS,&n->exchange,n->partial,&n->join,0u,KDA_NODE_ROWS,48u,n->stream);
		KDA_CUDA(cudaMemcpyAsync(n->gathered + first * K3_HIDDEN,n->buffers.attnres_partial_bf16,KDA_NODE_ROWS * row_bytes,cudaMemcpyDeviceToDevice,n->stream));
		KDA_CUDA(cudaStreamSynchronize(n->stream));
	}
	return 0;
}

static void KdaRunNodes(KdaNode *nodes)
{
	pthread_t threads[KDA_NODES];
	NodeEmulationStart(&kda_world,KDA_NODES);
	for (uint32_t node = 0u; node < KDA_NODES; node++)
		pthread_create(&threads[node],0,KdaNodeThread,&nodes[node]);
	for (uint32_t node = 0u; node < KDA_NODES; node++)
		pthread_join(threads[node],0);
}

static std::vector<uint8_t> KdaSnapshot(const KdaNode *nodes,const uint16_t *gathered)
{
	const uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(KDA_RANK_HEADS,0u),qk = (uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL * 2u,v = (uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL * 2u;
	const uint64_t outputs = (uint64_t)KDA_TOKENS * K3_HIDDEN * 2u,per_state = slot_bytes + 2u * qk + v;
	std::vector<uint8_t> snapshot(outputs + (uint64_t)KDA_NODES * KDA_SHARDS * per_state);
	uint8_t *cursor = snapshot.data() + outputs;
	KDA_CUDA(cudaMemcpy(snapshot.data(),gathered,outputs,cudaMemcpyDeviceToHost));
	for (uint32_t node = 0u; node < KDA_NODES; node++)
		for (uint32_t shard = 0u; shard < KDA_SHARDS; shard++)
		{
			const K3StreamedKdaState *state = &nodes[node].states[shard];
			KDA_CUDA(cudaMemcpy(cursor,state->state_pool,slot_bytes,cudaMemcpyDeviceToHost));
			KDA_CUDA(cudaMemcpy(cursor + slot_bytes,state->q_window,qk,cudaMemcpyDeviceToHost));
			KDA_CUDA(cudaMemcpy(cursor + slot_bytes + qk,state->k_window,qk,cudaMemcpyDeviceToHost));
			KDA_CUDA(cudaMemcpy(cursor + slot_bytes + 2u * qk,state->v_window,v,cudaMemcpyDeviceToHost));
			cursor += per_state;
		}
	return snapshot;
}

static void KdaResetStates(KdaNode *nodes)
{
	const uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(KDA_RANK_HEADS,0u),qk = (uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL * 2u,v = (uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL * 2u;
	for (uint32_t node = 0u; node < KDA_NODES; node++)
		for (uint32_t shard = 0u; shard < KDA_SHARDS; shard++)
		{
			const K3StreamedKdaState *state = &nodes[node].states[shard];
			KDA_CUDA(cudaMemset(state->state_pool,0,slot_bytes));
			KDA_CUDA(cudaMemset(state->q_window,0,qk));
			KDA_CUDA(cudaMemset(state->k_window,0,qk));
			KDA_CUDA(cudaMemset(state->v_window,0,v));
		}
	KDA_CUDA(cudaDeviceSynchronize());
}
static NodeEmulationNode kda_alone = {&kda_alone_world,0u};

int main(void)
{
	const uint64_t slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(KDA_RANK_HEADS,0u);
	const uint64_t tail_elements = (uint64_t)(2u * KDA_RANK_QK + KDA_RANK_V) * K3_KDA_CONV_KERNEL;
	std::vector<K3LayerWeights> shards(KDA_SHARDS);
	std::vector<K3StreamedKdaState> sequential_states(KDA_SHARDS),single_states(KDA_SHARDS);
	static KdaNode nodes[KDA_NODES];
	uint16_t *attn_norm = KdaAlloc<uint16_t>(K3_HIDDEN),*decay_down = KdaAlloc<uint16_t>((uint64_t)K3_KDA_KEY_DIM * K3_HIDDEN);
	uint16_t *hidden = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN),*partial = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN);
	uint16_t *scratch = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN),*gathered = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_HIDDEN);
	float *decay_bias = KdaAlloc<float>((uint64_t)K3_KDA_HEADS * K3_KDA_KEY_DIM),*log_scale = KdaAlloc<float>(K3_KDA_HEADS);
	float *out_norm = KdaAlloc<float>(K3_KDA_VALUE_DIM),*accumulator = KdaAlloc<float>((uint64_t)KDA_ROWS * K3_HIDDEN);
	uint32_t *state_index = KdaAlloc<uint32_t>(1u),*row_begin = KdaAlloc<uint32_t>(2u),*node_begin = KdaAlloc<uint32_t>(KDA_NODE_CHUNKS + 1u);
	uint32_t begin[2] = {0u,KDA_TOKENS},node_rows[KDA_NODE_CHUNKS + 1u] = {0u,KDA_NODE_ROWS / 2u,KDA_NODE_ROWS},chunk_slots_host[KDA_NODE_CHUNKS] = {0u,1u};
	uint32_t *chunk_slots = KdaAlloc<uint32_t>(KDA_NODE_CHUNKS);
	K3LayerBuffers sequential,single;
	K3StreamedKdaExchange single_x;
	K3StreamedJoin single_join;
	cudaStream_t stream;
	KDA_CUDA(cudaMemcpy(row_begin,begin,sizeof(begin),cudaMemcpyHostToDevice));
	KDA_CUDA(cudaMemcpy(node_begin,node_rows,sizeof(node_rows),cudaMemcpyHostToDevice));
	KDA_CUDA(cudaMemcpy(chunk_slots,chunk_slots_host,sizeof(chunk_slots_host),cudaMemcpyHostToDevice));
	KdaFillBf16<<<64,256>>>(attn_norm,K3_HIDDEN,1u,0.1f,1.0f);
	KdaFillBf16<<<512,256>>>(decay_down,(uint64_t)K3_KDA_KEY_DIM * K3_HIDDEN,2u,0.02f,0.0f);
	KdaFillBf16<<<512,256>>>(hidden,(uint64_t)KDA_ROWS * K3_HIDDEN,3u,1.0f,0.0f);
	KdaFillBf16<<<512,256>>>(partial,(uint64_t)KDA_ROWS * K3_HIDDEN,4u,1.0f,0.0f);
	KdaFillF32<<<64,256>>>(decay_bias,(uint64_t)K3_KDA_HEADS * K3_KDA_KEY_DIM,5u,0.5f,-8.0f);
	KdaFillF32<<<8,128>>>(log_scale,K3_KDA_HEADS,6u,0.5f,0.0f);
	KdaFillF32<<<8,128>>>(out_norm,K3_KDA_VALUE_DIM,7u,0.1f,1.0f);
	for (uint32_t shard = 0u; shard < KDA_SHARDS; shard++)
	{
		K3LayerWeights *w = &shards[shard];
		uint16_t *qkvb = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_QKVB * K3_HIDDEN),*decay_up = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_QK * K3_KDA_KEY_DIM);
		uint16_t *gate = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_V * K3_HIDDEN),*out = KdaAlloc<uint16_t>((uint64_t)K3_HIDDEN * KDA_RANK_V);
		float *q_conv = KdaAlloc<float>((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL),*k_conv = KdaAlloc<float>((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL);
		float *v_conv = KdaAlloc<float>((uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL);
		KdaFillBf16<<<512,256>>>(qkvb,(uint64_t)KDA_RANK_QKVB * K3_HIDDEN,10u + shard,0.02f,0.0f);
		KdaFillBf16<<<64,256>>>(decay_up,(uint64_t)KDA_RANK_QK * K3_KDA_KEY_DIM,30u + shard,0.1f,0.0f);
		KdaFillBf16<<<512,256>>>(gate,(uint64_t)KDA_RANK_V * K3_HIDDEN,50u + shard,0.02f,0.0f);
		KdaFillBf16<<<512,256>>>(out,(uint64_t)K3_HIDDEN * KDA_RANK_V,70u + shard,0.05f,0.0f);
		KdaFillF32<<<64,256>>>(q_conv,(uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL,90u + shard,0.5f,0.0f);
		KdaFillF32<<<64,256>>>(k_conv,(uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL,110u + shard,0.5f,0.0f);
		KdaFillF32<<<64,256>>>(v_conv,(uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL,130u + shard,0.5f,0.0f);
		memset(w,0,sizeof(*w));
		w->attn_norm_weight = attn_norm;
		w->kda_qkv_beta_weight = qkvb;
		w->kda_decay_down_weight = decay_down;
		w->kda_decay_up_weight = decay_up;
		w->kda_decay_bias = decay_bias;
		w->kda_head_log_scale = log_scale;
		w->kda_gate_weight = gate;
		w->kda_out_norm_weight = out_norm;
		w->kda_out_weight = out;
		w->kda_q_conv_weight = q_conv;
		w->kda_k_conv_weight = k_conv;
		w->kda_v_conv_weight = v_conv;
		sequential_states[shard] = KdaState();
		single_states[shard] = KdaState();
	}
	for (uint32_t node = 0u; node < KDA_NODES; node++)
	{
		KdaNode *n = &nodes[node];
		K3StreamedKdaExchange *x = &n->exchange;
		n->node = node;
		n->shards = shards.data();
		for (uint32_t shard = 0u; shard < KDA_SHARDS; shard++)
			n->states[shard] = KdaState();
		KdaBuffers(&n->buffers,0u,state_index,node_begin,0);
		n->partial = KdaAlloc<uint16_t>((uint64_t)KDA_NODE_ROWS * K3_HIDDEN);
		n->join.weight = KdaAlloc<uint16_t>((uint64_t)K3_HIDDEN * K3_MLA_HEADS * K3_V_HEAD_DIM);
		n->join.weight_capacity = (uint64_t)K3_HIDDEN * K3_MLA_HEADS * K3_V_HEAD_DIM;
		n->join.activation = KdaAlloc<uint16_t>((uint64_t)(KDA_NODE_ROWS) * K3_MLA_HEADS * K3_V_HEAD_DIM);
		n->join.activation_capacity = (uint64_t)(KDA_NODE_ROWS) * K3_MLA_HEADS * K3_V_HEAD_DIM;
		n->hidden = hidden;
		n->residual = partial;
		n->gathered = gathered;
		memset(x,0,sizeof(*x));
		x->node = node;
		x->nodes = KDA_NODES;
		x->tail_send = KdaAlloc<uint16_t>(tail_elements);
		x->tails = KdaAlloc<uint16_t>((uint64_t)KDA_NODES * tail_elements);
		x->summary_send = KdaAlloc<float>(2u * slot_bytes / 4u);
		x->summaries = KdaAlloc<float>((uint64_t)KDA_NODES * 2u * slot_bytes / 4u);
		n->peer.world = &kda_world;
		n->peer.node = node;
		x->context = &n->peer;
		x->chunks = KDA_NODE_CHUNKS;
		x->chunk_row_begin = node_begin;
		x->chunk_slots = chunk_slots;
		x->ends = KdaAlloc<float>(KDA_NODE_CHUNKS * slot_bytes / 4u);
		x->transforms = KdaAlloc<float>(KDA_NODE_CHUNKS * slot_bytes / 4u);
		x->incoming = KdaAlloc<float>(KDA_NODE_CHUNKS * slot_bytes / 4u);
		x->running = KdaAlloc<float>(2u * slot_bytes / 4u);
		x->q_windows = KdaAlloc<uint16_t>((uint64_t)KDA_NODE_CHUNKS * KDA_RANK_QK * K3_KDA_CONV_KERNEL);
		x->k_windows = KdaAlloc<uint16_t>((uint64_t)KDA_NODE_CHUNKS * KDA_RANK_QK * K3_KDA_CONV_KERNEL);
		x->v_windows = KdaAlloc<uint16_t>((uint64_t)KDA_NODE_CHUNKS * KDA_RANK_V * K3_KDA_CONV_KERNEL);
		x->zeros = KdaAlloc<uint16_t>((uint64_t)KDA_NODE_ROWS * KDA_RANK_V);
		x->scratch = KdaAlloc<uint16_t>((uint64_t)KDA_NODE_ROWS * KDA_RANK_V);
		x->collective = NodeEmulationCollective;
		KDA_CUDA(cudaStreamCreate(&n->stream));
	}
	KDA_CUDA(cudaDeviceSynchronize());
	KDA_CUDA(cudaStreamCreate(&stream));
	KdaBuffers(&sequential,0u,state_index,row_begin,0);
	KDA_CUDA(cudaMemcpy(sequential.hidden_bf16,hidden,(uint64_t)KDA_ROWS * K3_HIDDEN * 2u,cudaMemcpyDeviceToDevice));
	KDA_CUDA(cudaMemcpy(sequential.attnres_partial_bf16,partial,(uint64_t)KDA_ROWS * K3_HIDDEN * 2u,cudaMemcpyDeviceToDevice));
	KdaCheck(K3StreamedKda<LmMxfp4>(&sequential,shards.data(),sequential_states.data(),KDA_SHARDS,scratch,accumulator,0u,KDA_TOKENS,1u,48u,stream) == LM_LAUNCH_OK,
		"the sequential streamed KDA runs");
	KDA_CUDA(cudaStreamSynchronize(stream));
	memset(&single_x,0,sizeof(single_x));
	single_x.node = 0u;
	single_x.nodes = 1u;
	single_x.chunks = 1u;
	single_x.pass_tokens = KDA_TOKENS;
	single_x.chunk_row_begin = row_begin;
	single_x.chunk_slots = state_index;
	single_x.tail_send = KdaAlloc<uint16_t>(tail_elements);
	single_x.tails = KdaAlloc<uint16_t>(tail_elements);
	single_x.summary_send = KdaAlloc<float>(2u * slot_bytes / 4u);
	single_x.summaries = KdaAlloc<float>(2u * slot_bytes / 4u);
	single_x.ends = KdaAlloc<float>(slot_bytes / 4u);
	single_x.transforms = KdaAlloc<float>(slot_bytes / 4u);
	single_x.incoming = KdaAlloc<float>(slot_bytes / 4u);
	single_x.running = KdaAlloc<float>(2u * slot_bytes / 4u);
	single_x.q_windows = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL);
	single_x.k_windows = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL);
	single_x.v_windows = KdaAlloc<uint16_t>((uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL);
	single_x.zeros = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_V);
	single_x.scratch = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * KDA_RANK_V);
	single_x.collective = NodeEmulationCollective;
	single_x.context = &kda_alone;
	single_join.weight = KdaAlloc<uint16_t>((uint64_t)K3_HIDDEN * K3_MLA_HEADS * K3_V_HEAD_DIM);
	single_join.weight_capacity = (uint64_t)K3_HIDDEN * K3_MLA_HEADS * K3_V_HEAD_DIM;
	single_join.activation = KdaAlloc<uint16_t>((uint64_t)KDA_ROWS * K3_MLA_HEADS * K3_V_HEAD_DIM);
	single_join.activation_capacity = (uint64_t)KDA_ROWS * K3_MLA_HEADS * K3_V_HEAD_DIM;
	KdaBuffers(&single,0u,state_index,row_begin,0);
	KDA_CUDA(cudaMemcpy(single.hidden_bf16,hidden,(uint64_t)KDA_ROWS * K3_HIDDEN * 2u,cudaMemcpyDeviceToDevice));
	KDA_CUDA(cudaMemcpy(single.attnres_partial_bf16,partial,(uint64_t)KDA_ROWS * K3_HIDDEN * 2u,cudaMemcpyDeviceToDevice));
	NodeEmulationStart(&kda_alone_world,1u);
	KdaCheck(K3StreamedKdaNode<LmMxfp4>(&single,shards.data(),single_states.data(),KDA_SHARDS,&single_x,scratch,&single_join,0u,KDA_TOKENS,48u,stream) == LM_LAUNCH_OK,
		"the streamed KDA runs all rows as one node of one chunk");
	KDA_CUDA(cudaStreamSynchronize(stream));
	KdaRunNodes(nodes);
	for (uint32_t node = 0u; node < KDA_NODES; node++)
		KdaCheck(nodes[node].status == LM_LAUNCH_OK,"every node runs both passes");
	if ( KDA_TOKENS < KDA_ROWS )
	{
		const std::vector<uint8_t> first = KdaSnapshot(nodes,gathered);
		uint64_t differ = 0u;
		KdaFillBf16<<<512,256>>>(hidden + (uint64_t)KDA_TOKENS * K3_HIDDEN,(uint64_t)(KDA_ROWS - KDA_TOKENS) * K3_HIDDEN,8u,3.0f,0.5f);
		KdaFillBf16<<<512,256>>>(partial + (uint64_t)KDA_TOKENS * K3_HIDDEN,(uint64_t)(KDA_ROWS - KDA_TOKENS) * K3_HIDDEN,9u,2.0f,0.0f);
		KdaResetStates(nodes);
		KdaRunNodes(nodes);
		const std::vector<uint8_t> second = KdaSnapshot(nodes,gathered);
		for (uint64_t index = 0u; index < first.size(); index++)
			differ += first[index] != second[index];
		for (uint32_t node = 0u; node < KDA_NODES; node++)
			KdaCheck(nodes[node].status == LM_LAUNCH_OK,"every node runs both passes again with other padding");
		KdaCheck(differ == 0u,"the padding rows of a ragged last pass change no real output, recurrent state or conv window by a single bit");
		printf("ragged last pass: %u real tokens of %u rows, %llu bytes differ after the padding changes\n",KDA_TOKENS,KDA_ROWS,(unsigned long long)differ);
	}
	{
		std::vector<uint16_t> want((uint64_t)KDA_TOKENS * K3_HIDDEN),got(want.size()),before(want.size());
		std::vector<float> state_want(slot_bytes / 4u),state_got(state_want.size());
		std::vector<uint16_t> window_want((uint64_t)KDA_RANK_V * K3_KDA_CONV_KERNEL),window_got(window_want.size());
		std::vector<uint16_t> qk_want((uint64_t)KDA_RANK_QK * K3_KDA_CONV_KERNEL),qk_got(qk_want.size());
		double squared = 0.0,error = 0.0,state_squared = 0.0,state_error = 0.0,worst = 0.0;
		uint64_t nonfinite = 0u,window_mismatches = 0u;
		KDA_CUDA(cudaMemcpy(want.data(),sequential.attnres_partial_bf16,want.size() * 2u,cudaMemcpyDeviceToHost));
		KDA_CUDA(cudaMemcpy(got.data(),gathered,got.size() * 2u,cudaMemcpyDeviceToHost));
		KDA_CUDA(cudaMemcpy(before.data(),partial,before.size() * 2u,cudaMemcpyDeviceToHost));
		for (uint64_t index = 0u; index < want.size(); index++)
		{
			const double r = KdaHostFloat(want[index]),c = KdaHostFloat(got[index]),b = KdaHostFloat(before[index]);
			if ( !isfinite(r) || !isfinite(c) )
			{
				nonfinite++;
				continue;
			}
			squared += (r - b) * (r - b);
			error += (r - c) * (r - c);
			worst = fmax(worst,fabs(r - c));
		}
		for (uint32_t node = 0u; node < KDA_NODES; node++)
			for (uint32_t shard = 0u; shard < KDA_SHARDS; shard++)
			{
				KDA_CUDA(cudaMemcpy(state_want.data(),sequential_states[shard].state_pool,slot_bytes,cudaMemcpyDeviceToHost));
				KDA_CUDA(cudaMemcpy(state_got.data(),nodes[node].states[shard].state_pool,slot_bytes,cudaMemcpyDeviceToHost));
				for (uint64_t index = 0u; index < state_want.size(); index++)
				{
					if ( !isfinite(state_got[index]) )
						nonfinite++;
					state_squared += (double)state_want[index] * state_want[index];
					state_error += ((double)state_want[index] - state_got[index]) * ((double)state_want[index] - state_got[index]);
				}
				KDA_CUDA(cudaMemcpy(window_want.data(),sequential_states[shard].v_window,window_want.size() * 2u,cudaMemcpyDeviceToHost));
				KDA_CUDA(cudaMemcpy(window_got.data(),nodes[node].states[shard].v_window,window_got.size() * 2u,cudaMemcpyDeviceToHost));
				for (uint64_t index = 0u; index < window_want.size(); index++)
					window_mismatches += window_want[index] != window_got[index];
				KDA_CUDA(cudaMemcpy(qk_want.data(),sequential_states[shard].q_window,qk_want.size() * 2u,cudaMemcpyDeviceToHost));
				KDA_CUDA(cudaMemcpy(qk_got.data(),nodes[node].states[shard].q_window,qk_got.size() * 2u,cudaMemcpyDeviceToHost));
				for (uint64_t index = 0u; index < qk_want.size(); index++)
					window_mismatches += qk_want[index] != qk_got[index];
				KDA_CUDA(cudaMemcpy(qk_want.data(),sequential_states[shard].k_window,qk_want.size() * 2u,cudaMemcpyDeviceToHost));
				KDA_CUDA(cudaMemcpy(qk_got.data(),nodes[node].states[shard].k_window,qk_got.size() * 2u,cudaMemcpyDeviceToHost));
				for (uint64_t index = 0u; index < qk_want.size(); index++)
					window_mismatches += qk_want[index] != qk_got[index];
			}
		const double output_rms = sqrt(error / (squared > 0.0 ? squared : 1.0)),state_rms = sqrt(state_error / (state_squared > 0.0 ? state_squared : 1.0));
		KdaCheck(nonfinite == 0u,"every output and state element is finite");
		KdaCheck(squared > 0.0 && state_squared > 0.0,"the layer changes the residual and the recurrent state");
		const double node_rms = KdaContributionRms(single.attnres_partial_bf16,gathered,partial,(uint64_t)KDA_TOKENS * K3_HIDDEN);
		KdaCheck(node_rms <= 0.002,"four nodes of two chunks over two passes, exchanging conv tails and chunk transforms per shard, match the same layer run as one node of one chunk within 0.2% of the attention contribution");
		KdaCheck(output_rms <= 0.005,"the nodes match the TP16-equivalent sequential layer (sixteen bf16-rounded output partials instead of one joined projection) within 0.5%");
		KdaCheck(state_rms <= 1e-4,"every node's replicated end state matches the sequential end state within 1e-4 relative RMS");
		KdaCheck(window_mismatches == 0u,"every node carries the sequential q, k and v conv windows, ending at the last real token");
		printf("%s KDA on %u nodes x %u passes, %u real tokens, vs one node: relative RMS %.3g; vs TP16-equivalent sequential: %.3g (worst %.4g), end state relative RMS %.3g, window mismatches %llu, nonfinite %llu\n",
			kda_failures == 0 ? "PASS" : "FAIL",KDA_NODES,KDA_PASSES,KDA_TOKENS,node_rms,output_rms,worst,state_rms,(unsigned long long)window_mismatches,(unsigned long long)nonfinite);
	}
	return kda_failures != 0;
}
