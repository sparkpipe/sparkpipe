#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_k3_bind.h"
#include "inference/runner/pass_prefill.h"
#include "model-families/k3/source/streamed.h"
#include "k3_weight_binds.h"
#include "sparkpipe/spark_gpu.h"

#define K3_STREAMED_SHARDS LM_PASS_RANKS
#define K3_STREAMED_HEADS (K3_MLA_HEADS / K3_STREAMED_SHARDS)
#define K3_STREAMED_ROW_ALIGN 128u
#define K3_STREAMED_CHUNKS 8u
#define K3_STREAMED_KEY_BLOCK 262144u
#define K3_STREAMED_INDEX_CHUNK_ROWS 128u
#define K3_STREAMED_SPARSE_ROWS 1024u

K3_STATIC_ASSERT(K3_STREAMED_ROW_ALIGN % K3_STREAMED_CHUNKS == 0u, "every node row of a pass belongs to one of the recurrent chunks");
K3_STATIC_ASSERT(K3_STREAMED_SHARDS <= LM_CELL_MMA_MAX_SEGMENTS, "one expert down projection can take every shard's weights");
K3_STATIC_ASSERT(K3_LAYERS <= LM_PASS_MAX_LAYERS, "the pass engine holds every layer");

typedef struct K3Streamed
{
	LmPass pass;
	SparkK3Dispatch *dispatch;
	const SparkK3ModuleState *module;
	uint32_t moe_members;
	uint64_t key_capacity;
	const SparkK3BoundLayer *bound[K3_LAYERS];
	K3LayerWeights shards[K3_STREAMED_SHARDS];
	K3LayerBuffers b;
	K3StreamedJoin join;
	uint16_t *partial;
	float *hidden_accumulator;
	float *latent_accumulator;
	K3StreamedKdaExchange kda;
	K3StreamedKdaState states[K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS];
	K3StreamedMlaExchange mla;
	uint32_t *older_context_device;
	uint32_t *store_sequence_device;
	uint32_t *index_context_device;
	uint32_t *key_pages;
	uint8_t *mla_keys;
	uint8_t *index_keys;
	uint8_t *index_fp8;
	float *index_scores;
	uint32_t index_codec_fp8;
} K3Streamed;

static inline void K3StreamedDestroy(K3Streamed *s)
{
	if ( s == 0 )
		return;
	SparkGpuFree(s->mla_keys);
	SparkGpuFree(s->key_pages);
	SparkGpuFree(s->index_keys);
	SparkGpuFree(s->index_fp8);
	SparkGpuFree(s->index_scores);
	LmPassDestroy(&s->pass);
	free(s);
}

static inline SparkStatus K3StreamedBuffers(K3Streamed *s)
{
	LmPass *p = &s->pass;
	const SparkK3ScratchWidths *w = &s->dispatch->widths;
	const K3LayerBuffers *own = s->dispatch->buffers_host;
	const uint64_t rows = p->node_rows, pass = (uint64_t)K3_STREAMED_SHARDS * rows;
	const uint64_t heads = own->kda_heads_rank, slot_floats = heads * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM;
	const uint64_t tail = (2u * heads * K3_KDA_KEY_DIM + heads * K3_KDA_VALUE_DIM) * K3_KDA_CONV_KERNEL;
	const uint64_t join_columns = K3_MLA_HEADS * K3_V_HEAD_DIM > K3_STREAMED_SHARDS * heads * K3_KDA_VALUE_DIM ? K3_MLA_HEADS * K3_V_HEAD_DIM : K3_STREAMED_SHARDS * heads * K3_KDA_VALUE_DIM;
	K3LayerBuffers *b = &s->b;
	uint32_t *chunk_host, chunk;
	uint8_t *state_memory;
	uint16_t *window_memory;
	memset(b, 0, sizeof(*b));
	b->kda_qkvb_rows = own->kda_qkvb_rows;
	b->kda_gate_rows = own->kda_gate_rows;
	b->kda_decay_up_rows = own->kda_decay_up_rows;
	b->kda_out_input = own->kda_out_input;
	b->mla_q_up_rows = own->mla_q_up_rows;
	b->mla_kv_b_value_rows = own->mla_kv_b_value_rows;
	b->mla_gate_rows = own->mla_gate_rows;
	b->mla_out_input = own->mla_out_input;
	b->routed_down_rows = own->routed_down_rows;
	b->routed_up_input = own->routed_up_input;
	b->expert_w1_output = own->expert_w1_output;
	b->expert_w2_input = own->expert_w2_input;
	b->shared_w1_rows = own->shared_w1_rows;
	b->shared_w2_input = own->shared_w2_input;
	b->dense_gate_up_rows = own->dense_gate_up_rows;
	b->dense_down_input = own->dense_down_input;
	b->kda_heads_rank = own->kda_heads_rank;
	b->mla_heads_rank = own->mla_heads_rank;
	b->tp_sharded = 1u;
	b->kv_shard.degree = 1u;
	b->kv_shard.rank = 0u;
	b->kv_shard.grain = 1u;
	b->cache_shard.pages = s->dispatch->mla_cache[0];
	b->cache_shard.shard = b->kv_shard;
	b->hidden_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * K3_HIDDEN);
	b->normed_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * K3_HIDDEN);
	b->fused_qkvb_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->qkvb);
	b->query_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->query);
	b->key_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->key);
	b->value_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->value);
	b->gate_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->gate);
	b->decay_logit_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->decay);
	b->latent_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->latent);
	b->kv_slot_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * K3_MLA_KV_A_DIM);
	b->attention_out_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->attention_out);
	b->shared_out_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * K3_HIDDEN);
	b->attnres_bank_bf16 = LM_PASS_ALLOC(p, uint16_t, (uint64_t)K3_ATTNRES_MAX_SOURCES * rows * K3_HIDDEN);
	b->attnres_partial_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * K3_HIDDEN);
	b->kda_beta_logit = LM_PASS_ALLOC(p, uint16_t, rows * K3_KDA_HEADS);
	b->kda_write_gate_out = LM_PASS_ALLOC(p, float, rows * K3_KDA_HEADS);
	b->gate_up_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->gate_up);
	b->intermediate_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * (w->intermediate > (uint64_t)K3_TOP_K * s->moe_members * own->expert_w2_input
		? w->intermediate : (uint64_t)K3_TOP_K * s->moe_members * own->expert_w2_input));
	b->kda_retention = LM_PASS_ALLOC(p, float, rows * w->retention);
	b->router_logits = LM_PASS_ALLOC(p, float, rows * K3_EXPERTS);
	b->attnres_score_f32 = LM_PASS_ALLOC(p, float, rows * K3_ATTNRES_MAX_SOURCES);
	b->latent_full_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * K3_ROUTED_EXPERT_HIDDEN);
	b->shared_mid_bf16 = LM_PASS_ALLOC(p, uint16_t, rows * w->shared_mid);
	b->route_expert = LM_PASS_ALLOC(p, uint32_t, rows * K3_TOP_K);
	b->route_packed_row = LM_PASS_ALLOC(p, uint32_t, rows * K3_TOP_K);
	b->route_source_token = LM_PASS_ALLOC(p, uint32_t, rows * K3_TOP_K);
	b->route_weight = LM_PASS_ALLOC(p, float, rows * K3_TOP_K);
	b->group_row_offset = LM_PASS_ALLOC(p, uint32_t, K3_EXPERTS + 1u);
	b->group_tile_prefix_w1 = LM_PASS_ALLOC(p, uint32_t, K3_EXPERTS + 1u);
	b->group_tile_prefix_w2 = LM_PASS_ALLOC(p, uint32_t, K3_EXPERTS + 1u);
	b->dense_row_offset = LM_PASS_ALLOC(p, uint32_t, 2u);
	b->dense_tile_prefix = LM_PASS_ALLOC(p, uint32_t, 2u);
	b->sequence_of_row = LM_PASS_ALLOC(p, uint32_t, rows);
	b->positions = p->positions;
	b->context_length = LM_PASS_ALLOC(p, uint32_t, 1u);
	s->partial = LM_PASS_ALLOC(p, uint16_t, rows * K3_HIDDEN);
	s->hidden_accumulator = LM_PASS_ALLOC(p, float, rows * K3_HIDDEN);
	s->latent_accumulator = LM_PASS_ALLOC(p, float, rows * K3_ROUTED_EXPERT_HIDDEN);
	s->join.weight_capacity = (uint64_t)K3_HIDDEN * (join_columns > K3_ROUTED_EXPERT_HIDDEN ? join_columns : K3_ROUTED_EXPERT_HIDDEN);
	s->join.activation_capacity = rows * join_columns;
	s->join.weight = LM_PASS_ALLOC(p, uint16_t, s->join.weight_capacity);
	s->join.activation = LM_PASS_ALLOC(p, uint16_t, s->join.activation_capacity);
	memset(&s->kda, 0, sizeof(s->kda));
	s->kda.node = p->rank;
	s->kda.nodes = K3_STREAMED_SHARDS;
	s->kda.chunks = K3_STREAMED_CHUNKS;
	s->kda.chunk_row_begin = LM_PASS_ALLOC(p, uint32_t, K3_STREAMED_CHUNKS + 1u);
	s->kda.chunk_slots = LM_PASS_ALLOC(p, uint32_t, K3_STREAMED_CHUNKS);
	s->kda.tail_send = LM_PASS_ALLOC(p, uint16_t, tail);
	s->kda.tails = LM_PASS_ALLOC(p, uint16_t, (uint64_t)K3_STREAMED_SHARDS * tail);
	{
		const uint64_t summary_floats = 2u * slot_floats;
		s->kda.summary_send = LM_PASS_ALLOC(p, float, summary_floats);
		s->kda.summaries = LM_PASS_ALLOC(p, float, (uint64_t)K3_STREAMED_SHARDS * summary_floats);
	}
	s->kda.ends = LM_PASS_ALLOC(p, float, K3_STREAMED_CHUNKS * slot_floats);
	s->kda.transforms = LM_PASS_ALLOC(p, float, K3_STREAMED_CHUNKS * slot_floats);
	s->kda.incoming = LM_PASS_ALLOC(p, float, K3_STREAMED_CHUNKS * slot_floats);
	{
		const uint64_t running_floats = 2u * slot_floats;
		s->kda.running = LM_PASS_ALLOC(p, float, running_floats);
	}
	s->kda.q_windows = LM_PASS_ALLOC(p, uint16_t, K3_STREAMED_CHUNKS * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	s->kda.k_windows = LM_PASS_ALLOC(p, uint16_t, K3_STREAMED_CHUNKS * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	s->kda.v_windows = LM_PASS_ALLOC(p, uint16_t, K3_STREAMED_CHUNKS * heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL);
	s->kda.zeros = LM_PASS_ALLOC(p, uint16_t, rows * heads * K3_KDA_VALUE_DIM);
	s->kda.scratch = LM_PASS_ALLOC(p, uint16_t, rows * heads * K3_KDA_VALUE_DIM);
	s->kda.collective = LmPassRound;
	s->kda.context = &p->round;
	state_memory = LM_PASS_ALLOC(p, uint8_t, (uint64_t)K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS * slot_floats * sizeof(float));
	window_memory = LM_PASS_ALLOC(p, uint16_t, (uint64_t)K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS * (2u * heads * K3_KDA_KEY_DIM + heads * K3_KDA_VALUE_DIM) * K3_KDA_CONV_KERNEL);
	memset(&s->mla, 0, sizeof(s->mla));
	s->mla.index_fp8 = s->index_codec_fp8;
	s->mla.node = p->rank;
	s->mla.nodes = K3_STREAMED_SHARDS;
	s->mla.q_latents = LM_PASS_ALLOC(p, uint16_t, pass * K3_Q_LORA_RANK);
	s->mla.query = LM_PASS_ALLOC(p, uint16_t, pass * K3_STREAMED_HEADS * K3_MHA_QK);
	s->mla.partials = LM_PASS_ALLOC(p, float, pass * LmGqaShardRecordFloats(K3_STREAMED_HEADS, K3_V_HEAD_DIM, 1u));
	s->mla.running = LM_PASS_ALLOC(p, float, pass * LmGqaShardRecordFloats(K3_STREAMED_HEADS, K3_V_HEAD_DIM, 1u));
	s->mla.merged = LM_PASS_ALLOC(p, uint16_t, pass * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	s->mla.value_send = LM_PASS_ALLOC(p, uint16_t, pass * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	s->mla.values = LM_PASS_ALLOC(p, uint16_t, pass * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	s->mla.help_values = LM_PASS_ALLOC(p, uint16_t, pass / 4u * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	s->mla.help_capacity = pass / 4u;
	s->mla.pass_positions = p->pass_positions;
	s->mla.pass_sequence_of_row = LM_PASS_ALLOC(p, uint32_t, pass);
	s->mla.pass_row_offset = LM_PASS_ALLOC(p, uint32_t, 2u);
	s->mla.pass_tile_prefix = LM_PASS_ALLOC(p, uint32_t, 2u);
	s->mla.key_offset = LM_PASS_ALLOC(p, uint32_t, s->dispatch->sequences);
	s->mla.key_context = LM_PASS_ALLOC(p, uint32_t, 1u);
	s->mla.store_sequence_of_row = s->store_sequence_device = LM_PASS_ALLOC(p, uint32_t, pass);
	s->mla.older_sequence = LM_PASS_ALLOC(p, uint32_t, 1u);
	s->mla.older_offset = s->mla.key_offset;
	s->mla.older_context = s->older_context_device = LM_PASS_ALLOC(p, uint32_t, s->dispatch->sequences);
	s->mla.collective = LmPassRound;
	s->mla.context = &p->round;
	if ( s->dispatch->indexed != 0u )
	{
		const uint64_t chunk = rows < K3_STREAMED_INDEX_CHUNK_ROWS ? rows : K3_STREAMED_INDEX_CHUNK_ROWS;
		const uint64_t words = LmIndexSelectBitmapWords(K3_MAX_CONTEXT);
		s->mla.index_local = LM_PASS_ALLOC(p, uint16_t, rows * K3_INDEX_DIM);
		s->mla.index_heads_local = LM_PASS_ALLOC(p, uint16_t, rows * K3_INDEX_HEADS);
		s->mla.index_heads = LM_PASS_ALLOC(p, uint16_t, pass * K3_INDEX_HEADS);
		s->mla.index_query = LM_PASS_ALLOC(p, uint16_t, chunk * K3_INDEX_QUERY);
		if ( s->mla.index_fp8 != 0u )
		{
			s->mla.index_query_fp8 = LM_PASS_ALLOC(p, uint8_t, chunk * K3_INDEX_QUERY);
			s->mla.index_weights = LM_PASS_ALLOC(p, float, chunk * K3_INDEX_HEADS);
		}
		s->mla.index_send = LM_PASS_ALLOC(p, K3IndexCandidate, chunk * K3_INDEX_TOPK);
		{
			const uint64_t bitmap_words = (uint64_t)chunk * 2u * words;
			s->mla.index_bitmaps = LM_PASS_ALLOC(p, uint32_t, bitmap_words);
		}
		s->mla.index_bitmap_words = (uint32_t)words;
		s->mla.index_selected_local = LM_PASS_ALLOC(p, uint32_t, rows * K3_INDEX_TOPK);
		s->mla.index_error = (LmFrameError *)LM_PASS_ALLOC(p, uint8_t, sizeof(LmFrameError));
		s->mla.index_context = s->index_context_device = LM_PASS_ALLOC(p, uint32_t, s->dispatch->sequences);
		s->mla.index_chunk = (uint32_t)chunk;
		s->mla.zero_rows = LM_PASS_ALLOC(p, uint32_t, pass);
		s->mla.key_error = (LmKvAccessError *)LM_PASS_ALLOC(p, uint8_t, sizeof(LmKvAccessError));
		s->mla.sparse_rows = (uint32_t)(pass < K3_STREAMED_SPARSE_ROWS ? pass : K3_STREAMED_SPARSE_ROWS);
		s->mla.sparse_query = LM_PASS_ALLOC(p, uint16_t, (uint64_t)s->mla.sparse_rows * K3_MLA_HEADS * K3_MLA_KV_A_DIM);
		s->mla.sparse_partials = LM_PASS_ALLOC(p, float, (uint64_t)s->mla.sparse_rows * K3_MLA_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK));
		s->mla.sparse_latent = LM_PASS_ALLOC(p, uint16_t, (uint64_t)s->mla.sparse_rows * K3_MLA_HEADS * K3_KV_LORA_RANK);
		s->mla.sparse_slice = LM_PASS_ALLOC(p, uint16_t, (uint64_t)s->mla.sparse_rows * K3_STREAMED_HEADS * K3_MLA_KV_A_DIM);
	}
	if ( p->allocation_count == LM_PASS_MAX_ALLOCATIONS || state_memory == 0 || window_memory == 0 || s->mla.older_context == 0 || s->mla.help_values == 0 )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill engine buffers did not fit (%u allocations, %llu bytes placed)\n", p->allocation_count,
			(unsigned long long)p->engine_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for ( uint32_t index = 0u; index < p->allocation_count; index++ )
		if ( p->allocations[index] == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t index = 0u; index < K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS; index++ )
	{
		const uint64_t qk = heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL, v = heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
		s->states[index].state_pool = state_memory + (uint64_t)index * slot_floats * sizeof(float);
		s->states[index].q_window = window_memory + (uint64_t)index * (2u * qk + v);
		s->states[index].k_window = s->states[index].q_window + qk;
		s->states[index].v_window = s->states[index].k_window + qk;
	}
	chunk_host = p->host_staging;
	for ( chunk = 0u; chunk < K3_STREAMED_CHUNKS; chunk++ )
		chunk_host[chunk] = chunk;
	if ( SparkGpuMemcpy((void *)s->kda.chunk_slots, chunk_host, K3_STREAMED_CHUNKS * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t K3StreamedExpertTensor(const char *name)
{
	const size_t length = strlen(name);
	return length >= 16u && (strcmp(name + length - 16u, "expert_w1_weight") == 0 || strcmp(name + length - 16u, "expert_w2_weight") == 0) ? 1u : 0u;
}

static inline SparkStatus K3StreamedCreate(const SparkStageRunnerStreamedPrefillConfig *config, SparkK3Dispatch *dispatch, const SparkK3ModuleState *module,
	const char *own_pack_path, SparkWeightdLazyPack *lazy_pack, uint32_t rank, uint64_t vocab_offset, uint64_t vocab_bytes, uint32_t vocab_rows, K3Streamed **out)
{
	K3Streamed *s;
	LmPassModelLayout layout;
	LmPassTensor *tensors;
	uint32_t tensor_first[K3_LAYERS + 1u], experts_per_layer[K3_LAYERS], balances[K3_LAYERS], layer, index, count = 0u;
	SparkStatus status;
	*out = 0;
	if ( config->node_rows == 0u || (config->node_rows % K3_STREAMED_ROW_ALIGN) != 0u || dispatch->tp_degree != K3_STREAMED_SHARDS ||
		dispatch->first_layer != 0u || dispatch->layer_count != K3_LAYERS || dispatch->kda_count != K3_KDA_LAYER_COUNT || dispatch->mla_count == 0u ||
		dispatch->buffers_host == 0 || dispatch->buffers_host->kv_shard.degree != K3_STREAMED_SHARDS || vocab_bytes == 0u || vocab_rows == 0u ||
		vocab_rows * K3_STREAMED_SHARDS != K3_VOCAB )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill needs node rows in multiples of %u, all %u layers on %u ranks and a %u-row vocab slice per rank\n",
			K3_STREAMED_ROW_ALIGN, K3_LAYERS, K3_STREAMED_SHARDS, K3_VOCAB / K3_STREAMED_SHARDS);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	s = (K3Streamed *)calloc(1u, sizeof(K3Streamed));
	if ( s == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->dispatch = dispatch;
	s->module = module;
	s->index_codec_fp8 = config->index_fp8 != 0u && dispatch->indexed != 0u ? 1u : 0u;
	for ( s->moe_members = K3_STREAMED_SHARDS; s->moe_members > 1u && 2u * s->moe_members > config->expert_slots; s->moe_members /= 2u )
	{
	}
	tensors = (LmPassTensor *)calloc((size_t)K3_LAYERS * SPARK_K3_BIND_MAX_NAMES + 1u, sizeof(LmPassTensor));
	if ( tensors == 0 )
	{
		free(s);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for ( layer = 0u; layer < K3_LAYERS; layer++ )
	{
		for ( index = 0u; index < module->bound_count && s->bound[layer] == 0; index++ )
			if ( module->bound[index].layer_index == layer )
				s->bound[layer] = &module->bound[index];
		tensor_first[layer] = count;
		experts_per_layer[layer] = layer >= K3_FIRST_ROUTED_LAYER ? K3_STREAMED_SHARDS : 0u;
		balances[layer] = K3_LAYER_KIND(layer) != LM_LAYER_RECURRENT ? 1u : 0u;
		if ( s->bound[layer] == 0 || s->bound[layer]->tensor_count > SPARK_K3_BIND_MAX_NAMES )
		{
			fprintf(stderr, "sparkpipe_k3: streamed prefill cannot place layer %u of the pack in window ranges\n", layer);
			free(tensors);
			free(s);
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		for ( index = 0u; index < s->bound[layer]->tensor_count; index++ )
		{
			tensors[count].start = module->pack.payload_base + s->bound[layer]->tensors[index].entry.payload_offset;
			tensors[count].bytes = s->bound[layer]->tensors[index].entry.bytes;
			tensors[count].expert = K3StreamedExpertTensor(s->bound[layer]->tensors[index].name);
			count++;
		}
	}
	tensor_first[K3_LAYERS] = count;
	memset(&layout, 0, sizeof(layout));
	layout.tag = "sparkpipe_k3";
	layout.lazy_pack = lazy_pack;
	layout.own_pack_path = own_pack_path;
	layout.pack_file_bytes = module->pack.file_bytes;
	layout.device = dispatch->device;
	layout.rank = rank;
	layout.layers = K3_LAYERS;
	layout.row_align = K3_STREAMED_ROW_ALIGN;
	layout.hidden = K3_HIDDEN;
	layout.row_elements = K3_HIDDEN;
	layout.round_rows = SparkK3TpSequenceCapacity(dispatch->max_rows, dispatch->tp_degree);
	layout.tensors = tensors;
	layout.tensor_first = tensor_first;
	layout.experts_per_layer = experts_per_layer;
	layout.balances = balances;
	layout.vocab_offset = vocab_offset;
	layout.vocab_bytes = vocab_bytes;
	layout.vocab_rows = vocab_rows;
	status = LmPassCreate(&s->pass, config, &layout);
	free(tensors);
	if ( status != SPARK_STATUS_OK )
	{
		free(s);
		return status;
	}
	status = K3StreamedBuffers(s);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill resources failed status=%d (own pack %s, partner pack %s)\n", (int)status,
			own_pack_path != 0 ? own_pack_path : "(none)", config->partner_pack_path);
		K3StreamedDestroy(s);
		return status;
	}
	fprintf(stderr, "sparkpipe_k3: streamed prefill node_rows=%u window=%llu (%u x dense %llu x %u ranks, %u x experts %llu) engine=%llu, expert down projections of %u shards at once, index %s, partner=%s\n",
		s->pass.node_rows, (unsigned long long)s->pass.region_bytes, s->pass.config.dense_buffers, (unsigned long long)s->pass.window.config.dense_capacity, K3_STREAMED_SHARDS,
		s->pass.config.expert_slots, (unsigned long long)s->pass.window.config.expert_capacity, (unsigned long long)s->pass.engine_bytes, s->moe_members,
		s->mla.index_fp8 != 0u ? "FP8 keys and queries (ue8m0 scales)" : "BF16", config->partner_pack_path);
	*out = s;
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedKeys(K3Streamed *s, uint64_t keys)
{
	const uint64_t older = (uint64_t)SparkKvShardGatherKeys(s->dispatch->buffers_host->kv_shard, (uint32_t)keys) * K3_GLOBAL_KV_SLOT_BYTES;
	const uint64_t block = keys < K3_STREAMED_KEY_BLOCK ? keys : K3_STREAMED_KEY_BLOCK;
	const uint64_t latent = keys * K3_GLOBAL_KV_SLOT_BYTES, expanded = block * K3_STREAMED_HEAD_KV_SLOT_BYTES(K3_STREAMED_HEADS);
	if ( keys <= s->key_capacity )
		return SPARK_STATUS_OK;
	SparkGpuFree(s->mla_keys);
	s->mla_keys = 0;
	s->key_capacity = 0u;
	if ( SparkGpuMalloc((void **)&s->mla_keys, (size_t)(latent + expanded + older + 768u)) != SPARK_GPU_SUCCESS )
	{
		s->mla_keys = 0;
		fprintf(stderr, "sparkpipe_k3: streamed prefill key buffers for %llu keys (%llu bytes) do not fit\n", (unsigned long long)keys,
			(unsigned long long)(latent + expanded + older));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	s->mla.latent_keys = s->mla_keys;
	s->mla.expanded = s->mla_keys + ((latent + 255u) & ~(uint64_t)255u);
	s->mla.older_send = s->mla.expanded + ((expanded + 255u) & ~(uint64_t)255u);
	s->mla.older_receive = s->mla.expanded;
	s->mla.older_capacity = expanded;
	s->mla.expanded_keys = (uint32_t)block;
	s->mla.key_block = K3_STREAMED_KEY_BLOCK;
	s->mla.key_capacity = (uint32_t)keys;
	s->key_capacity = keys;
	if ( s->dispatch->indexed != 0u )
	{
		const uint64_t pages = (keys + K3_GLOBAL_KV_PAGE_SLOTS - 1u) / K3_GLOBAL_KV_PAGE_SLOTS;
		const uint64_t score_floats = (uint64_t)s->mla.index_chunk * keys;
		const uint64_t fp8_values = s->mla.index_fp8 != 0u ? (keys * K3_INDEX_DIM + 255u) & ~(uint64_t)255u : 0u;
		const uint64_t fp8_bytes = s->mla.index_fp8 != 0u ? fp8_values + keys * sizeof(float) : 0u;
		SparkGpuFree(s->key_pages);
		SparkGpuFree(s->index_keys);
		SparkGpuFree(s->index_fp8);
		SparkGpuFree(s->index_scores);
		s->key_pages = 0;
		s->index_keys = 0;
		s->index_fp8 = 0;
		s->index_scores = 0;
		s->mla.index_full = 0;
		s->mla.index_keys_fp8 = 0;
		s->mla.index_key_scales = 0;
		s->mla.index_scores = 0;
		s->mla.index_score_floats = 0u;
		if ( SparkGpuMalloc((void **)&s->key_pages, (size_t)pages * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&s->index_keys, (size_t)(keys * K3_INDEX_KV_SLOT_BYTES)) != SPARK_GPU_SUCCESS ||
			(fp8_bytes != 0u && SparkGpuMalloc((void **)&s->index_fp8, (size_t)fp8_bytes) != SPARK_GPU_SUCCESS) ||
			SparkGpuMalloc((void **)&s->index_scores, (size_t)(score_floats * sizeof(float))) != SPARK_GPU_SUCCESS )
		{
			fprintf(stderr, "sparkpipe_k3: streamed prefill index buffers for %llu keys (%llu bytes) do not fit\n", (unsigned long long)keys,
				(unsigned long long)(keys * K3_INDEX_KV_SLOT_BYTES + fp8_bytes + score_floats * sizeof(float)));
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if ( fp8_bytes != 0u )
		{
			s->mla.index_keys_fp8 = s->index_fp8;
			s->mla.index_key_scales = (float *)(s->index_fp8 + fp8_values);
		}
		s->mla.index_full = s->index_keys;
		s->mla.index_scores = s->index_scores;
		s->mla.index_score_floats = score_floats;
		if ( K3Skl2_k3_identity_pages_256((uint32_t)((pages + 255u) / 256u), 1u, 1u, 0u, 1u, (SparkGpuStream)0,
			s->key_pages, (uint32_t)pages) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->mla.key_pages = s->key_pages;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedShard(K3Streamed *s, uint32_t layer, uint32_t shard, uint8_t *const *rank_base, const uint8_t *block)
{
	const K3LayerWeights *own = &s->dispatch->weights[layer];
	if ( shard == s->pass.rank && s->pass.pool != 0 )
		block = s->pass.pool + s->pass.ranges[layer].experts.offset;
	if ( SparkK3ShardWeights(own, s->module->pack.payload_base, s->bound[layer], &s->pass.ranges[layer], rank_base[shard], block, &s->shards[shard]) != SPARK_K3_DISPATCH_OK )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill cannot place shard %u of layer %u in the window\n", shard, layer);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedLayerOp(void *model, LmPass *p, uint32_t layer, uint64_t dense_item, uint64_t *expert_item, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	K3Streamed *s = (K3Streamed *)model;
	const uint32_t kind = K3_LAYER_KIND(layer), kda_index = layer - layer / 4u;
	uint8_t *rank_base[K3_STREAMED_SHARDS];
	const void *down_weights[K3_STREAMED_SHARDS], *up_weights[K3_STREAMED_SHARDS];
	uint64_t held;
	uint32_t shard, step;
	SparkStatus status = LmPassDense(p, dense_item, rank_base);
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( shard = 0u; shard < K3_STREAMED_SHARDS && status == SPARK_STATUS_OK; shard++ )
		status = K3StreamedShard(s, layer, shard, rank_base, p->region + p->window.expert_slot[0]);
	if ( status != SPARK_STATUS_OK )
		return status;
	s->mla.own_marks = p->own_marks[layer];
	if ( kind != LM_LAYER_RECURRENT )
	{
		s->mla.store.pages = s->dispatch->mla_cache[layer / 4u];
		s->mla.store.shard = s->dispatch->buffers_host->kv_shard;
		if ( s->dispatch->indexed != 0u )
		{
			s->mla.index_store.pages = s->dispatch->index_cache[layer / 4u];
			s->mla.index_store.shard = s->dispatch->buffers_host->kv_shard;
		}
	}
	if ( SparkGpuEventRecord(p->marks[layer][0], stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	status = LmPassCheck(p, K3StreamedLayerAttentionC(K3_STREAMED_HEADS, &s->b, s->shards,
		kind == LM_LAYER_RECURRENT ? &s->states[(uint64_t)kda_index * K3_STREAMED_SHARDS] : 0, K3_STREAMED_SHARDS, &s->kda, kind != LM_LAYER_RECURRENT ? &s->mla : 0,
		&s->join, layer, s->partial, s->hidden_accumulator, rows, multiprocessors, stream), "attention", layer);
	if ( status != SPARK_STATUS_OK || SparkGpuEventRecord(p->marks[layer][1], stream) != SPARK_GPU_SUCCESS )
		return status != SPARK_STATUS_OK ? status : SPARK_STATUS_IO_ERROR;
	if ( layer < K3_FIRST_ROUTED_LAYER )
		status = LmPassCheck(p, K3StreamedDenseMlpC(&s->b, s->shards, K3_STREAMED_SHARDS, s->partial, s->hidden_accumulator, rows, multiprocessors, stream),
			"dense MLP", layer);
	else
	{
		status = LmPassCheck(p, K3StreamedMoeBeginC(&s->b, s->shards, K3_STREAMED_SHARDS, &s->join, s->latent_accumulator, rows, rows * K3_TOP_K,
			multiprocessors, stream), "router", layer);
		for ( step = 0u; step < K3_STREAMED_SHARDS && status == SPARK_STATUS_OK; step++ )
		{
			const uint64_t item = (*expert_item)++;
			const uint32_t member = step % s->moe_members;
			const uint8_t *block = 0;
			uint32_t source = UINT32_MAX;
			status = LmPassExpert(p, item, &source, &block);
			if ( status != SPARK_STATUS_OK )
				return status;
			status = K3StreamedShard(s, layer, source, rank_base, block);
			if ( status == SPARK_STATUS_OK )
			{
				up_weights[member] = s->shards[source].expert_w1_weight;
				down_weights[member] = s->shards[source].expert_w2_weight;
				status = LmPassCheck(p, K3StreamedMoeShard(&s->b, &s->shards[source], source, member, s->moe_members, K3_STREAMED_SHARDS), "experts", layer);
			}
			if ( status != SPARK_STATUS_OK || member + 1u < s->moe_members )
				continue;
			status = LmPassCheck(p, K3StreamedMoeUp(&s->b, up_weights, s->moe_members, rows * K3_TOP_K, stream), "expert up projection", layer);
			if ( status == SPARK_STATUS_OK )
				status = LmPassCheck(p, K3StreamedMoeDown(&s->b, down_weights, s->moe_members, step + 1u == s->moe_members ? 1u : 0u, s->latent_accumulator, rows,
					rows * K3_TOP_K, stream), "expert down projection", layer);
			for ( held = item + 1u - s->moe_members; held <= item && status == SPARK_STATUS_OK; held++ )
				status = LmPassReleaseExpert(p, held, stream);
		}
		if ( status == SPARK_STATUS_OK )
			status = LmPassCheck(p, K3StreamedMoeEndC(&s->b, s->shards, K3_STREAMED_SHARDS, &s->join, s->latent_accumulator, rows, multiprocessors, stream),
				"expert combine", layer);
	}
	if ( status == SPARK_STATUS_OK && SparkGpuEventRecord(p->marks[layer][2], stream) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_IO_ERROR;
	return status;
}

static inline SparkStatus K3StreamedStates(K3Streamed *s, uint32_t target, uint32_t to_slot, SparkGpuStream stream)
{
	const SparkK3Dispatch *d = s->dispatch;
	const uint64_t heads = d->kda_rank_heads, slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(heads, 0u);
	const uint64_t qk = heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL, v = heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
	uint32_t layer, part;
	SparkGpuError error = SPARK_GPU_SUCCESS;
	for ( layer = 0u; layer < K3_KDA_LAYER_COUNT && error == SPARK_GPU_SUCCESS && s->pass.round.status == SPARK_STATUS_OK; layer++ )
	{
		const uint64_t slot = (uint64_t)layer * d->sequences + target;
		const K3StreamedKdaState *mine = &s->states[(uint64_t)layer * K3_STREAMED_SHARDS + s->pass.rank], *first = &s->states[(uint64_t)layer * K3_STREAMED_SHARDS];
		uint8_t *const pool[4] = { d->kda_state_pool + slot * slot_bytes, (uint8_t *)(d->kda_q_window_pool + slot * qk), (uint8_t *)(d->kda_k_window_pool + slot * qk),
			(uint8_t *)(d->kda_v_window_pool + slot * v) };
		uint8_t *const kept[4] = { mine->state_pool, (uint8_t *)mine->q_window, (uint8_t *)mine->k_window, (uint8_t *)mine->v_window };
		uint8_t *const send[4] = { (uint8_t *)s->kda.summary_send, (uint8_t *)s->kda.tail_send, (uint8_t *)(s->kda.tail_send + qk), (uint8_t *)(s->kda.tail_send + 2u * qk) };
		const uint64_t bytes[4] = { slot_bytes, qk * sizeof(uint16_t), qk * sizeof(uint16_t), v * sizeof(uint16_t) };
		for ( part = 0u; part < 4u && error == SPARK_GPU_SUCCESS; part++ )
			error = SparkGpuMemcpyAsync(to_slot != 0u ? pool[part] : send[part], to_slot != 0u ? kept[part] : pool[part], (size_t)bytes[part], SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream);
		if ( to_slot != 0u || error != SPARK_GPU_SUCCESS )
			continue;
		LmPassRound(&s->pass.round, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)(slot_bytes / 2u), s->kda.summary_send, first->state_pool);
		LmPassRound(&s->pass.round, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)(2u * qk + v), s->kda.tail_send, first->q_window);
	}
	if ( error != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return s->pass.round.status;
}

static inline SparkStatus K3StreamedBeginOp(void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *request, uint64_t padded_keys, SparkGpuStream stream)
{
	K3Streamed *s = (K3Streamed *)model;
	SparkStatus status;
	(void)p;
	if ( request->sequence_slot >= s->dispatch->sequences || request->state_target >= s->dispatch->sequences )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill takes at least one token for a known slot (got %u tokens, slot %u, state %u)\n",
			request->token_count, request->sequence_slot, request->state_target);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	status = K3StreamedKeys(s, padded_keys);
	if ( status != SPARK_STATUS_OK )
		return status;
	s->b.cache_shard.pages = s->dispatch->mla_cache[0];
	s->b.route_fault = request->route_fault;
	return K3StreamedStates(s, request->state_target, 0u, stream);
}

static inline SparkStatus K3StreamedPassBeginOp(void *model, LmPass *p, const LmPassStep *step, SparkGpuStream stream)
{
	K3Streamed *s = (K3Streamed *)model;
	uint32_t *small = p->host_staging, chunk, row;
	SparkStatus status;
	for ( chunk = 0u; chunk <= K3_STREAMED_CHUNKS; chunk++ )
		small[chunk] = chunk * (step->rows / K3_STREAMED_CHUNKS);
	small[K3_STREAMED_CHUNKS + 1u] = 0u;
	small[K3_STREAMED_CHUNKS + 2u] = step->rows;
	small[K3_STREAMED_CHUNKS + 3u] = 0u;
	small[K3_STREAMED_CHUNKS + 4u] = step->pass_rows;
	small[K3_STREAMED_CHUNKS + 5u] = (uint32_t)(step->base + step->pass_tokens);
	small[K3_STREAMED_CHUNKS + 6u] = (uint32_t)step->base;
	small[K3_STREAMED_CHUNKS + 7u] = step->sequence_slot;
	status = LmPassUpload((void *)s->kda.chunk_row_begin, small, (K3_STREAMED_CHUNKS + 1u) * sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload((void *)s->b.dense_row_offset, small + K3_STREAMED_CHUNKS + 1u, 2u * sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload((void *)s->mla.pass_row_offset, small + K3_STREAMED_CHUNKS + 3u, 2u * sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload((void *)s->mla.key_context, small + K3_STREAMED_CHUNKS + 5u, sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload((void *)s->b.context_length, small + K3_STREAMED_CHUNKS + 5u, sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload(s->older_context_device + step->sequence_slot, small + K3_STREAMED_CHUNKS + 6u, sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload((void *)s->mla.older_sequence, small + K3_STREAMED_CHUNKS + 7u, sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK && s->index_context_device != 0 )
		status = LmPassUpload(s->index_context_device + step->sequence_slot, small + K3_STREAMED_CHUNKS + 5u, sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK && SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_IO_ERROR;
	for ( row = 0u; row < step->pass_rows && status == SPARK_STATUS_OK; row++ )
		small[row] = step->sequence_slot;
	if ( status == SPARK_STATUS_OK )
		status = LmPassUpload(s->store_sequence_device, small, (uint64_t)step->pass_rows * sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK && SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_IO_ERROR;
	if ( status != SPARK_STATUS_OK )
		return status;
	s->mla.pass_rows = step->pass_rows;
	s->mla.pass_tokens = (uint32_t)step->pass_tokens;
	s->kda.pass_tokens = (uint32_t)step->pass_tokens;
	s->mla.first_key = (uint32_t)step->base;
	return SPARK_STATUS_OK;
}

static inline uint64_t K3StreamedHelpCapacityOp(const void *model)
{
	return ((const K3Streamed *)model)->mla.help_capacity;
}

static inline void K3StreamedHelpChangedOp(void *model, LmPass *p)
{
	K3Streamed *s = (K3Streamed *)model;
	s->mla.help = p->balance.help_active != 0u ? p->balance.help : 0;
}

static inline uint16_t *K3StreamedHiddenOp(const void *model)
{
	return ((const K3Streamed *)model)->b.hidden_bf16;
}

static inline void K3StreamedPassReportOp(void *model, LmPass *p, uint32_t pass)
{
	float gpu[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, part;
	uint32_t layer;
	(void)model;
	for ( layer = 0u; layer < K3_LAYERS; layer++ )
	{
		if ( SparkGpuEventElapsedTime(&part, p->marks[layer][0], p->marks[layer][1]) == SPARK_GPU_SUCCESS )
			gpu[K3_LAYER_KIND(layer) == LM_LAYER_RECURRENT ? 1u : 0u] += part;
		if ( SparkGpuEventElapsedTime(&part, p->marks[layer][1], p->marks[layer][2]) == SPARK_GPU_SUCCESS )
			gpu[2] += part;
		if ( layer + 1u < K3_LAYERS && SparkGpuEventElapsedTime(&part, p->marks[layer][2], p->marks[layer + 1u][0]) == SPARK_GPU_SUCCESS )
			gpu[3] += part;
	}
	fprintf(stderr, "sparkpipe_k3: streamed prefill pass %u GPU: MLA attention %.1f s, KDA attention %.1f s, MLP and experts %.1f s, between layers %.1f s\n", pass + 1u,
		gpu[0] / 1e3, gpu[1] / 1e3, gpu[2] / 1e3, gpu[3] / 1e3);
}

static inline SparkStatus K3StreamedEndOp(void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *request, SparkGpuStream stream)
{
	(void)p;
	return K3StreamedStates((K3Streamed *)model, request->state_target, 1u, stream);
}

static const LmPassModelOps kK3StreamedOps = {
	K3StreamedBeginOp,
	K3StreamedPassBeginOp,
	K3StreamedHelpCapacityOp,
	K3StreamedHelpChangedOp,
	K3StreamedHiddenOp,
	K3StreamedLayerOp,
	K3StreamedPassReportOp,
	K3StreamedEndOp
};

static inline SparkStatus K3StreamedRun(K3Streamed *s, const SparkStageRunnerStreamedPrefill *request, const SparkStageRunnerServices *services, SparkGpuStream stream)
{
	return LmPassRunC(&s->pass, &kK3StreamedOps, s, request, services, stream);
}
