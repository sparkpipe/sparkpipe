#pragma once

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_k3_bind.h"
#include "inference/runner/pass_prefill_round.h"
#undef LmPassRound
#define row_elements row_e
#define receive recv
#include "inference/runner/pass_keys.h"
#undef receive
#undef row_elements
static inline SparkGpuError K3GpuMalloc(void *dst, size_t bytes)
{
	void *p = 0;
	const SparkGpuError e = SparkGpuMalloc(&p, bytes);
	if ( e == SPARK_GPU_SUCCESS )
		memcpy(dst, &p, sizeof(p));
	return e;
}
#define K3_COLL(x, sm, op, r, e, sd, rv) \
	(x)->collective((x)->context, &(const LmPassRoundReq){ (void *)(uintptr_t)(sm), (op), (r), (e), (sd), (rv) })
#define K3_AG(x, sm, r, e, sd, rv) \
	K3_COLL(x, sm, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, r, e, sd, rv)
#include "model-families/k3/source/streamed.h"
#include "inference/runner/pass_prefill.h"
#include "k3_weight_binds.h"
#include "sparkpipe/spark_gpu.h"

#define K3_STREAMED_SHARDS LM_PASS_RANKS
#define K3_STREAMED_HEADS (K3_MLA_HEADS / K3_STREAMED_SHARDS)
#define K3_STREAMED_ROW_ALIGN 128u
#define K3_STREAMED_CHUNKS 8u
#define K3_STREAMED_KEY_BLOCK 262144u
#define K3_STREAMED_INDEX_CHUNK_ROWS 128u
#define K3_STREAMED_SPARSE_ROWS 1024u

K3_STATIC_ASSERT(K3_STREAMED_ROW_ALIGN % K3_STREAMED_CHUNKS == 0u && K3_STREAMED_SHARDS <= LM_CELL_MMA_MAX_SEGMENTS && K3_LAYERS <= LM_PASS_MAX_LAYERS,
	"k3 streamed prefill invariants");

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
	float *hidden_accumulator, *latent_accumulator;
	K3StreamedKdaExchange kda;
	K3StreamedKdaState states[K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS];
	K3StreamedMlaExchange mla;
	uint32_t *older_context_device, *store_sequence_device, *index_context_device, *key_pages;
	uint8_t *mla_keys, *index_keys, *index_fp8;
	float *index_scores;
	uint32_t index_codec_fp8;
} K3Streamed;

static inline void *k3_streamed_alloc(size_t n, size_t sz) { return calloc(n, sz); }
static inline void k3_streamed_free(void *ptr) { free(ptr); }
static inline void K3StreamedDestroy(K3Streamed *s)
{
	if ( s == 0 ) return;
	void *g[] = { s->mla_keys, s->key_pages, s->index_keys, s->index_fp8, s->index_scores };
	for ( uint32_t i = 0u; i < sizeof(g) / sizeof(g[0]); ++i ) SparkGpuFree(g[i]);
	LmPassDestroy(&s->pass);
	k3_streamed_free(s);
}

static inline SparkStatus K3StreamBufKda(K3Streamed *s, uint64_t rows, uint64_t pass, uint64_t heads, uint64_t sf,
	uint64_t tail);
static inline SparkStatus K3StreamBufEnd(K3Streamed *s, uint64_t rows, uint64_t pass, uint64_t heads, uint64_t sf);
static inline SparkStatus K3StreamBindPack(K3Streamed *s, LmPassTensor *tensors, uint32_t *tf, uint32_t *ep,
	uint32_t *bal);
static inline SparkStatus K3StreamedBuffers(K3Streamed *s)
{
	LmPass *p = &s->pass;
	const SparkK3ScratchWidths *w = &s->dispatch->widths;
	const K3LayerBuffers *own = s->dispatch->buffers_host;
	const uint64_t rows = p->node_rows, pass = (uint64_t)K3_STREAMED_SHARDS * rows;
	const uint64_t heads = own->kda_heads_rank, slot_floats = heads * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM;
	const uint64_t tail = (2u * heads * K3_KDA_KEY_DIM + heads * K3_KDA_VALUE_DIM) * K3_KDA_CONV_KERNEL;
	const uint64_t join_cols = K3_MLA_HEADS * K3_V_HEAD_DIM > K3_STREAMED_SHARDS * heads * K3_KDA_VALUE_DIM ? K3_MLA_HEADS * K3_V_HEAD_DIM : K3_STREAMED_SHARDS * heads * K3_KDA_VALUE_DIM;
	K3LayerBuffers *b = &s->b;
	memset(b, 0, sizeof(*b));
K3_STATIC_ASSERT(offsetof(K3LayerBuffers, mla_heads_rank) - offsetof(K3LayerBuffers, kda_qkvb_rows) == 17u * sizeof(uint32_t), "k3 dims");
	memcpy((char *)b + offsetof(K3LayerBuffers, kda_qkvb_rows),
		(const char *)own + offsetof(K3LayerBuffers, kda_qkvb_rows), 18u * sizeof(uint32_t));
	b->tp_sharded = b->kv_shard.degree = b->kv_shard.grain = 1u;
	b->cache_shard.pages = s->dispatch->mla_cache[0]; b->cache_shard.shard = b->kv_shard;
#define K3_PA(d, T, n) \
	(d) = LM_PASS_ALLOC(p, T, (n))
#define K3_AB(f, T, n) \
	((b->f) = LM_PASS_ALLOC(p, T, (n)))
#define K3_AK(f, T, n) \
	((s->kda.f) = LM_PASS_ALLOC(p, T, (n)))
#define K3_AM(f, T, n) \
	((s->mla.f) = LM_PASS_ALLOC(p, T, (n)))
	K3_AB(hidden_bf16, uint16_t, rows * K3_HIDDEN);
	K3_AB(normed_bf16, uint16_t, rows * K3_HIDDEN);
	K3_AB(fused_qkvb_bf16, uint16_t, rows * w->qkvb);
	K3_AB(query_bf16, uint16_t, rows * w->query);
	K3_AB(key_bf16, uint16_t, rows * w->key);
	K3_AB(value_bf16, uint16_t, rows * w->value);
	K3_AB(gate_bf16, uint16_t, rows * w->gate);
	K3_AB(decay_logit_bf16, uint16_t, rows * w->decay);
	K3_AB(latent_bf16, uint16_t, rows * w->latent);
	K3_AB(kv_slot_bf16, uint16_t, rows * K3_MLA_KV_A_DIM);
	K3_AB(attention_out_bf16, uint16_t, rows * w->attention_out);
	K3_AB(shared_out_bf16, uint16_t, rows * K3_HIDDEN);
	K3_AB(attnres_bank_bf16, uint16_t, (uint64_t)K3_ATTNRES_MAX_SOURCES * rows * K3_HIDDEN);
	K3_AB(attnres_partial_bf16, uint16_t, rows * K3_HIDDEN);
	K3_AB(kda_beta_logit, uint16_t, rows * K3_KDA_HEADS);
	K3_AB(kda_write_gate_out, float, rows * K3_KDA_HEADS);
	K3_AB(gate_up_bf16, uint16_t, rows * w->gate_up);
	const uint64_t mid_w = w->intermediate > (uint64_t)K3_TOP_K * s->moe_members * own->expert_w2_input ? w->intermediate : (uint64_t)K3_TOP_K * s->moe_members * own->expert_w2_input;
	K3_AB(intermediate_bf16, uint16_t, rows * mid_w);
	K3_AB(kda_retention, float, rows * w->retention);
	K3_AB(router_logits, float, rows * K3_EXPERTS);
	K3_AB(attnres_score_f32, float, rows * K3_ATTNRES_MAX_SOURCES);
	K3_AB(latent_full_bf16, uint16_t, rows * K3_ROUTED_EXPERT_HIDDEN);
	K3_AB(shared_mid_bf16, uint16_t, rows * w->shared_mid);
	K3_AB(route_expert, uint32_t, rows * K3_TOP_K);
	K3_AB(route_packed_row, uint32_t, rows * K3_TOP_K);
	K3_AB(route_source_token, uint32_t, rows * K3_TOP_K);
	K3_AB(route_weight, float, rows * K3_TOP_K);
	K3_AB(group_row_offset, uint32_t, K3_EXPERTS + 1u);
	K3_AB(group_tile_prefix_w1, uint32_t, K3_EXPERTS + 1u);
	K3_AB(group_tile_prefix_w2, uint32_t, K3_EXPERTS + 1u);
	K3_AB(dense_row_offset, uint32_t, 2u);
	K3_AB(dense_tile_prefix, uint32_t, 2u);
	K3_AB(sequence_of_row, uint32_t, rows);
	b->positions = p->positions;
	K3_AB(context_length, uint32_t, 1u);
	K3_PA(s->partial, uint16_t, rows * K3_HIDDEN);
	K3_PA(s->hidden_accumulator, float, rows * K3_HIDDEN);
	K3_PA(s->latent_accumulator, float, rows * K3_ROUTED_EXPERT_HIDDEN);
	s->join.weight_capacity = (uint64_t)K3_HIDDEN * (join_cols > K3_ROUTED_EXPERT_HIDDEN ? join_cols : K3_ROUTED_EXPERT_HIDDEN);
	s->join.activation_capacity = rows * join_cols;
	K3_PA(s->join.weight, uint16_t, s->join.weight_capacity);
	K3_PA(s->join.activation, uint16_t, s->join.activation_capacity);
	return K3StreamBufKda(s, rows, pass, heads, slot_floats, tail);
}

static inline SparkStatus K3StreamBufKda(K3Streamed *s, uint64_t rows, uint64_t pass, uint64_t heads,
	uint64_t slot_floats, uint64_t tail)
{
	LmPass *p = &s->pass;
	memset(&s->kda, 0, sizeof(s->kda));
	s->kda.node = p->rank; s->kda.nodes = K3_STREAMED_SHARDS; s->kda.chunks = K3_STREAMED_CHUNKS;
	K3_AK(chunk_row_begin, uint32_t, K3_STREAMED_CHUNKS + 1u);
	K3_AK(chunk_slots, uint32_t, K3_STREAMED_CHUNKS);
	K3_AK(tail_send, uint16_t, tail);
	K3_AK(tails, uint16_t, (uint64_t)K3_STREAMED_SHARDS * tail);
	const uint64_t summary_floats = 2u * slot_floats, running_floats = 2u * slot_floats;
	K3_AK(summary_send, float, summary_floats);
	K3_AK(summaries, float, (uint64_t)K3_STREAMED_SHARDS * summary_floats);
	K3_AK(ends, float, K3_STREAMED_CHUNKS * slot_floats);
	K3_AK(transforms, float, K3_STREAMED_CHUNKS * slot_floats);
	K3_AK(incoming, float, K3_STREAMED_CHUNKS * slot_floats);
	K3_AK(running, float, running_floats);
	K3_AK(q_windows, uint16_t, K3_STREAMED_CHUNKS * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	K3_AK(k_windows, uint16_t, K3_STREAMED_CHUNKS * heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	K3_AK(v_windows, uint16_t, K3_STREAMED_CHUNKS * heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL);
	K3_AK(zeros, uint16_t, rows * heads * K3_KDA_VALUE_DIM);
	K3_AK(scratch, uint16_t, rows * heads * K3_KDA_VALUE_DIM);
	s->kda.collective = LmPassRound; s->kda.context = &p->round;
	memset(&s->mla, 0, sizeof(s->mla));
	s->mla.index_fp8 = s->index_codec_fp8; s->mla.node = p->rank; s->mla.nodes = K3_STREAMED_SHARDS;
	K3_AM(q_latents, uint16_t, pass * K3_Q_LORA_RANK);
	K3_AM(query, uint16_t, pass * K3_STREAMED_HEADS * K3_MHA_QK);
	K3_AM(partials, float, pass * LmGqaShardRecordFloats(K3_STREAMED_HEADS, K3_V_HEAD_DIM, 1u));
	K3_AM(running, float, pass * LmGqaShardRecordFloats(K3_STREAMED_HEADS, K3_V_HEAD_DIM, 1u));
	K3_AM(merged, uint16_t, pass * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	K3_AM(value_send, uint16_t, pass * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	K3_AM(values, uint16_t, pass * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	K3_AM(help_values, uint16_t, pass / 4u * K3_STREAMED_HEADS * K3_V_HEAD_DIM);
	s->mla.help_capacity = pass / 4u; s->mla.pass_positions = p->pass_positions;
	K3_AM(pass_sequence_of_row, uint32_t, pass);
	K3_AM(pass_row_offset, uint32_t, 2u);
	K3_AM(pass_tile_prefix, uint32_t, 2u);
	K3_AM(key_offset, uint32_t, s->dispatch->sequences);
	K3_AM(key_context, uint32_t, 1u);
	s->mla.store_sequence_of_row = K3_PA(s->store_sequence_device, uint32_t, pass);
	K3_AM(older_sequence, uint32_t, 1u);
	s->mla.older_offset = s->mla.key_offset;
	s->mla.older_context = K3_PA(s->older_context_device, uint32_t, s->dispatch->sequences);
	s->mla.collective = LmPassRound; s->mla.context = &p->round;
	return K3StreamBufEnd(s, rows, pass, heads, slot_floats);
}

static inline SparkStatus K3StreamBufEnd(K3Streamed *s, uint64_t rows, uint64_t pass, uint64_t heads,
	uint64_t slot_floats)
{
	LmPass *p = &s->pass;
	uint8_t *state_mem = LM_PASS_ALLOC(p, uint8_t,
		(uint64_t)K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS * slot_floats * sizeof(float));
	uint16_t *win_mem = LM_PASS_ALLOC(p, uint16_t,
		(uint64_t)K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS * (2u * heads * K3_KDA_KEY_DIM + heads * K3_KDA_VALUE_DIM) * K3_KDA_CONV_KERNEL);
	if ( s->dispatch->indexed != 0u )
	{
		const uint64_t chunk = rows < K3_STREAMED_INDEX_CHUNK_ROWS ? rows : K3_STREAMED_INDEX_CHUNK_ROWS,
			words = LmIndexSelectBitmapWords(K3_MAX_CONTEXT);
		K3_AM(index_local, uint16_t, rows * K3_INDEX_DIM);
		K3_AM(index_heads_local, uint16_t, rows * K3_INDEX_HEADS);
		K3_AM(index_heads, uint16_t, pass * K3_INDEX_HEADS);
		K3_AM(index_query, uint16_t, chunk * K3_INDEX_QUERY);
		if ( s->mla.index_fp8 != 0u ) { K3_PA(s->mla.index_query_fp8, uint8_t,
			chunk * K3_INDEX_QUERY); K3_PA(s->mla.index_weights, float, chunk * K3_INDEX_HEADS); }
		K3_AM(index_send, K3IndexCandidate, chunk * K3_INDEX_TOPK);
		const uint64_t bitmap_words = chunk * 2u * words;
		K3_AM(index_bitmaps, uint32_t, bitmap_words);
		s->mla.index_bitmap_words = (uint32_t)words;
		K3_AM(index_selected_local, uint32_t, rows * K3_INDEX_TOPK);
		s->mla.index_error = (LmFrameError *)LM_PASS_ALLOC(p, uint8_t, sizeof(LmFrameError));
		s->mla.index_context = K3_PA(s->index_context_device, uint32_t, s->dispatch->sequences);
		s->mla.index_chunk = (uint32_t)chunk;
		K3_AM(zero_rows, uint32_t, pass);
		s->mla.key_error = (LmKvAccessError *)LM_PASS_ALLOC(p, uint8_t, sizeof(LmKvAccessError));
		s->mla.sparse_rows = (uint32_t)(pass < K3_STREAMED_SPARSE_ROWS ? pass : K3_STREAMED_SPARSE_ROWS);
		K3_AM(sparse_query, uint16_t, (uint64_t)s->mla.sparse_rows * K3_MLA_HEADS * K3_MLA_KV_A_DIM);
		K3_AM(sparse_partials, float, (uint64_t)s->mla.sparse_rows * K3_MLA_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK));
		K3_AM(sparse_latent, uint16_t, (uint64_t)s->mla.sparse_rows * K3_MLA_HEADS * K3_KV_LORA_RANK);
		K3_AM(sparse_slice, uint16_t, (uint64_t)s->mla.sparse_rows * K3_STREAMED_HEADS * K3_MLA_KV_A_DIM);
	}
#undef K3_PA
#undef K3_AB
#undef K3_AK
#undef K3_AM
	if ( p->allocation_count == LM_PASS_MAX_ALLOCATIONS || state_mem == 0 || win_mem == 0 || s->mla.older_context == 0 || s->mla.help_values == 0 )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill engine buffers did not fit (%u allocations, %" PRIu64 " bytes placed)\n", p->allocation_count, (uint64_t)p->engine_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for ( uint32_t i = 0u; i < p->allocation_count; i++ ) if ( p->allocations[i] == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS; i++ )
	{
		const uint64_t qk = heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL, v = heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
		s->states[i].state_pool = state_mem + (uint64_t)i * slot_floats * sizeof(float);
		s->states[i].q_window = win_mem + (uint64_t)i * (2u * qk + v);
		s->states[i].k_window = s->states[i].q_window + qk; s->states[i].v_window = s->states[i].k_window + qk;
	}
	for ( uint32_t c = 0u; c < K3_STREAMED_CHUNKS; c++ ) p->host_staging[c] = c;
	if ( SparkGpuMemcpy((void *)s->kda.chunk_slots, p->host_staging, K3_STREAMED_CHUNKS * sizeof(uint32_t),
		SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t K3StreamedExpertTensor(const char *name)
{
	const size_t n = strlen(name);
	return n >= 16u && (strcmp(name + n - 16u, "expert_w1_weight") == 0 || strcmp(name + n - 16u, "expert_w2_weight") == 0) ? 1u : 0u;
}

static inline SparkStatus K3StreamBindPack(K3Streamed *s, LmPassTensor *tensors, uint32_t *tensor_first,
	uint32_t *experts_per_layer, uint32_t *balances)
{
	const SparkK3ModuleState *module = s->module;
	uint32_t count = 0u;
	for ( uint32_t layer = 0u; layer < K3_LAYERS; layer++ )
	{
		for ( uint32_t i = 0u; i < module->bound_count && s->bound[layer] == 0; i++ )
			if ( module->bound[i].layer_index == layer ) s->bound[layer] = &module->bound[i];
		tensor_first[layer] = count;
		experts_per_layer[layer] = layer >= K3_FIRST_ROUTED_LAYER ? K3_STREAMED_SHARDS : 0u;
		balances[layer] = K3_LAYER_KIND(layer) != LM_LAYER_RECURRENT ? 1u : 0u;
		if ( s->bound[layer] == 0 || s->bound[layer]->tensor_count > SPARK_K3_BIND_MAX_NAMES )
		{
			fprintf(stderr, "sparkpipe_k3: streamed prefill cannot place layer %u of the pack in window ranges\n", layer);
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		for ( uint32_t i = 0u; i < s->bound[layer]->tensor_count; i++, count++ )
		{
			tensors[count].start = module->pack.payload_base + s->bound[layer]->tensors[i].entry.payload_offset;
			tensors[count].bytes = s->bound[layer]->tensors[i].entry.bytes;
			tensors[count].expert = K3StreamedExpertTensor(s->bound[layer]->tensors[i].name);
		}
	}
	tensor_first[K3_LAYERS] = count;
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedCreate(const SparkStageRunnerStreamedPrefillConfig *cfg,
	SparkK3Dispatch *dispatch, const SparkK3ModuleState *module,
	const char *own_pack_path, SparkWeightdLazyPack *lazy_pack, uint32_t rank, uint64_t vocab_offset,
		uint64_t vocab_bytes, uint32_t vocab_rows, K3Streamed **out)
{
	uint32_t tensor_first[K3_LAYERS + 1u], experts_per_layer[K3_LAYERS], balances[K3_LAYERS];
	*out = 0;
	if ( cfg->node_rows == 0u || (cfg->node_rows % K3_STREAMED_ROW_ALIGN) != 0u || dispatch->tp_degree != K3_STREAMED_SHARDS ||
		dispatch->first_layer != 0u || dispatch->layer_count != K3_LAYERS || dispatch->kda_count != K3_KDA_LAYER_COUNT || dispatch->mla_count == 0u ||
		dispatch->buffers_host == 0 || dispatch->buffers_host->kv_shard.degree != K3_STREAMED_SHARDS || vocab_bytes == 0u || vocab_rows == 0u ||
		vocab_rows * K3_STREAMED_SHARDS != K3_VOCAB )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill needs node rows in multiples of %u, all %u layers on %u ranks and a %u-row vocab slice per rank\n",
			K3_STREAMED_ROW_ALIGN, K3_LAYERS, K3_STREAMED_SHARDS, K3_VOCAB / K3_STREAMED_SHARDS);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	K3Streamed *s = (K3Streamed *)k3_streamed_alloc(1u, sizeof(K3Streamed));
	LmPassTensor *tensors = s != 0 ? (LmPassTensor *)k3_streamed_alloc((size_t)K3_LAYERS * SPARK_K3_BIND_MAX_NAMES + 1u,
		sizeof(LmPassTensor)) : 0;
	if ( s == 0 || tensors == 0 ) { k3_streamed_free(tensors); k3_streamed_free(s); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	s->dispatch = dispatch; s->module = module; s->index_codec_fp8 = cfg->index_fp8 != 0u && dispatch->indexed != 0u ? 1u : 0u;
	for ( s->moe_members = K3_STREAMED_SHARDS; s->moe_members > 1u && 2u * s->moe_members > cfg->expert_slots; s->moe_members /= 2u ) {}
	if ( K3StreamBindPack(s, tensors, tensor_first, experts_per_layer, balances) != SPARK_STATUS_OK )
		{ k3_streamed_free(tensors); k3_streamed_free(s); return SPARK_STATUS_PARSE_ERROR; }
	LmPassModelLayout layout = {
		.tag = "sparkpipe_k3", .lazy_pack = lazy_pack, .own_pack_path = own_pack_path, .pack_file_bytes = module->pack.file_bytes,
		.device = dispatch->device, .rank = rank, .layers = K3_LAYERS, .row_align = K3_STREAMED_ROW_ALIGN,
		.hidden = K3_HIDDEN, .row_elements = K3_HIDDEN, .round_rows = SparkK3TpSequenceCapacity(dispatch->max_rows,
			dispatch->tp_degree),
		.tensors = tensors, .tensor_first = tensor_first, .experts_per_layer = experts_per_layer, .balances = balances,
		.vocab_offset = vocab_offset, .vocab_bytes = vocab_bytes, .vocab_rows = vocab_rows
	};
	SparkStatus status = LmPassCreate(&s->pass, cfg, &layout);
	k3_streamed_free(tensors);
	if ( status != SPARK_STATUS_OK ) { k3_streamed_free(s); return status; }
	if ( (status = K3StreamedBuffers(s)) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill resources failed status=%d (own pack %s, partner pack %s)\n", (int32_t)status,
			own_pack_path != 0 ? own_pack_path : "(none)", cfg->partner_pack_path);
		K3StreamedDestroy(s);
		return status;
	}
	fprintf(stderr, "sparkpipe_k3: streamed prefill node_rows=%u window=%" PRIu64 " (%u x dense %" PRIu64 " x %u ranks, %u x experts %" PRIu64 ") engine=%" PRIu64 ", "
		"expert down projections of %u shards at once, index %s, partner=%s\n",
		s->pass.node_rows, (uint64_t)s->pass.region_bytes, s->pass.config.dense_buffers,
			(uint64_t)s->pass.window.config.dense_capacity, K3_STREAMED_SHARDS,
		s->pass.config.expert_slots, (uint64_t)s->pass.window.config.expert_capacity, (uint64_t)s->pass.engine_bytes,
			s->moe_members,
		s->mla.index_fp8 != 0u ? "FP8 keys and queries (ue8m0 scales)" : "BF16", cfg->partner_pack_path);
	*out = s;
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedKeys(K3Streamed *s, uint64_t keys)
{
	const uint64_t older = (uint64_t)SparkKvShardGatherKeys(s->dispatch->buffers_host->kv_shard,
		(uint32_t)keys) * K3_GLOBAL_KV_SLOT_BYTES;
	const uint64_t block = keys < K3_STREAMED_KEY_BLOCK ? keys : K3_STREAMED_KEY_BLOCK;
	const uint64_t latent = keys * K3_GLOBAL_KV_SLOT_BYTES,
		expanded = block * K3_STREAMED_HEAD_KV_SLOT_BYTES(K3_STREAMED_HEADS);
	if ( keys <= s->key_capacity ) return SPARK_STATUS_OK;
	SparkGpuFree(s->mla_keys); s->mla_keys = 0; s->key_capacity = 0u;
	if ( K3GpuMalloc(&s->mla_keys, (size_t)(latent + expanded + older + 768u)) != SPARK_GPU_SUCCESS )
	{
		s->mla_keys = 0;
		fprintf(stderr, "sparkpipe_k3: streamed prefill key buffers for %" PRIu64 " keys (%" PRIu64 " bytes) do not fit\n", (uint64_t)keys, (uint64_t)(latent + expanded + older));
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	s->mla.latent_keys = s->mla_keys; s->mla.expanded = s->mla_keys + ((latent + 255u) & ~(uint64_t)255u);
	s->mla.older_send = s->mla.expanded + ((expanded + 255u) & ~(uint64_t)255u); s->mla.older_receive = s->mla.expanded;
	s->mla.older_capacity = expanded; s->mla.expanded_keys = (uint32_t)block; s->mla.key_block = K3_STREAMED_KEY_BLOCK;
	s->mla.key_capacity = (uint32_t)keys; s->key_capacity = keys;
	if ( s->dispatch->indexed != 0u )
	{
		const uint64_t pages = (keys + K3_GLOBAL_KV_PAGE_SLOTS - 1u) / K3_GLOBAL_KV_PAGE_SLOTS,
			score_floats = (uint64_t)s->mla.index_chunk * keys;
		const uint64_t fp8_vals = s->mla.index_fp8 != 0u ? (keys * K3_INDEX_DIM + 255u) & ~(uint64_t)255u : 0u;
		const uint64_t fp8_bytes = s->mla.index_fp8 != 0u ? fp8_vals + keys * sizeof(float) : 0u;
		SparkGpuFree(s->key_pages); SparkGpuFree(s->index_keys); SparkGpuFree(s->index_fp8); SparkGpuFree(s->index_scores);
		s->key_pages = 0; s->index_keys = s->index_fp8 = s->mla.index_full = s->mla.index_keys_fp8 = 0;
		s->index_scores = s->mla.index_scores = s->mla.index_key_scales = 0; s->mla.index_score_floats = 0u;
		if ( K3GpuMalloc(&s->key_pages, (size_t)pages * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			K3GpuMalloc(&s->index_keys, (size_t)(keys * K3_INDEX_KV_SLOT_BYTES)) != SPARK_GPU_SUCCESS ||
			(fp8_bytes != 0u && K3GpuMalloc(&s->index_fp8, (size_t)fp8_bytes) != SPARK_GPU_SUCCESS) ||
			K3GpuMalloc(&s->index_scores, (size_t)(score_floats * sizeof(float))) != SPARK_GPU_SUCCESS )
		{
			fprintf(stderr, "sparkpipe_k3: streamed prefill index buffers for %" PRIu64 " keys (%" PRIu64 " bytes) do not fit\n", (uint64_t)keys,
				(uint64_t)(keys * K3_INDEX_KV_SLOT_BYTES + fp8_bytes + score_floats * sizeof(float)));
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if ( fp8_bytes != 0u ) { s->mla.index_keys_fp8 = s->index_fp8; s->mla.index_key_scales = (float *)(s->index_fp8 + fp8_vals); }
		s->mla.index_full = s->index_keys; s->mla.index_scores = s->index_scores; s->mla.index_score_floats = score_floats;
		if ( K3Skl2_k3_identity_pages_256((uint32_t)((pages + 255u) / 256u), 1u, 1u, 0u, 1u, (SparkGpuStream)0,
			s->key_pages, (uint32_t)pages) != SPARK_GPU_SUCCESS ||
			SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->mla.key_pages = s->key_pages;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedShard(K3Streamed *s, uint32_t layer, uint32_t shard, uint8_t *const *rank_base,
	const uint8_t *block)
{
	if ( shard == s->pass.rank && s->pass.pool != 0 ) block = s->pass.pool + s->pass.ranges[layer].experts.offset;
	if ( SparkK3ShardWeights(&s->dispatch->weights[layer], s->module->pack.payload_base, s->bound[layer],
		&s->pass.ranges[layer], rank_base[shard], block, &s->shards[shard]) != SPARK_K3_DISPATCH_OK )
		{ fprintf(stderr, "sparkpipe_k3: streamed prefill cannot place shard %u of layer %u in the window\n", shard, layer); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedLayerOp(void *model, LmPass *p, uint32_t layer, uint64_t dense_item,
	uint64_t *expert_item, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	K3Streamed *s = (K3Streamed *)model;
	const uint32_t kind = K3_LAYER_KIND(layer), kda_index = layer - layer / 4u;
	uint8_t *rank_base[K3_STREAMED_SHARDS];
	const void *down_w[K3_STREAMED_SHARDS], *up_w[K3_STREAMED_SHARDS];
	SparkStatus status = LmPassDense(p, dense_item, rank_base);
	for ( uint32_t sh = 0u; sh < K3_STREAMED_SHARDS && status == SPARK_STATUS_OK; sh++ )
		status = K3StreamedShard(s, layer, sh, rank_base, p->region + p->window.expert_slot[0]);
	if ( status != SPARK_STATUS_OK ) return status;
	s->mla.own_marks = p->own_marks[layer];
	if ( kind != LM_LAYER_RECURRENT )
	{
		s->mla.store.pages = s->dispatch->mla_cache[layer / 4u]; s->mla.store.shard = s->dispatch->buffers_host->kv_shard;
		if ( s->dispatch->indexed != 0u ) { s->mla.index_store.pages = s->dispatch->index_cache[layer / 4u]; s->mla.index_store.shard = s->dispatch->buffers_host->kv_shard; }
	}
	if ( SparkGpuEventRecord(p->marks[layer][0], stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	status = LmPassCheck(p, K3StreamLayerAttn(K3_STREAMED_HEADS, &s->b, s->shards,
		kind == LM_LAYER_RECURRENT ? &s->states[(uint64_t)kda_index * K3_STREAMED_SHARDS] : 0, K3_STREAMED_SHARDS, &s->kda,
		kind != LM_LAYER_RECURRENT ? &s->mla : 0, &s->join, layer, s->partial, s->hidden_accumulator, rows, mps, stream), "attention", layer);
	if ( status != SPARK_STATUS_OK || SparkGpuEventRecord(p->marks[layer][1], stream) != SPARK_GPU_SUCCESS )
		return status != SPARK_STATUS_OK ? status : SPARK_STATUS_IO_ERROR;
	if ( layer < K3_FIRST_ROUTED_LAYER )
		status = LmPassCheck(p, K3StreamDenseMlp(&s->b, s->shards, K3_STREAMED_SHARDS, s->partial, s->hidden_accumulator, rows, mps, stream), "dense MLP", layer);
	else
	{
		status = LmPassCheck(p, K3StreamMoeBegin(&s->b, s->shards, K3_STREAMED_SHARDS, &s->join, s->latent_accumulator, rows, rows * K3_TOP_K, mps, stream), "router", layer);
		for ( uint32_t step = 0u; step < K3_STREAMED_SHARDS && status == SPARK_STATUS_OK; step++ )
		{
			const uint64_t item = (*expert_item)++;
			const uint32_t member = step % s->moe_members;
			const uint8_t *block = 0;
			uint32_t source = UINT32_MAX;
			if ( (status = LmPassExpert(p, item, &source, &block)) != SPARK_STATUS_OK ) return status;
			if ( (status = K3StreamedShard(s, layer, source, rank_base, block)) == SPARK_STATUS_OK )
			{
				up_w[member] = s->shards[source].expert_w1_weight; down_w[member] = s->shards[source].expert_w2_weight;
				status = LmPassCheck(p, K3StreamedMoeShard(&s->b, &s->shards[source], source, member, s->moe_members, K3_STREAMED_SHARDS), "experts", layer);
			}
			if ( status != SPARK_STATUS_OK || member + 1u < s->moe_members ) continue;
			status = LmPassCheck(p, K3StreamedMoeUp(&s->b, up_w, s->moe_members, rows * K3_TOP_K, stream), "expert up projection", layer);
			if ( status == SPARK_STATUS_OK )
				status = LmPassCheck(p, K3StreamedMoeDown(&s->b, down_w, s->moe_members, step + 1u == s->moe_members ? 1u : 0u, s->latent_accumulator, rows, rows * K3_TOP_K, stream),
					"expert down projection", layer);
			for ( uint64_t held = item + 1u - s->moe_members; held <= item && status == SPARK_STATUS_OK; held++ )
				status = LmPassReleaseExpert(p, held, stream);
		}
		if ( status == SPARK_STATUS_OK )
			status = LmPassCheck(p, K3StreamMoeEnd(&s->b, s->shards, K3_STREAMED_SHARDS, &s->join, s->latent_accumulator, rows, mps, stream), "expert combine", layer);
	}
	return (status == SPARK_STATUS_OK && SparkGpuEventRecord(p->marks[layer][2],
		stream) != SPARK_GPU_SUCCESS) ? SPARK_STATUS_IO_ERROR : status;
}

static inline SparkStatus K3StreamedStates(K3Streamed *s, uint32_t target, uint32_t to_slot, SparkGpuStream stream)
{
	const SparkK3Dispatch *d = s->dispatch;
	const uint64_t heads = d->kda_rank_heads, slot_bytes = K3_KDA_RANK_STATE_SLOT_BYTES(heads, 0u);
	const uint64_t qk = heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL, v = heads * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
	SparkGpuError err = SPARK_GPU_SUCCESS;
	for ( uint32_t layer = 0u; layer < K3_KDA_LAYER_COUNT && err == SPARK_GPU_SUCCESS && s->pass.round.status == SPARK_STATUS_OK; layer++ )
	{
		const uint64_t slot = (uint64_t)layer * d->sequences + target;
		const K3StreamedKdaState *mine = &s->states[(uint64_t)layer * K3_STREAMED_SHARDS + s->pass.rank],
			*first = &s->states[(uint64_t)layer * K3_STREAMED_SHARDS];
		uint8_t *const pool[4] = { d->kda_state_pool + slot * slot_bytes, (uint8_t *)(d->kda_q_window_pool + slot * qk),
			(uint8_t *)(d->kda_k_window_pool + slot * qk), (uint8_t *)(d->kda_v_window_pool + slot * v) };
		uint8_t *const kept[4] = { mine->state_pool, (uint8_t *)mine->q_window, (uint8_t *)mine->k_window,
			(uint8_t *)mine->v_window };
		uint8_t *const send[4] = { (uint8_t *)s->kda.summary_send, (uint8_t *)s->kda.tail_send,
			(uint8_t *)(s->kda.tail_send + qk), (uint8_t *)(s->kda.tail_send + 2u * qk) };
		const uint64_t bytes[4] = { slot_bytes, qk * sizeof(uint16_t), qk * sizeof(uint16_t), v * sizeof(uint16_t) };
		for ( uint32_t part = 0u; part < 4u && err == SPARK_GPU_SUCCESS; part++ )
			err = SparkGpuMemcpyAsync(to_slot != 0u ? pool[part] : send[part], to_slot != 0u ? kept[part] : pool[part],
				(size_t)bytes[part], SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream);
		if ( to_slot != 0u || err != SPARK_GPU_SUCCESS ) continue;
		LmPassRoundCall(&s->pass.round, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u,
			(uint32_t)(slot_bytes / 2u), s->kda.summary_send, first->state_pool);
		LmPassRoundCall(&s->pass.round, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u,
			(uint32_t)(2u * qk + v), s->kda.tail_send, first->q_window);
	}
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return s->pass.round.status;
}

static inline SparkStatus K3StreamedBeginOp(void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *req,
	uint64_t padded_keys, SparkGpuStream stream)
{
	K3Streamed *s = (K3Streamed *)model;
	(void)p;
	if ( req->sequence_slot >= s->dispatch->sequences || req->state_target >= s->dispatch->sequences )
	{
		fprintf(stderr, "sparkpipe_k3: streamed prefill takes at least one token for a known slot (got %u tokens, slot %u, state %u)\n", req->token_count, req->sequence_slot, req->state_target);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkStatus status = K3StreamedKeys(s, padded_keys);
	if ( status != SPARK_STATUS_OK ) return status;
	s->b.cache_shard.pages = s->dispatch->mla_cache[0]; s->b.route_fault = req->route_fault;
	return K3StreamedStates(s, req->state_target, 0u, stream);
}

static inline SparkStatus K3StreamedStepOp(void *model, LmPass *p, const LmPassStep *step, SparkGpuStream stream)
{
	K3Streamed *s = (K3Streamed *)model;
	uint32_t *small = p->host_staging;
	for ( uint32_t c = 0u; c <= K3_STREAMED_CHUNKS; c++ ) small[c] = c * (step->rows / K3_STREAMED_CHUNKS);
	small[K3_STREAMED_CHUNKS + 1u] = 0u; small[K3_STREAMED_CHUNKS + 2u] = step->rows;
	small[K3_STREAMED_CHUNKS + 3u] = 0u; small[K3_STREAMED_CHUNKS + 4u] = step->pass_rows;
	small[K3_STREAMED_CHUNKS + 5u] = (uint32_t)(step->base + step->pass_tokens);
	small[K3_STREAMED_CHUNKS + 6u] = (uint32_t)step->base; small[K3_STREAMED_CHUNKS + 7u] = step->sequence_slot;
	const struct { void *dst; const uint32_t *src; uint64_t bytes; } ups[] = {
		{ (void *)s->kda.chunk_row_begin, small, (K3_STREAMED_CHUNKS + 1u) * sizeof(uint32_t) },
		{ (void *)s->b.dense_row_offset, small + K3_STREAMED_CHUNKS + 1u, 2u * sizeof(uint32_t) },
		{ (void *)s->mla.pass_row_offset, small + K3_STREAMED_CHUNKS + 3u, 2u * sizeof(uint32_t) },
		{ (void *)s->mla.key_context, small + K3_STREAMED_CHUNKS + 5u, sizeof(uint32_t) },
		{ (void *)s->b.context_length, small + K3_STREAMED_CHUNKS + 5u, sizeof(uint32_t) },
		{ s->older_context_device + step->sequence_slot, small + K3_STREAMED_CHUNKS + 6u, sizeof(uint32_t) },
		{ (void *)s->mla.older_sequence, small + K3_STREAMED_CHUNKS + 7u, sizeof(uint32_t) },
		{ s->index_context_device != 0 ? s->index_context_device + step->sequence_slot : 0,
			small + K3_STREAMED_CHUNKS + 5u, sizeof(uint32_t) }
	};
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < sizeof(ups) / sizeof(ups[0]) && status == SPARK_STATUS_OK; i++ )
		if ( ups[i].dst != 0 ) status = LmPassUpload(ups[i].dst, ups[i].src, ups[i].bytes, stream);
	if ( status == SPARK_STATUS_OK && SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ) status = SPARK_STATUS_IO_ERROR;
	for ( uint32_t r = 0u; r < step->pass_rows && status == SPARK_STATUS_OK; r++ ) small[r] = step->sequence_slot;
	if ( status == SPARK_STATUS_OK ) status = LmPassUpload(s->store_sequence_device, small,
		(uint64_t)step->pass_rows * sizeof(uint32_t), stream);
	if ( status == SPARK_STATUS_OK && SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ) status = SPARK_STATUS_IO_ERROR;
	if ( status != SPARK_STATUS_OK ) return status;
	s->mla.pass_rows = step->pass_rows; s->mla.pass_tokens = s->kda.pass_tokens = (uint32_t)step->pass_tokens; s->mla.first_key = (uint32_t)step->base;
	return SPARK_STATUS_OK;
}

static inline uint64_t K3StreamedHelpCap(const void *m) { return ((const K3Streamed *)m)->mla.help_capacity; }
static inline void K3StreamedHelpSync(void *m,
	LmPass *p) { ((K3Streamed *)m)->mla.help = p->balance.help_active != 0u ? p->balance.help : 0; }
static inline uint16_t *K3StreamedHiddenOp(const void *m) { return ((const K3Streamed *)m)->b.hidden_bf16; }

static inline void K3StreamedReportOp(void *model, LmPass *p, uint32_t pass)
{
	float gpu[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, part;
	(void)model;
	for ( uint32_t l = 0u; l < K3_LAYERS; l++ )
	{
		if ( SparkGpuEventElapsedTime(&part, p->marks[l][0],
			p->marks[l][1]) == SPARK_GPU_SUCCESS ) gpu[K3_LAYER_KIND(l) == LM_LAYER_RECURRENT ? 1u : 0u] += part;
		if ( SparkGpuEventElapsedTime(&part, p->marks[l][1], p->marks[l][2]) == SPARK_GPU_SUCCESS ) gpu[2] += part;
		if ( l + 1u < K3_LAYERS && SparkGpuEventElapsedTime(&part, p->marks[l][2],
			p->marks[l + 1u][0]) == SPARK_GPU_SUCCESS ) gpu[3] += part;
	}
	fprintf(stderr, "sparkpipe_k3: streamed prefill pass %u GPU: MLA attention %.1f s, KDA attention %.1f s, MLP and experts %.1f s, between layers %.1f s\n",
		pass + 1u, gpu[0] / 1e3, gpu[1] / 1e3, gpu[2] / 1e3, gpu[3] / 1e3);
}

static inline SparkStatus K3StreamedEndOp(void *m, LmPass *p, const SparkStageRunnerStreamedPrefill *req,
	SparkGpuStream s)
{
	(void)p;
	return K3StreamedStates((K3Streamed *)m, req->state_target, 1u, s);
}

static const LmPassModelOps kK3StreamedOps = {
	K3StreamedBeginOp, K3StreamedStepOp, K3StreamedHelpCap, K3StreamedHelpSync,
	K3StreamedHiddenOp, K3StreamedLayerOp, K3StreamedReportOp, K3StreamedEndOp
};

static inline SparkStatus K3StreamedRun(K3Streamed *s, const SparkStageRunnerStreamedPrefill *req,
	const SparkStageRunnerServices *services, SparkGpuStream stream)
{
	return LmPassRunC(&s->pass, &kK3StreamedOps, s, req, services, stream);
}
