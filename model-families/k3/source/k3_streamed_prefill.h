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

K3_STATIC_ASSERT(K3_STREAMED_ROW_ALIGN % K3_STREAMED_CHUNKS == 0u &&
	K3_STREAMED_SHARDS <= LM_CELL_MMA_MAX_SEGMENTS && K3_LAYERS <= LM_PASS_MAX_LAYERS, "k3 streamed");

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

static inline void *k3_streamed_alloc(size_t n, size_t sz)
{
	return calloc(n, sz);
}

static inline void k3_streamed_free(void *ptr)
{
	free(ptr);
}

static inline void K3StreamedDestroy(K3Streamed *s)
{
	if ( !s )
		return;
	void *g[] = { s->mla_keys, s->key_pages, s->index_keys, s->index_fp8, s->index_scores };
	for ( uint32_t i = 0u; i < 5u; ++i )
		SparkGpuFree(g[i]);
	LmPassDestroy(&s->pass);
	k3_streamed_free(s);
}

typedef struct K3StreamPlan
{
	uint64_t rows, pass, heads, sf, tail;
} K3StreamPlan;

#define K3_PA(d, T, n) ((d) = LM_PASS_ALLOC(p, T, (n)))
#define K3_B16(f, n) (b->f = LM_PASS_ALLOC(p, uint16_t, (n)))
#define K3_B32(f, n) (b->f = LM_PASS_ALLOC(p, uint32_t, (n)))
#define K3_BF(f, n) (b->f = LM_PASS_ALLOC(p, float, (n)))
#define K3_K16(f, n) (s->kda.f = LM_PASS_ALLOC(p, uint16_t, (n)))
#define K3_KF(f, n) (s->kda.f = LM_PASS_ALLOC(p, float, (n)))
#define K3_M16(f, n) (s->mla.f = LM_PASS_ALLOC(p, uint16_t, (n)))
#define K3_M32(f, n) (s->mla.f = LM_PASS_ALLOC(p, uint32_t, (n)))
#define K3_AM(f, T, n) (s->mla.f = LM_PASS_ALLOC(p, T, (n)))
#define K3_AK(f, T, n) (s->kda.f = LM_PASS_ALLOC(p, T, (n)))

static inline void K3StreamBufScratch(K3Streamed *s, const K3StreamPlan *pl)
{
	LmPass *p = &s->pass;
	const SparkK3ScratchWidths *w = &s->dispatch->widths;
	const K3LayerBuffers *own = s->dispatch->buffers_host;
	uint64_t r = pl->rows, mw = (uint64_t)K3_TOP_K * s->moe_members * own->expert_w2_input;
	K3LayerBuffers *b = &s->b;
	K3_B16(hidden_bf16, r * K3_HIDDEN);
	K3_B16(normed_bf16, r * K3_HIDDEN);
	K3_B16(fused_qkvb_bf16, r * w->qkvb);
	K3_B16(query_bf16, r * w->query);
	K3_B16(key_bf16, r * w->key);
	K3_B16(value_bf16, r * w->value);
	K3_B16(gate_bf16, r * w->gate);
	K3_B16(decay_logit_bf16, r * w->decay);
	K3_B16(latent_bf16, r * w->latent);
	K3_B16(kv_slot_bf16, r * K3_MLA_KV_A_DIM);
	K3_B16(attention_out_bf16, r * w->attention_out);
	K3_B16(shared_out_bf16, r * K3_HIDDEN);
	K3_B16(attnres_bank_bf16, (uint64_t)K3_ATTNRES_MAX_SOURCES * r * K3_HIDDEN);
	K3_B16(attnres_partial_bf16, r * K3_HIDDEN);
	K3_B16(kda_beta_logit, r * K3_KDA_HEADS);
	K3_BF(kda_write_gate_out, r * K3_KDA_HEADS);
	K3_B16(gate_up_bf16, r * w->gate_up);
	K3_B16(intermediate_bf16, r * (w->intermediate > mw ? w->intermediate : mw));
	K3_BF(kda_retention, r * w->retention);
	K3_BF(router_logits, r * K3_EXPERTS);
	K3_BF(attnres_score_f32, r * K3_ATTNRES_MAX_SOURCES);
	K3_B16(latent_full_bf16, r * K3_ROUTED_EXPERT_HIDDEN);
	K3_B16(shared_mid_bf16, r * w->shared_mid);
	K3_B32(route_expert, r * K3_TOP_K);
	K3_B32(route_packed_row, r * K3_TOP_K);
	K3_B32(route_source_token, r * K3_TOP_K);
	K3_BF(route_weight, r * K3_TOP_K);
}

static inline void K3StreamBufExch(K3Streamed *s, const K3StreamPlan *pl)
{
	LmPass *p = &s->pass;
	uint64_t r = pl->rows, h = pl->heads, sf = pl->sf;
	memset(&s->kda, 0, sizeof(s->kda));
	s->kda.node = p->rank;
	s->kda.nodes = K3_STREAMED_SHARDS;
	s->kda.chunks = K3_STREAMED_CHUNKS;
	K3_AK(chunk_row_begin, uint32_t, K3_STREAMED_CHUNKS + 1u);
	K3_AK(chunk_slots, uint32_t, K3_STREAMED_CHUNKS);
	K3_K16(tail_send, pl->tail);
	K3_K16(tails, (uint64_t)K3_STREAMED_SHARDS * pl->tail);
	K3_KF(summary_send, 2u * sf);
	K3_KF(summaries, (uint64_t)K3_STREAMED_SHARDS * 2u * sf);
	K3_KF(ends, K3_STREAMED_CHUNKS * sf);
	K3_KF(transforms, K3_STREAMED_CHUNKS * sf);
	K3_KF(incoming, K3_STREAMED_CHUNKS * sf);
	K3_KF(running, 2u * sf);
	K3_K16(q_windows, K3_STREAMED_CHUNKS * h * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	K3_K16(k_windows, K3_STREAMED_CHUNKS * h * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL);
	K3_K16(v_windows, K3_STREAMED_CHUNKS * h * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL);
	K3_K16(zeros, r * h * K3_KDA_VALUE_DIM);
	K3_K16(scratch, r * h * K3_KDA_VALUE_DIM);
	s->kda.collective = LmPassRound;
	s->kda.context = &p->round;
}

static inline void K3StreamBufMla(K3Streamed *s, const K3StreamPlan *pl)
{
	LmPass *p = &s->pass;
	uint64_t ps = pl->pass, rec = LmGqaShardRecordFloats(K3_STREAMED_HEADS, K3_V_HEAD_DIM, 1u);
	uint64_t vw = K3_STREAMED_HEADS * K3_V_HEAD_DIM;
	memset(&s->mla, 0, sizeof(s->mla));
	s->mla.index_fp8 = s->index_codec_fp8;
	s->mla.node = p->rank;
	s->mla.nodes = K3_STREAMED_SHARDS;
	K3_M16(q_latents, ps * K3_Q_LORA_RANK);
	K3_M16(query, ps * K3_STREAMED_HEADS * K3_MHA_QK);
	K3_AM(partials, float, ps * rec);
	K3_AM(running, float, ps * rec);
	K3_M16(merged, ps * vw);
	K3_M16(value_send, ps * vw);
	K3_M16(values, ps * vw);
	K3_M16(help_values, (ps / 4u) * vw);
	s->mla.help_capacity = ps / 4u;
	s->mla.pass_positions = p->pass_positions;
	K3_M32(pass_sequence_of_row, ps);
	K3_M32(pass_row_offset, 2u);
	K3_M32(pass_tile_prefix, 2u);
	K3_M32(key_offset, s->dispatch->sequences);
	K3_M32(key_context, 1u);
	s->mla.store_sequence_of_row = K3_PA(s->store_sequence_device, uint32_t, ps);
	K3_M32(older_sequence, 1u);
	s->mla.older_offset = s->mla.key_offset;
	s->mla.older_context = K3_PA(s->older_context_device, uint32_t, s->dispatch->sequences);
	s->mla.collective = LmPassRound;
	s->mla.context = &p->round;
}

static inline void K3StreamBufIdx(K3Streamed *s, const K3StreamPlan *pl)
{
	LmPass *p = &s->pass;
	uint64_t r = pl->rows, ps = pl->pass, words = LmIndexSelectBitmapWords(K3_MAX_CONTEXT);
	uint64_t ck = r < K3_STREAMED_INDEX_CHUNK_ROWS ? r : K3_STREAMED_INDEX_CHUNK_ROWS;
	uint64_t sr = ps < K3_STREAMED_SPARSE_ROWS ? ps : K3_STREAMED_SPARSE_ROWS;
	K3_M16(index_local, r * K3_INDEX_DIM);
	K3_M16(index_heads_local, r * K3_INDEX_HEADS);
	K3_M16(index_heads, ps * K3_INDEX_HEADS);
	K3_M16(index_query, ck * K3_INDEX_QUERY);
	if ( s->mla.index_fp8 ) {
		K3_PA(s->mla.index_query_fp8, uint8_t, ck * K3_INDEX_QUERY);
		K3_PA(s->mla.index_weights, float, ck * K3_INDEX_HEADS);
	}
	K3_AM(index_send, K3IndexCandidate, ck * K3_INDEX_TOPK);
	K3_M32(index_bitmaps, ck * 2u * words);
	s->mla.index_bitmap_words = (uint32_t)words;
	K3_M32(index_selected_local, r * K3_INDEX_TOPK);
	s->mla.index_error = (LmFrameError *)LM_PASS_ALLOC(p, uint8_t, sizeof(LmFrameError));
	s->mla.index_context = K3_PA(s->index_context_device, uint32_t, s->dispatch->sequences);
	s->mla.index_chunk = (uint32_t)ck;
	K3_M32(zero_rows, ps);
	s->mla.key_error = (LmKvAccessError *)LM_PASS_ALLOC(p, uint8_t, sizeof(LmKvAccessError));
	s->mla.sparse_rows = (uint32_t)sr;
	K3_M16(sparse_query, sr * K3_MLA_HEADS * K3_MLA_KV_A_DIM);
	K3_AM(sparse_partials, float, sr * K3_MLA_HEADS * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK));
	K3_M16(sparse_latent, sr * K3_MLA_HEADS * K3_KV_LORA_RANK);
	K3_M16(sparse_slice, sr * K3_STREAMED_HEADS * K3_MLA_KV_A_DIM);
}

static inline SparkStatus K3StreamBufEnd(K3Streamed *s, const K3StreamPlan *pl)
{
	LmPass *p = &s->pass;
	uint64_t ns = (uint64_t)K3_KDA_LAYER_COUNT * K3_STREAMED_SHARDS;
	uint8_t *sm = LM_PASS_ALLOC(p, uint8_t, ns * pl->sf * sizeof(float));
	uint16_t *wm = LM_PASS_ALLOC(p, uint16_t, ns * pl->tail);
	if ( s->dispatch->indexed )
		K3StreamBufIdx(s, pl);
	uint32_t bad = p->allocation_count == LM_PASS_MAX_ALLOCATIONS || !sm || !wm;
	if ( bad || !s->mla.older_context || !s->mla.help_values )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < p->allocation_count; i++ )
		if ( !p->allocations[i] )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < ns; i++ ) {
		uint64_t qk = pl->heads * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL;
		s->states[i].state_pool = sm + (uint64_t)i * pl->sf * sizeof(float);
		s->states[i].q_window = wm + (uint64_t)i * pl->tail;
		s->states[i].k_window = s->states[i].q_window + qk;
		s->states[i].v_window = s->states[i].k_window + qk;
	}
	for ( uint32_t c = 0u; c < K3_STREAMED_CHUNKS; c++ )
		p->host_staging[c] = c;
	if ( SparkGpuMemcpy((void *)s->kda.chunk_slots, p->host_staging,
			K3_STREAMED_CHUNKS * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedBuffers(K3Streamed *s)
{
	LmPass *p = &s->pass;
	const K3LayerBuffers *own = s->dispatch->buffers_host;
	uint64_t r = p->node_rows, h = own->kda_heads_rank;
	const K3StreamPlan pl = { r, (uint64_t)K3_STREAMED_SHARDS * r, h,
		h * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM,
		(2u * h * K3_KDA_KEY_DIM + h * K3_KDA_VALUE_DIM) * K3_KDA_CONV_KERNEL };
	uint64_t kw = K3_STREAMED_SHARDS * h * K3_KDA_VALUE_DIM;
	uint64_t jc = K3_MLA_HEADS * K3_V_HEAD_DIM > kw ? K3_MLA_HEADS * K3_V_HEAD_DIM : kw;
	K3LayerBuffers *b = &s->b;
	memset(b, 0, sizeof(*b));
	memcpy((char *)b + offsetof(K3LayerBuffers, kda_qkvb_rows),
		(const char *)own + offsetof(K3LayerBuffers, kda_qkvb_rows), 18u * sizeof(uint32_t));
	b->tp_sharded = b->kv_shard.degree = b->kv_shard.grain = 1u;
	b->cache_shard.pages = s->dispatch->mla_cache[0];
	b->cache_shard.shard = b->kv_shard;
	K3StreamBufScratch(s, &pl);

	K3_B32(group_row_offset, K3_EXPERTS + 1u);
	K3_B32(group_tile_prefix_w1, K3_EXPERTS + 1u);
	K3_B32(group_tile_prefix_w2, K3_EXPERTS + 1u);
	K3_B32(dense_row_offset, 2u);
	K3_B32(dense_tile_prefix, 2u);
	K3_B32(sequence_of_row, r);
	b->positions = p->positions;
	K3_B32(context_length, 1u);
	K3_PA(s->partial, uint16_t, r * K3_HIDDEN);
	K3_PA(s->hidden_accumulator, float, r * K3_HIDDEN);
	K3_PA(s->latent_accumulator, float, r * K3_ROUTED_EXPERT_HIDDEN);
	s->join.weight_capacity = (uint64_t)K3_HIDDEN * (jc > K3_ROUTED_EXPERT_HIDDEN ? jc : K3_ROUTED_EXPERT_HIDDEN);
	s->join.activation_capacity = r * jc;
	K3_PA(s->join.weight, uint16_t, s->join.weight_capacity);
	K3_PA(s->join.activation, uint16_t, s->join.activation_capacity);
	K3StreamBufExch(s, &pl);
	K3StreamBufMla(s, &pl);
	return K3StreamBufEnd(s, &pl);
}
#undef K3_PA
#undef K3_B16
#undef K3_B32
#undef K3_BF
#undef K3_K16
#undef K3_KF
#undef K3_M16
#undef K3_M32
#undef K3_AK
#undef K3_AM

static inline uint32_t K3StreamedExpertTensor(const char *name)
{
	size_t n = strlen(name);
	if ( n < 16u ) return 0u;
	return !strcmp(name + n - 16u, "expert_w1_weight") || !strcmp(name + n - 16u, "expert_w2_weight");
}

static inline SparkStatus K3StreamBindPack(
		K3Streamed *s, LmPassTensor *tensors, uint32_t *tf, uint32_t *ep, uint32_t *bal)
{
	const SparkK3ModuleState *m = s->module;
	uint32_t cnt = 0u;
	for ( uint32_t l = 0u; l < K3_LAYERS; l++ ) {
		for ( uint32_t i = 0u; i < m->bound_count && !s->bound[l]; i++ )
			if ( m->bound[i].layer_index == l )
				s->bound[l] = &m->bound[i];
		tf[l] = cnt;
		ep[l] = l >= K3_FIRST_ROUTED_LAYER ? K3_STREAMED_SHARDS : 0u;
		bal[l] = K3_LAYER_KIND(l) != LM_LAYER_RECURRENT;
		if ( !s->bound[l] || s->bound[l]->tensor_count > SPARK_K3_BIND_MAX_NAMES )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		for ( uint32_t i = 0u; i < s->bound[l]->tensor_count; i++, cnt++ ) {
			const SparkK3BoundTensor *bt = &s->bound[l]->tensors[i];
			tensors[cnt] = (LmPassTensor){ m->pack.payload_base + bt->entry.payload_offset,
				bt->entry.bytes, K3StreamedExpertTensor(bt->name), 0u };
		}
	}
	tf[K3_LAYERS] = cnt;
	return SPARK_STATUS_OK;
}

typedef struct K3StreamCreateArgs
{
	const SparkStageRunnerStreamedPrefillConfig *cfg;
	SparkK3Dispatch *dispatch;
	const SparkK3ModuleState *module;
	const char *own_pack_path;
	SparkWeightdLazyPack *lazy_pack;
	uint32_t rank, vocab_rows;
	uint64_t vocab_offset, vocab_bytes;
} K3StreamCreateArgs;

static inline uint32_t K3StreamCfgOk(const K3StreamCreateArgs *a)
{
	const SparkK3Dispatch *d = a->dispatch;
	if ( !a->cfg->node_rows || a->cfg->node_rows % K3_STREAMED_ROW_ALIGN || d->tp_degree != K3_STREAMED_SHARDS )
		return 0u;
	if ( d->first_layer || d->layer_count != K3_LAYERS || d->kda_count != K3_KDA_LAYER_COUNT )
		return 0u;
	if ( !d->mla_count || !d->buffers_host || d->buffers_host->kv_shard.degree != K3_STREAMED_SHARDS )
		return 0u;
	return a->vocab_bytes && a->vocab_rows && a->vocab_rows * K3_STREAMED_SHARDS == K3_VOCAB;
}

static inline SparkStatus K3StreamedCreate(const K3StreamCreateArgs *a, K3Streamed **out)
{
	uint32_t tf[K3_LAYERS + 1u], ep[K3_LAYERS], bal[K3_LAYERS];
	*out = 0;
	if ( !K3StreamCfgOk(a) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	K3Streamed *s = k3_streamed_alloc(1u, sizeof(K3Streamed));
	LmPassTensor *ts = s ? (LmPassTensor *)k3_streamed_alloc(
		(size_t)K3_LAYERS * SPARK_K3_BIND_MAX_NAMES + 1u, sizeof(LmPassTensor)) : 0;
	if ( !s || !ts ) {
		k3_streamed_free(ts);
		k3_streamed_free(s);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	s->dispatch = a->dispatch;
	s->module = a->module;
	s->index_codec_fp8 = a->cfg->index_fp8 && a->dispatch->indexed;
	s->moe_members = K3_STREAMED_SHARDS;
	while ( s->moe_members > 1u && 2u * s->moe_members > a->cfg->expert_slots )
		s->moe_members /= 2u;
	if ( K3StreamBindPack(s, ts, tf, ep, bal) ) {
		k3_streamed_free(ts);
		k3_streamed_free(s);
		return SPARK_STATUS_PARSE_ERROR;
	}
	LmPassModelLayout ly = {
		.tag = "sparkpipe_k3", .lazy_pack = a->lazy_pack, .own_pack_path = a->own_pack_path,
		.pack_file_bytes = a->module->pack.file_bytes, .device = a->dispatch->device, .rank = a->rank,
		.layers = K3_LAYERS, .row_align = K3_STREAMED_ROW_ALIGN, .hidden = K3_HIDDEN, .row_elements = K3_HIDDEN,
		.round_rows = SparkK3TpSequenceCapacity(a->dispatch->max_rows, a->dispatch->tp_degree),
		.tensors = ts, .tensor_first = tf, .experts_per_layer = ep, .balances = bal,
		.vocab_offset = a->vocab_offset, .vocab_bytes = a->vocab_bytes, .vocab_rows = a->vocab_rows
	};
	SparkStatus st = LmPassCreate(&s->pass, a->cfg, &ly);
	k3_streamed_free(ts);
	if ( st ) {
		k3_streamed_free(s);
		return st;
	}
	st = K3StreamedBuffers(s);
	if ( st ) {
		K3StreamedDestroy(s);
		return st;
	}
	*out = s;
	return SPARK_STATUS_OK;
}
#define K3StreamedCreate(cfg, d, m, opp, lp, rk, vo, vb, vr, out) \
	(K3StreamedCreate)(&(const K3StreamCreateArgs){ (cfg), (d), (m), (opp), (lp), (rk), (vr), (vo), (vb) }, (out))

static inline SparkStatus K3StreamedIdxKeys(K3Streamed *s, uint64_t keys)
{
	uint64_t pg = (keys + K3_GLOBAL_KV_PAGE_SLOTS - 1u) / K3_GLOBAL_KV_PAGE_SLOTS;
	uint64_t sf = (uint64_t)s->mla.index_chunk * keys;
	uint64_t fv = s->mla.index_fp8 ? (keys * K3_INDEX_DIM + 255u) & ~(uint64_t)255u : 0u;
	uint64_t fb = s->mla.index_fp8 ? fv + keys * sizeof(float) : 0u;
	void *old[] = { s->key_pages, s->index_keys, s->index_fp8, s->index_scores };
	for ( uint32_t i = 0u; i < 4u; ++i )
		SparkGpuFree(old[i]);
	s->key_pages = 0;
	s->index_keys = s->index_fp8 = s->mla.index_full = s->mla.index_keys_fp8 = 0;
	s->index_scores = s->mla.index_scores = s->mla.index_key_scales = 0;
	s->mla.index_score_floats = 0u;
	uint32_t ok_a = K3GpuMalloc(&s->key_pages, (size_t)pg * sizeof(uint32_t)) == 0
		&& K3GpuMalloc(&s->index_keys, (size_t)(keys * K3_INDEX_KV_SLOT_BYTES)) == 0;
	uint32_t ok_b = (!fb || K3GpuMalloc(&s->index_fp8, (size_t)fb) == 0)
		&& K3GpuMalloc(&s->index_scores, (size_t)(sf * sizeof(float))) == 0;
	if ( !ok_a || !ok_b ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( fb ) {
		s->mla.index_keys_fp8 = s->index_fp8;
		s->mla.index_key_scales = (float *)(s->index_fp8 + fv);
	}
	s->mla.index_full = s->index_keys;
	s->mla.index_scores = s->index_scores;
	s->mla.index_score_floats = sf;
	if ( K3Skl2_k3_identity_pages_256((uint32_t)((pg + 255u) / 256u), 1u, 1u, 0u, 1u,
			0, s->key_pages, (uint32_t)pg) ||
			SparkGpuDeviceSynchronize() )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->mla.key_pages = s->key_pages;
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedKeys(K3Streamed *s, uint64_t keys)
{
	if ( keys <= s->key_capacity ) return SPARK_STATUS_OK;
	uint64_t old = (uint64_t)SparkKvShardGatherKeys(
		s->dispatch->buffers_host->kv_shard, (uint32_t)keys) * K3_GLOBAL_KV_SLOT_BYTES;
	uint64_t blk = keys < K3_STREAMED_KEY_BLOCK ? keys : K3_STREAMED_KEY_BLOCK;
	uint64_t lat = keys * K3_GLOBAL_KV_SLOT_BYTES;
	uint64_t exp = blk * K3_STREAMED_HEAD_KV_SLOT_BYTES(K3_STREAMED_HEADS);
	SparkGpuFree(s->mla_keys);
	s->mla_keys = 0;
	s->key_capacity = 0u;
	if ( K3GpuMalloc(&s->mla_keys, (size_t)(lat + exp + old + 768u)) ) {
		s->mla_keys = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	s->mla.latent_keys = s->mla_keys;
	s->mla.expanded = s->mla_keys + ((lat + 255u) & ~(uint64_t)255u);
	s->mla.older_send = s->mla.expanded + ((exp + 255u) & ~(uint64_t)255u);
	s->mla.older_receive = s->mla.expanded;
	s->mla.older_capacity = exp;
	s->mla.expanded_keys = (uint32_t)blk;
	s->mla.key_block = K3_STREAMED_KEY_BLOCK;
	s->mla.key_capacity = (uint32_t)keys;
	s->key_capacity = keys;
	return s->dispatch->indexed ? K3StreamedIdxKeys(s, keys) : SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedShard(
		K3Streamed *s, uint32_t layer, uint32_t shard, uint8_t *const *rank_base, const uint8_t *block)
{
	if ( shard == s->pass.rank && s->pass.pool )
		block = s->pass.pool + s->pass.ranges[layer].experts.offset;
	if ( SparkK3ShardWeights(&s->dispatch->weights[layer], s->module->pack.payload_base,
			s->bound[layer], &s->pass.ranges[layer], rank_base[shard], block, &s->shards[shard]) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedLayerMoe(K3Streamed *s, const LmPassLayerArgs *la, uint8_t *const *rb)
{
	LmPass *p = la->pass;
	uint32_t ly = la->layer, r = la->rows, pk = r * K3_TOP_K;
	const void *dw[K3_STREAMED_SHARDS], *uw[K3_STREAMED_SHARDS];
	SparkStatus st = LmPassCheck(p, K3StreamMoeBegin(&s->b, s->shards, K3_STREAMED_SHARDS,
		&s->join, s->latent_accumulator, r, pk, la->mps, la->stream), "router", ly);
	for ( uint32_t step = 0u; step < K3_STREAMED_SHARDS && st == 0; step++ ) {
		uint64_t item = (*la->expert_item)++;
		uint32_t mem = step % s->moe_members;
		const uint8_t *blk = 0;
		uint32_t src = UINT32_MAX;
		st = LmPassExpert(p, item, &src, &blk);
		if ( st ) return st;
		st = K3StreamedShard(s, ly, src, rb, blk);
		if ( st == 0 ) {
			uw[mem] = s->shards[src].expert_w1_weight;
			dw[mem] = s->shards[src].expert_w2_weight;
			st = LmPassCheck(p, K3StreamedMoeShard(&s->b, &s->shards[src],
				src, mem, s->moe_members, K3_STREAMED_SHARDS), "experts", ly);
		}
		if ( st || mem + 1u < s->moe_members ) continue;
		st = LmPassCheck(p, K3StreamedMoeUp(&s->b, uw, s->moe_members, pk, la->stream), "expert up", ly);
		if ( st == 0 )
			st = LmPassCheck(p, K3StreamedMoeDown(&s->b, dw, s->moe_members,
				step + 1u == s->moe_members, s->latent_accumulator, r, pk, la->stream), "expert down", ly);
		for ( uint64_t h = item + 1u - s->moe_members; h <= item && st == 0; h++ )
			st = LmPassReleaseExpert(p, h, la->stream);
	}
	return st == 0 ? LmPassCheck(p, K3StreamMoeEnd(&s->b, s->shards,
		K3_STREAMED_SHARDS, &s->join, s->latent_accumulator, r, la->mps, la->stream), "expert combine", ly) : st;
}

static inline SparkStatus K3StreamedLayerOp(const LmPassLayerArgs *la)
{
	K3Streamed *s = la->model;
	LmPass *p = la->pass;
	uint32_t ly = la->layer, kind = K3_LAYER_KIND(ly), ki = ly - ly / 4u;
	uint8_t *rb[K3_STREAMED_SHARDS];
	SparkStatus st = LmPassDense(p, la->dense_item, rb);
	for ( uint32_t sh = 0u; sh < K3_STREAMED_SHARDS && st == 0; sh++ )
		st = K3StreamedShard(s, ly, sh, rb, p->region + p->window.expert_slot[0]);
	if ( st ) return st;
	s->mla.own_marks = p->own_marks[ly];
	SparkKvShard shd = s->dispatch->buffers_host->kv_shard;
	if ( kind != LM_LAYER_RECURRENT ) {
		s->mla.store = (LmKvShardView){ .pages = s->dispatch->mla_cache[ly / 4u], .shard = shd };
		if ( s->dispatch->indexed )
			s->mla.index_store = (LmKvShardView){ .pages = s->dispatch->index_cache[ly / 4u], .shard = shd };
	}
	if ( SparkGpuEventRecord(p->marks[ly][0], la->stream) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	st = LmPassCheck(p, K3StreamLayerAttn(K3_STREAMED_HEADS, &s->b, s->shards,
		kind == LM_LAYER_RECURRENT ? &s->states[(uint64_t)ki * K3_STREAMED_SHARDS] : 0,
		K3_STREAMED_SHARDS, &s->kda, kind != LM_LAYER_RECURRENT ? &s->mla : 0, &s->join,
		ly, s->partial, s->hidden_accumulator, la->rows, la->mps, la->stream), "attention", ly);
	if ( st || SparkGpuEventRecord(p->marks[ly][1], la->stream) )
		return st ? st : SPARK_STATUS_IO_ERROR;
	st = ly < K3_FIRST_ROUTED_LAYER
		? LmPassCheck(p, K3StreamDenseMlp(&s->b, s->shards, K3_STREAMED_SHARDS,
			s->partial, s->hidden_accumulator, la->rows, la->mps, la->stream), "dense MLP", ly)
		: K3StreamedLayerMoe(s, la, rb);
	return (st == 0 && SparkGpuEventRecord(p->marks[ly][2], la->stream))
		? SPARK_STATUS_IO_ERROR : st;
}

static inline SparkGpuError K3StreamStateLayer(
		K3Streamed *s, uint32_t l, uint32_t target, uint32_t to_slot, SparkGpuStream stream)
{
	const SparkK3Dispatch *d = s->dispatch;
	uint64_t h = d->kda_rank_heads, sb = K3_KDA_RANK_STATE_SLOT_BYTES(h, 0u);
	uint64_t qk = h * K3_KDA_KEY_DIM * K3_KDA_CONV_KERNEL, v = h * K3_KDA_VALUE_DIM * K3_KDA_CONV_KERNEL;
	uint64_t sl = (uint64_t)l * d->sequences + target;
	const K3StreamedKdaState *first = &s->states[(uint64_t)l * K3_STREAMED_SHARDS], *mine = first + s->pass.rank;
	void *const pool[4] = { d->kda_state_pool + sl * sb, d->kda_q_window_pool + sl * qk,
		d->kda_k_window_pool + sl * qk, d->kda_v_window_pool + sl * v };
	void *const kept[4] = { mine->state_pool, mine->q_window, mine->k_window, mine->v_window };
	void *const send[4] = { s->kda.summary_send, s->kda.tail_send,
		s->kda.tail_send + qk, s->kda.tail_send + 2u * qk };
	size_t bytes[4] = { sb, qk * sizeof(uint16_t), qk * sizeof(uint16_t), v * sizeof(uint16_t) };
	SparkGpuError err = SPARK_GPU_SUCCESS;
	for ( uint32_t pt = 0u; pt < 4u && err == 0; pt++ )
		err = SparkGpuMemcpyAsync(to_slot ? pool[pt] : send[pt], to_slot ? kept[pt] : pool[pt],
			bytes[pt], SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream);
	if ( !to_slot && err == 0 ) {
		uint32_t ag = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
		LmPassRoundCall(&s->pass.round, stream, ag, 1u, (uint32_t)(sb / 2u), s->kda.summary_send, first->state_pool);
		LmPassRoundCall(&s->pass.round, stream, ag, 1u, (uint32_t)(2u * qk + v), s->kda.tail_send, first->q_window);
	}
	return err;
}

static inline SparkStatus K3StreamedStates(K3Streamed *s, uint32_t target, uint32_t to_slot, SparkGpuStream stream)
{
	SparkGpuError err = SPARK_GPU_SUCCESS;
	for ( uint32_t l = 0u; l < K3_KDA_LAYER_COUNT && !err && !s->pass.round.status; l++ )
		err = K3StreamStateLayer(s, l, target, to_slot, stream);
	if ( err ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return s->pass.round.status;
}

static inline SparkStatus K3StreamedBeginOp(
		void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *req, uint64_t padded_keys, SparkGpuStream stream)
{
	K3Streamed *s = model;
	(void)p;
	if ( req->sequence_slot >= s->dispatch->sequences || req->state_target >= s->dispatch->sequences )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = K3StreamedKeys(s, padded_keys);
	if ( st ) return st;
	s->b.cache_shard.pages = s->dispatch->mla_cache[0];
	s->b.route_fault = req->route_fault;
	return K3StreamedStates(s, req->state_target, 0u, stream);
}

static inline SparkStatus K3StreamedStepStore(
		K3Streamed *s, uint32_t *sm, const LmPassStep *step, SparkGpuStream stream)
{
	for ( uint32_t r = 0u; r < step->pass_rows; r++ )
		sm[r] = step->sequence_slot;
	SparkStatus st = LmPassUpload(s->store_sequence_device, sm, (uint64_t)step->pass_rows * sizeof(uint32_t), stream);
	if ( st == 0 && SparkGpuStreamSynchronize(stream) )
		return SPARK_STATUS_IO_ERROR;
	if ( st ) return st;
	s->mla.pass_rows = step->pass_rows;
	s->mla.pass_tokens = s->kda.pass_tokens = (uint32_t)step->pass_tokens;
	s->mla.first_key = (uint32_t)step->base;
	return SPARK_STATUS_OK;
}

static inline SparkStatus K3StreamedStepOp(void *model, LmPass *p, const LmPassStep *step, SparkGpuStream stream)
{
	K3Streamed *s = model;
	uint32_t *sm = p->host_staging;
	uint32_t k = K3_STREAMED_CHUNKS, sl = step->sequence_slot;
	for ( uint32_t c = 0u; c <= k; c++ )
		sm[c] = c * (step->rows / k);
	sm[k + 1u] = 0u;
	sm[k + 2u] = step->rows;
	sm[k + 3u] = 0u;
	sm[k + 4u] = step->pass_rows;
	sm[k + 5u] = (uint32_t)(step->base + step->pass_tokens);
	sm[k + 6u] = (uint32_t)step->base;
	sm[k + 7u] = sl;
	void *const dst[8] = {
		(void *)s->kda.chunk_row_begin, (void *)s->b.dense_row_offset, (void *)s->mla.pass_row_offset,
		(void *)s->mla.key_context, (void *)s->b.context_length, s->older_context_device + sl,
		(void *)s->mla.older_sequence, s->index_context_device ? s->index_context_device + sl : 0
	};
	const uint8_t off[8] = { 0u, k + 1u, k + 3u, k + 5u, k + 5u, k + 6u, k + 7u, k + 5u };
	const uint8_t cnt[8] = { k + 1u, 2u, 2u, 1u, 1u, 1u, 1u, 1u };
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < 8u && st == 0; i++ )
		if ( dst[i] ) st = LmPassUpload(dst[i], sm + off[i], (uint64_t)cnt[i] * sizeof(uint32_t), stream);
	if ( st ) return st;
	if ( SparkGpuStreamSynchronize(stream) ) return SPARK_STATUS_IO_ERROR;
	return K3StreamedStepStore(s, sm, step, stream);
}

static inline uint64_t K3StreamedHelpCap(const void *m)
{
	return ((const K3Streamed *)m)->mla.help_capacity;
}

static inline void K3StreamedHelpSync(void *m, LmPass *p)
{
	((K3Streamed *)m)->mla.help = p->balance.help_active ? p->balance.help : 0;
}

static inline uint16_t *K3StreamedHiddenOp(const void *m)
{
	return ((const K3Streamed *)m)->b.hidden_bf16;
}

static inline void K3StreamedReportOp(void *model, LmPass *p, uint32_t pass)
{
	float gpu[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, pt;
	(void)model;
	for ( uint32_t l = 0u; l < K3_LAYERS; l++ ) {
		if ( SparkGpuEventElapsedTime(&pt, p->marks[l][0], p->marks[l][1]) == 0 )
			gpu[K3_LAYER_KIND(l) == LM_LAYER_RECURRENT] += pt;
		if ( SparkGpuEventElapsedTime(&pt, p->marks[l][1], p->marks[l][2]) == 0 )
			gpu[2] += pt;
		if ( l + 1u < K3_LAYERS && SparkGpuEventElapsedTime(&pt, p->marks[l][2], p->marks[l + 1u][0]) == 0 )
			gpu[3] += pt;
	}
	fprintf(stderr, "sparkpipe_k3: streamed prefill pass %u GPU: MLA %.1f s, KDA %.1f s, MLP %.1f s, gap %.1f s\n",
		pass + 1u, gpu[0] / 1e3, gpu[1] / 1e3, gpu[2] / 1e3, gpu[3] / 1e3);
}

static inline SparkStatus K3StreamedEndOp(
		void *m, LmPass *p, const SparkStageRunnerStreamedPrefill *req, SparkGpuStream s)
{
	(void)p;
	return K3StreamedStates((K3Streamed *)m, req->state_target, 1u, s);
}

static const LmPassModelOps kK3StreamedOps = {
	K3StreamedBeginOp, K3StreamedStepOp, K3StreamedHelpCap, K3StreamedHelpSync,
	K3StreamedHiddenOp, K3StreamedLayerOp, K3StreamedReportOp, K3StreamedEndOp
};

static inline SparkStatus K3StreamedRun(
		K3Streamed *s, const SparkStageRunnerStreamedPrefill *req,
		const SparkStageRunnerServices *services, SparkGpuStream stream)
{
	return LmPassRunC(&s->pass, &kK3StreamedOps, s, req, services, stream);
}
