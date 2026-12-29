#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_k3_resident_decode_stage_cuda.h"
#include "model-families/k3/source/slice.h"
#include "sparkpipe/spark_k3_kv_shard.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_weightd_lease.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_tp_mesh_round_control.h"
#include "inference/runner/stage_model_gpu.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_error_site.h"

#include "model-families/k3/source/k3_stage_args.h"
#define K3DispWidths SparkK3DispatchScratchWidths
#define K3DispAttachKv SparkK3DispatchAttachKv
#define K3DispEnableIdx SparkK3DispatchEnableIndex
#define K3DispResetSlot SparkK3DispatchResetSlot
#define K3DispBindWeights SparkK3DispatchBindWeights
#define K3DispShardRows SparkK3DispatchShardRows
#define K3DispEnableVerify SparkK3DispatchEnableVerify

#define K3_DISPATCH_PAIR_IDENTITY 16u
#define K3_DISPATCH_GATHER_WINDOW_GRAIN 224u
#define K3_DISPATCH_INDEX_CHUNK_ROWS 256u
#define K3_DISPATCH_EXPANDED_MIN_ROWS 256u
#define K3_DISPATCH_MHA_MIN_ROWS 256u
#define K3_DISPATCH_MHA_MIN_CONTEXT 262144u

K3_STATIC_ASSERT(!(K3_DISPATCH_GATHER_WINDOW_GRAIN % LM_PREFILL_ATTN_TILE),
	"a gather window starts on an attention key tile");
K3_STATIC_ASSERT((K3_DISPATCH_GATHER_WINDOW_GRAIN * K3_MLA_KV_A_DIM * 2u) % (K3_HIDDEN * 2u) == 0u,
	"a gather window fills whole exchange units");
K3_STATIC_ASSERT(!(K3_DISPATCH_GATHER_WINDOW_GRAIN % K3_EXPANDED_PREFILL_TILE),
	"an expanded value pass starts on an expanded key tile");

static uint64_t K3GatherWinKeys(uint32_t max_rows, uint32_t degree)
{
	const uint64_t unit = (uint64_t)K3_HIDDEN * sizeof(uint16_t),
		key_bytes = (uint64_t)K3_MLA_KV_A_DIM * sizeof(uint16_t);
	const uint64_t landing_units = SparkK3KvShardQueryStride(max_rows, degree) / K3_HIDDEN;
	return (landing_units / 2u * unit / key_bytes) / K3_DISPATCH_GATHER_WINDOW_GRAIN * K3_DISPATCH_GATHER_WINDOW_GRAIN;
}

static uint64_t K3ExpandedValBytes(uint32_t max_rows, uint32_t degree)
{
	return (uint64_t)degree * K3GatherWinKeys(max_rows,
		degree) * SparkK3KvShardHeads(degree) * K3_V_HEAD_DIM * sizeof(uint16_t);
}

#include "k3_weight_binds.h"

#include "sparkpipe/spark_k3_bind.h"
static inline void *k3_dispatch_alloc(size_t n, size_t s) { return calloc(n, s); }
static inline void k3_dispatch_free(void *x) { free(x); }
static inline SparkGpuError K3GpuMalloc(void *dst, size_t bytes)
{
	void *p = 0;
	const SparkGpuError e = SparkGpuMalloc(&p, bytes);
	if ( e == SPARK_GPU_SUCCESS )
		memcpy(dst, &p, sizeof(p));
	return e;
}

static int32_t k3_require(const SparkK3BoundLayer *bound, const char *const *names, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		if ( SparkK3BoundEntry(bound, names[i]) == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	return SPARK_K3_DISPATCH_OK;
}

static int32_t K3RequireHeadTable(const SparkK3BoundLayer *bound, const char *name, uint64_t bytes)
{
	const SparkK3PackEntry *entry = SparkK3BoundEntry(bound, name);
	if ( entry && entry->bytes == bytes ) return SPARK_K3_DISPATCH_OK;
	fprintf(stderr, "sparkpipe_k3: %s holds "
		"%" PRIu64 " bytes, the per-head table must carry all %u heads (%" PRIu64 " bytes)\n",
		name, (uint64_t)(entry ? entry->bytes : 0u), K3_KDA_HEADS, (uint64_t)bytes);
	SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
}

static int32_t K3RequireFloatTable(const SparkK3BoundLayer *bound, const char *name, uint32_t count)
{
	const SparkK3PackEntry *entry = SparkK3BoundEntry(bound, name);
	if ( entry && entry->kind == SPARK_K3_PACK_KIND_F32 && entry->bytes == (uint64_t)count * sizeof(float) )
		return SPARK_K3_DISPATCH_OK;
	fprintf(stderr, "sparkpipe_k3: %s must be %u F32 values per layer\n", name, count);
	SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
}

static uint8_t *k3_carve(SparkK3Dispatch *d, size_t *offset, size_t bytes)
{
	*offset = (*offset + 15u) & ~(size_t)15u;
	uint8_t *p = d->scratch + *offset;
	*offset += bytes;
	return p;
}

static uint32_t K3Max(uint32_t a, uint32_t b) { return a > b ? a : b; }

static void K3ScratchWidthsFor(const K3LayerBuffers *b, SparkK3ScratchWidths *w)
{
	const uint32_t kda_heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS);
	const uint32_t mla_heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	const uint32_t w1 = K3_RANK_DIM(b, expert_w1_output, K3_EXPERT_INTERMEDIATE * 2u);
	const uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	const uint32_t ranks = K3_ROUTED_EXPERT_HIDDEN / slice, router = 2u * (K3_EXPERTS / ranks);
	const uint32_t cells = K3_EXPERT_CELLS(b) ? 1u : 0u;
	w->qkvb = K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS);
	w->query = K3Max(kda_heads * K3_KDA_KEY_DIM, K3_RANK_DIM(b, mla_q_up_rows, K3_MLA_Q_DIM));
	w->key = kda_heads * K3_KDA_KEY_DIM;
	w->value = K3Max(K3Max(kda_heads * K3_KDA_VALUE_DIM, mla_heads * K3_V_HEAD_DIM), K3_RANK_DIM(b, mla_gate_rows,
		K3_MLA_OUT_DIM));
	w->gate = K3Max(K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM), K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM));
	w->decay = K3_RANK_DIM(b, kda_decay_up_rows, K3_KDA_QK_DIM);
	w->latent = cells ? K3Max(K3Max(K3_KDA_KEY_DIM, K3_Q_LORA_RANK + K3_MLA_KV_A_DIM), K3Max(slice + router,
		K3_ROUTED_EXPERT_HIDDEN)) : K3_TOP_K * K3_ROUTED_EXPERT_HIDDEN;
	w->attention_out = K3Max(K3Max(K3_HIDDEN, mla_heads * K3_KV_LORA_RANK), kda_heads * K3_KDA_VALUE_DIM);
	w->gate_up = K3Max(K3_TOP_K * K3Max(w1, K3_ROUTED_EXPERT_HIDDEN),
		K3Max(K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u), K3_RANK_DIM(b, dense_gate_up_rows,
			K3_DENSE_INTERMEDIATE * 2u)));
	w->intermediate = K3Max(K3_TOP_K * (w1 / 2u),
		K3Max(K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE), K3_RANK_DIM(b, dense_down_input,
			K3_DENSE_INTERMEDIATE)));
	w->retention = kda_heads * K3_KDA_KEY_DIM;
	w->shared_mid = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	w->fused = cells ? K3Max(K3_HIDDEN, K3Max((slice + router) * ranks,
		K3_Q_LORA_RANK + K3_MLA_KV_A_DIM)) : K3_TOP_K * K3_EXPERT_INTERMEDIATE * 2u;
}

static uint32_t K3ScratchFits(const SparkK3ScratchWidths *needs, const SparkK3ScratchWidths *capacity)
{
	static const char *const names[] = { "qkvb", "query", "key", "value", "gate", "decay", "latent",
		"attention_out", "gate_up", "intermediate", "retention", "shared_mid", "fused" };
	const uint32_t *need = (const uint32_t *)needs, *have = (const uint32_t *)capacity;
	uint32_t fits = 1u;
	K3_STATIC_ASSERT(sizeof(SparkK3ScratchWidths) == sizeof(names) / sizeof(names[0]) * sizeof(uint32_t),
		"every scratch width has a name");
	for ( uint32_t i = 0u; i < sizeof(names) / sizeof(names[0]); ++i )
		if ( need[i] > have[i] )
		{
			fprintf(stderr, "sparkpipe_k3: bound weights need %u %s elements per row, scratch holds %u\n", need[i],
				names[i], have[i]);
			fits = 0u;
		}
	return fits;
}

#include "model-families/k3/source/k3_dispatch_aux.h"

#define K3_SCRATCH_SLOTS(X) \
	X(hidden_bf16, uint16_t, rows * K3_HIDDEN, r * K3_HIDDEN, 0) \
	X(normed_bf16, uint16_t, rows * K3_HIDDEN, r * K3_HIDDEN, 1) \
	X(fused_qkvb_bf16, uint16_t, rows * w->qkvb, r * w->qkvb, 1) \
	X(query_bf16, uint16_t, query_elements, r * w->query, 1) \
	X(key_bf16, uint16_t, rows * w->key, r * w->key, 1) \
	X(value_bf16, uint16_t, rows * w->value, r * w->value, 1) \
	X(gate_bf16, uint16_t, rows * w->gate, r * w->gate, 1) \
	X(decay_logit_bf16, uint16_t, rows * w->decay, r * w->decay, 1) \
	X(latent_bf16, uint16_t, rows * w->latent, r * w->latent, 0) \
	X(kv_slot_bf16, uint16_t, rows * K3_MLA_KV_A_DIM, r * K3_MLA_KV_A_DIM, 1) \
	X(attention_out_bf16, uint16_t, rows * w->attention_out, r * w->attention_out, 1) \
	X(shared_out_bf16, uint16_t, rows * K3_HIDDEN, r * K3_HIDDEN, 1) \
	X(attnres_bank_bf16, uint16_t, (size_t)K3_ATTNRES_MAX_SOURCES * rows * K3_HIDDEN, \
		(size_t)K3_ATTNRES_MAX_SOURCES * r * K3_HIDDEN, 1) \
	X(attnres_partial_bf16, uint16_t, rows * K3_HIDDEN, r * K3_HIDDEN, 1) \
	X(kda_beta_logit, uint16_t, rows * K3_KDA_HEADS, r * K3_KDA_HEADS, 1) \
	X(kda_write_gate_out, float, rows * K3_KDA_HEADS, r * K3_KDA_HEADS, 1) \
	X(gate_up_bf16, uint16_t, rows * w->gate_up, r * w->gate_up, 1) \
	X(intermediate_bf16, uint16_t, rows * w->intermediate, r * w->intermediate, 1) \
	X(kda_retention, float, rows * w->retention, r * w->retention, 1) \
	X(router_logits, float, rows * K3_EXPERTS, r * K3_EXPERTS, 0) \
	X(attnres_score_f32, float, rows * K3_ATTNRES_MAX_SOURCES, r * K3_ATTNRES_MAX_SOURCES, 1) \
	X(latent_full_bf16, uint16_t, rows * K3_ROUTED_EXPERT_HIDDEN, r * K3_ROUTED_EXPERT_HIDDEN, 0) \
	X(shared_mid_bf16, uint16_t, rows * w->shared_mid, r * w->shared_mid, 1)

#define K3_SIZE_SLOT(f, T, el, po, a16) d->scratch_bytes += ((size_t)(el) * sizeof(T) + 31u) & ~(size_t)15u;
#define K3_CARVE_SLOT(f, T, el, po, a16) b->f = (T *)k3_carve(d, &off, (size_t)(el) * sizeof(T) + 16u);
static int32_t K3DispCarveTp(SparkK3Dispatch *d, K3LayerBuffers *b, size_t *offp, uint32_t sequences,
	uint32_t max_rows, uint32_t attention_rows, uint32_t tp_degree, uint32_t tp_rank)
{
	{
		size_t off = *offp;
		const size_t q_stride = SparkK3KvShardQueryStride(attention_rows, tp_degree);
		const size_t p_stride = SparkK3KvShardPartialStride(attention_rows, tp_degree);
		b->kv_shard = SparkK3KvShardContext(tp_rank, tp_degree);
		b->shard_query_gathered_bf16 = (uint16_t *)k3_carve(d, &off, (size_t)tp_degree * q_stride * sizeof(uint16_t));
		b->shard_partials_f32 = (float *)k3_carve(d, &off, (size_t)tp_degree * p_stride * sizeof(float));
		b->shard_partials_received_f32 = (float *)k3_carve(d, &off, (size_t)tp_degree * p_stride * sizeof(float));
		b->shard_received_floats = (uint64_t)tp_degree * p_stride;
		b->shard_gather_send = (uint8_t *)b->shard_partials_f32;
		b->shard_gather_keys = (const uint8_t *)b->shard_query_gathered_bf16;
		b->shard_gather_values_bytes = K3ExpandedValBytes(attention_rows, tp_degree);
		b->shard_gather_values = b->shard_gather_values_bytes ? k3_carve(d, &off,
			(size_t)b->shard_gather_values_bytes) : 0;
		b->shard_split_done_count = attention_rows *
			((K3_MLA_HEADS + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES);
		b->shard_split_done = (uint32_t *)k3_carve(d, &off, (size_t)b->shard_split_done_count * sizeof(uint32_t) + 16u);
		if ( K3GpuMalloc(&d->gather_plan, (size_t)3u * sequences * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMemset(d->gather_plan, 0, (size_t)3u * sequences * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			(d->pair_buffers = (K3LayerBuffers *)k3_dispatch_alloc(1u, sizeof(K3LayerBuffers))) == 0 ||
			K3GpuMalloc(&d->pair_arrays,
				((size_t)K3_DISPATCH_PAIR_IDENTITY + max_rows) * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMemset(d->pair_arrays, 0, ((size_t)K3_DISPATCH_PAIR_IDENTITY + max_rows) * sizeof(uint32_t)) !=
				SPARK_GPU_SUCCESS )
			{
			SparkK3DispatchDestroy(d);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		}
	}
	return SPARK_K3_DISPATCH_OK;
}

static int32_t K3DispCreateScratch(SparkK3Dispatch *d, uint32_t sequences, uint32_t max_rows,
	uint32_t attention_rows, uint32_t tp_degree, uint32_t tp_rank)
{
	size_t off = 0u, rows = max_rows;
	const SparkK3ScratchWidths *w = &d->widths;
	const size_t query_elements = tp_degree > 1u && SparkK3KvShardQueryStride(attention_rows,
		tp_degree) > rows * w->query
		? (size_t)SparkK3KvShardQueryStride(attention_rows, tp_degree) : rows * w->query;
	d->scratch_bytes = 256u;
	K3_SCRATCH_SLOTS(K3_SIZE_SLOT)
	if ( tp_degree > 1u )
		d->scratch_bytes += (size_t)SparkK3KvShardScratchBytes(attention_rows, tp_degree) + 48u +
			(size_t)K3ExpandedValBytes(attention_rows, tp_degree) + 16u +
			(size_t)attention_rows * ((K3_MLA_HEADS + LM_LATENT_SHARD_QUERIES - 1u) /
			LM_LATENT_SHARD_QUERIES) * 4u + 32u;
	if ( K3GpuMalloc(&d->scratch, d->scratch_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->scratch, 0, d->scratch_bytes) != SPARK_GPU_SUCCESS )
		{
			SparkK3DispatchDestroy(d);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		}
	K3LayerBuffers *b = d->buffers_host;
	K3_SCRATCH_SLOTS(K3_CARVE_SLOT)
	return tp_degree > 1u ? K3DispCarveTp(d, b, &off, sequences, max_rows, attention_rows, tp_degree,
		tp_rank) : SPARK_K3_DISPATCH_OK;
}

static int32_t K3DispCreatePools(SparkK3Dispatch *d, uint32_t rank_heads, uint32_t sequences,
	uint32_t max_rows, uint32_t attention_rows, uint32_t tp_degree, uint32_t tp_rank)
{
	if ( SparkGpuMemset(d->kda_state_pool, 0, d->state_bytes.kda_state) != SPARK_GPU_SUCCESS ||
		CudaStageAllocKvErrorN(&d->access_error_host, &d->access_error, d->mla_count ? d->mla_count : 1u) !=
			SPARK_STATUS_OK )
		{
			SparkK3DispatchDestroy(d);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		}
	d->mla_cache = (LmKvView *)k3_dispatch_alloc((size_t)(d->mla_count ? d->mla_count : 1u), sizeof(LmKvView));
	d->weights = (K3LayerWeights *)k3_dispatch_alloc((size_t)d->layer_count, sizeof(K3LayerWeights));
	d->slice_state = (K3SliceState *)k3_dispatch_alloc(1u, sizeof(K3SliceState));
	d->buffers = d->buffers_host = (K3LayerBuffers *)k3_dispatch_alloc(1u, sizeof(K3LayerBuffers));
	if ( !d->mla_cache || !d->weights || !d->slice_state || !d->buffers )
		{
			SparkK3DispatchDestroy(d);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		}
	for ( uint32_t i = 0u; i < d->mla_count; ++i ) d->mla_cache[i].access_error = d->access_error + i;
	for ( uint32_t layer = 0u; layer < K3_LAYERS; ++layer ) d->slice_state->tap_output[layer] = -1;
	K3SliceState *st = d->slice_state;
	st->kda_state = d->kda_state_pool;
	st->kda_q_window = d->kda_q_window_pool;
	st->kda_k_window = d->kda_k_window_pool;
	st->kda_v_window = d->kda_v_window_pool;
	st->mla_cache = d->mla_cache;
	st->sequences = sequences;
	st->kda_rank_heads = rank_heads;
	st->first_mla_index = d->first_layer / 4u;
	st->first_kda_index = d->first_layer - (d->first_layer / 4u);
	return K3DispCreateScratch(d, sequences, max_rows, attention_rows, tp_degree, tp_rank);
}

int32_t SparkK3DispatchCreate(SparkK3Dispatch *d, const SparkK3PoolSizing *sizing,
	uint32_t sequences, uint32_t max_rows, uint32_t attention_rows, uint32_t kv_pages_per_view,
	uint64_t kv_page_bytes, uint32_t tp_degree, uint32_t tp_rank, const SparkK3ScratchWidths *widths, int32_t device)
{
	SparkK3KdaRankLayout layout;
	SparkK3RankStateBytes state_plan;
	if ( !d || !sizing || !widths || !sequences || !max_rows ||
		!attention_rows || attention_rows > max_rows || !sizing->layer_count ||
		SparkK3KdaRankLayoutFor(tp_degree, &layout) == 0u ||
		SparkK3RankStateBytesFor(sizing->kda_layer_count, sequences, tp_degree, &state_plan) == 0u )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( tp_degree > 1u && (tp_rank >= tp_degree || SparkK3KvShardFits(tp_degree, attention_rows) == 0u) )
	{
		fprintf(stderr, "sparkpipe_k3: the MLA context split cannot run at tp_degree %u rank %u with %u rows\n",
			tp_degree, tp_rank, max_rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	}
	memset(d, 0, sizeof(*d));
	d->tp_degree = tp_degree;
	d->kda_rank_heads = layout.heads;
	d->state_bytes = state_plan;
	SparkGpuSetDevice(device);
	d->first_layer = sizing->first_layer;
	d->layer_count = sizing->layer_count;
	d->kda_count = sizing->kda_layer_count;
	d->mla_count = sizing->mla_layer_count;
	d->sequences = sequences;
	d->max_rows = max_rows;
	d->attention_rows = attention_rows;
	d->routes_capacity = max_rows * K3_TOP_K;
	d->kv_pages_per_view = kv_pages_per_view;
	d->kv_page_bytes = kv_page_bytes;
	d->widths = *widths;
	d->device = device;
	const uint64_t state_bytes = (uint64_t)d->kda_count * sequences * layout.state_slot_bytes;
	const uint64_t qk_bytes = (uint64_t)d->kda_count * sequences * layout.qk_window_slot_bytes;
	const uint64_t v_bytes = (uint64_t)d->kda_count * sequences * layout.v_window_slot_bytes;
	if ( state_bytes + 2u * qk_bytes + v_bytes != state_plan.kda_state + state_plan.kda_windows )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( K3GpuMalloc(&d->kda_state_pool, state_bytes) != SPARK_GPU_SUCCESS ||
		K3GpuMalloc(&d->kda_q_window_pool, qk_bytes) != SPARK_GPU_SUCCESS ||
		K3GpuMalloc(&d->kda_k_window_pool, qk_bytes) != SPARK_GPU_SUCCESS ||
		K3GpuMalloc(&d->kda_v_window_pool, v_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_q_window_pool, 0, qk_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_k_window_pool, 0, qk_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_v_window_pool, 0, v_bytes) != SPARK_GPU_SUCCESS )
		{
			SparkK3DispatchDestroy(d);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		}
	return K3DispCreatePools(d, layout.heads, sequences, max_rows, attention_rows, tp_degree, tp_rank);
}

int32_t K3DispAttachKv(SparkK3Dispatch *d, uint8_t *pool, uint64_t layer_stride_bytes, uint8_t *index_pool,
	uint64_t index_layer_stride_bytes,
	const uint32_t *page_table, uint32_t page_table_stride, uint32_t pool_page_count, uint32_t sequence_count)
{
	if ( !d || !d->mla_cache || (d->mla_count && (!pool || !page_table || !layer_stride_bytes ||
		!page_table_stride || !pool_page_count || !sequence_count || sequence_count > d->sequences)) )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( (!d->indexed) != (!index_pool) || (index_pool && (!d->index_cache ||
		index_layer_stride_bytes < (uint64_t)pool_page_count * (K3_INDEX_KV_PAGE_BYTES / d->tp_degree))) )
	{
		fprintf(stderr, "sparkpipe_k3: KV attach "
			"refused: a pack %s indexer needs %s index-key region, one layer of at least %u pool pages each\n",
			d->indexed ? "with an" : "without an", d->indexed ? "an" : "no", pool_page_count);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	}
	d->kv_pool = pool;
	d->page_table = (uint32_t *)page_table;
	for ( uint32_t i = 0u; i < d->mla_count; ++i )
	{
		LmKvView *v[2] = { &d->mla_cache[i], index_pool ? &d->index_cache[i] : 0 };
		uint8_t *p[2] = { pool + (size_t)i * layer_stride_bytes,
			index_pool ? index_pool + (size_t)i * index_layer_stride_bytes : 0 };
		for ( uint32_t k = 0u; k < 2u; ++k )
			if ( v[k] != 0 ) {
				v[k]->pool = p[k];
				v[k]->page_table = page_table;
				v[k]->page_table_stride = page_table_stride;
				v[k]->sequence_count = sequence_count;
				v[k]->pool_page_count = pool_page_count;
			}
	}
	if ( d->mla_count && d->buffers_host && d->buffers_host->kv_shard.degree > 1u )
	{
		d->buffers_host->cache_shard.pages = d->mla_cache[0];
		d->buffers_host->cache_shard.shard = d->buffers_host->kv_shard;
	}
	d->kv_attached = 1u;
	return SPARK_K3_DISPATCH_OK;
}

static int32_t K3DispAssignIdx(SparkK3Dispatch *d, K3LayerBuffers *b, const uint64_t *sizes, uint32_t n,
	uint64_t chunk, uint64_t stride, uint64_t words)
{
	uint8_t *carve[16];
	uint64_t total = 0u;
	for ( uint32_t i = 0u; i < n; i++ ) {
		carve[i] = d->index_scratch + total;
		total +=
		(sizes[i] + 255u) & ~(uint64_t)255u; }
	d->index_scratch_bytes = total;
	for ( uint32_t i = 0u; i < d->mla_count; ++i ) d->index_cache[i].access_error = d->index_access_error + i;
	b->index_query_bf16 = (uint16_t *)carve[0];
	b->index_key_bf16 = (uint16_t *)carve[1];
	b->index_head_bf16 = (uint16_t *)carve[2];
	b->index_scores = (float *)carve[3];
	b->index_score_floats = chunk * stride;
	b->index_send = (K3IndexCandidate *)carve[4];
	b->index_received = (K3IndexCandidate *)carve[5];
	b->index_bitmaps = (uint32_t *)carve[6];
	b->index_bitmap_words = (uint32_t)words;
	b->index_selected = (uint32_t *)carve[7];
	b->index_error = (LmFrameError *)carve[8];
	b->index_selected_own = (uint32_t *)carve[9];
	b->index_chunk_rows = (uint32_t)chunk;
	d->slice_state->index_cache = d->index_cache;
	d->indexed = 1u;
	return SPARK_K3_DISPATCH_OK;
}

int32_t K3DispEnableIdx(SparkK3Dispatch *d)
{
	K3LayerBuffers *b = d ? d->buffers_host : 0;
	if ( !b || d->indexed || d->kv_attached || d->tp_degree < 2u || !d->mla_count || b->kv_shard.degree !=
		d->tp_degree )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	const uint64_t rows = d->attention_rows,
		chunk = rows < K3_DISPATCH_INDEX_CHUNK_ROWS ? rows : K3_DISPATCH_INDEX_CHUNK_ROWS;
	const uint64_t stride = SparkKvShardGatherKeys(b->kv_shard, K3_MAX_CONTEXT),
		words = LmIndexSelectBitmapWords(K3_MAX_CONTEXT);
	const uint64_t share = (chunk + d->tp_degree - 1u) / d->tp_degree;
	const uint64_t sizes[] = {
		rows * K3_INDEX_QUERY * sizeof(uint16_t), rows * K3_INDEX_DIM * sizeof(uint16_t),
			rows * K3_INDEX_HEADS * sizeof(uint16_t),
		chunk * stride * sizeof(float), share * d->tp_degree * K3_INDEX_TOPK * sizeof(K3IndexCandidate),
		(uint64_t)d->tp_degree * chunk * K3_INDEX_TOPK * sizeof(K3IndexCandidate),
			chunk * 2u * words * sizeof(uint32_t),
		(rows + d->tp_degree) * K3_INDEX_TOPK * sizeof(uint32_t), sizeof(LmFrameError),
			share * K3_INDEX_TOPK * sizeof(uint32_t) };
	uint64_t total = 0u;
	for ( uint32_t i = 0u; i < sizeof(sizes) / sizeof(sizes[0]); i++ ) total += (sizes[i] + 255u) & ~(uint64_t)255u;
	if ( K3GpuMalloc(&d->index_scratch, total) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->index_scratch, 0, total) != SPARK_GPU_SUCCESS ||
		CudaStageAllocKvErrorN(&d->index_access_error_host, &d->index_access_error, d->mla_count) != SPARK_STATUS_OK ||
		(d->index_cache = (LmKvView *)k3_dispatch_alloc((size_t)d->mla_count, sizeof(LmKvView))) == 0 )
	{
		k3_dispatch_free(d->index_cache);
		d->index_cache = 0;
		CudaStageFreeKvErrorN(&d->index_access_error_host, &d->index_access_error);
		SparkGpuFree(d->index_scratch);
		d->index_scratch = 0;
		d->index_scratch_bytes = 0u;
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	return K3DispAssignIdx(d, b, sizes, (uint32_t)(sizeof(sizes) / sizeof(sizes[0])), chunk, stride, words);
}

static int32_t K3DispCheckReq(const SparkK3Dispatch *d, const SparkK3BoundLayer *bound, uint32_t off)
{
	int32_t st = k3_require(bound, k3_req_every, (uint32_t)SPARK_K3_COUNT_OF(k3_req_every));
	if ( st != SPARK_K3_DISPATCH_OK ) return st;
	if ( SparkK3LayerIsMla(d->first_layer + off) ) {
		st = k3_require(bound, k3_req_mla, (uint32_t)SPARK_K3_COUNT_OF(k3_req_mla));
	} else {
		st = k3_require(bound, k3_req_kda, (uint32_t)SPARK_K3_COUNT_OF(k3_req_kda));
		if ( st == SPARK_K3_DISPATCH_OK ) st = K3RequireHeadTable(bound, "kda_decay_bias",
			(uint64_t)K3_KDA_QK_DIM * 4u);
		if ( st == SPARK_K3_DISPATCH_OK ) st = K3RequireHeadTable(bound, "kda_head_log_scale",
			(uint64_t)K3_KDA_HEADS * 4u);
	}
	if ( st != SPARK_K3_DISPATCH_OK ) return st;
	if ( bound->layer_is_dense ) return k3_require(bound, k3_req_dense, (uint32_t)SPARK_K3_COUNT_OF(k3_req_dense));
	st = k3_require(bound, k3_req_moe, (uint32_t)SPARK_K3_COUNT_OF(k3_req_moe));
	return st == SPARK_K3_DISPATCH_OK ? K3RequireFloatTable(bound, "router_bias", K3_EXPERTS) : st;
}

static int32_t K3DispFinishBind(SparkK3Dispatch *d, SparkK3Pack *pack, SparkWeightdLazyPack *lazy,
	K3LayerWeights *host, uint32_t layer_count)
{
	int32_t status = SPARK_K3_DISPATCH_OK;
	{
		SparkK3ScratchWidths needs;
		SparkK3PackEntry entry;
		if ( (status = K3PackRankDims(pack, d->first_layer, layer_count,
			d->buffers)) != SPARK_K3_DISPATCH_OK ) { memset(host, 0,
				(size_t)layer_count * sizeof(K3LayerWeights));
				return status;
			}
		if ( (d->buffers->kda_qkvb_rows ? d->buffers->kda_heads_rank : (uint32_t)K3_KDA_HEADS) != d->kda_rank_heads )
		{
			fprintf(stderr, "sparkpipe_k3: pack KDA heads per rank %u != state pool heads per rank %u (tp_degree %u)\n",
				d->buffers->kda_heads_rank, d->kda_rank_heads, d->tp_degree);
			memset(host, 0, (size_t)layer_count * sizeof(K3LayerWeights));
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
		}
		K3ScratchWidthsFor(d->buffers, &needs);
		if ( K3ScratchFits(&needs, &d->widths) == 0u ) { memset(host, 0,
			(size_t)layer_count * sizeof(K3LayerWeights));
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
		}
		d->buffers_host->attnres_out_weight = 0;
		if ( SparkK3PackLoadEntry(pack, "model.attnres_out_weight", &entry) == 0 )
		{
			const void *slice = 0;
			if ( (status = SparkWeightdLazyPackSlice(lazy, pack->payload_base + entry.payload_offset, entry.bytes,
				&slice)) != SPARK_K3_DISPATCH_OK )
				{
				memset(host, 0, (size_t)layer_count * sizeof(K3LayerWeights));
				return status;
			}
			d->buffers_host->attnres_out_weight = slice;
		}
		d->buffers_host->router_bias = 0;
		status = K3DispatchMhaPrepare(d, host, layer_count);
	}
	return status;
}

int32_t K3DispBindWeights(SparkK3Dispatch *d, SparkK3Pack *pack, SparkK3BoundLayer *bounds,
	uint32_t layer_count, SparkWeightdLazyPack *lazy)
{
	if ( !d || !pack || !bounds || !lazy || layer_count != d->layer_count ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	K3LayerWeights *host = d->weights;
	if ( !host ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	memset(host, 0, (size_t)layer_count * sizeof(K3LayerWeights));
	int32_t status = SPARK_K3_DISPATCH_OK;
	for ( uint32_t off = 0u; off < layer_count && status == SPARK_K3_DISPATCH_OK; ++off )
	{
		SparkK3BoundLayer *bound = &bounds[off];
		K3LayerWeights *w = &host[off];
		for ( uint32_t i = 0u; i < (uint32_t)(sizeof(k3_weight_binds) / sizeof(k3_weight_binds[0])); ++i )
		{
			const char *name = k3_weight_binds[i].name;
			const size_t nlen = strlen(name);
			const void *payload = 0;
			if ( nlen >= 16u && (strcmp(name + nlen - 16u, "expert_w1_weight") == 0 || strcmp(name + nlen - 16u,
				"expert_w2_weight") == 0) ) continue;
			const SparkK3PackEntry *entry = SparkK3BoundEntry(bound, name);
			if ( !entry ) continue;
			status = SparkWeightdLazyPackSlice(lazy, pack->payload_base + entry->payload_offset, entry->bytes,
				&payload);
			if ( status != SPARK_K3_DISPATCH_OK ) { memset(host, 0,
				(size_t)layer_count * sizeof(K3LayerWeights));
				return status;
			}
			if ( payload ) memcpy((char *)w + k3_weight_binds[i].offset, &payload, sizeof(payload));
		}
		w->expert_interleave = bound->layer_is_dense ? 0u : 1u;
		w->expert_tile_k = 128u;
		if ( w->expert_interleave )
		{
			char w1_name[128];
			uint32_t tile_k = 0u;
			snprintf(w1_name, sizeof(w1_name), "model.layers.%u.expert_w1_weight", d->first_layer + off);
			if ( SparkK3PackLoadInterleaveTileK(pack, w1_name, &tile_k) == SPARK_STATUS_OK && (tile_k == 128u ||
				tile_k == 32u) )
				w->expert_tile_k = tile_k;
		}
		status = K3DispCheckReq(d, bound, off);
	}
	if ( status == SPARK_K3_DISPATCH_OK )
		status = K3DispFinishBind(d, pack, lazy, host, layer_count);
	if ( status != SPARK_K3_DISPATCH_OK ) memset(host, 0, (size_t)layer_count * sizeof(K3LayerWeights));
	return status;
}

int32_t K3DispShardRows(SparkK3Dispatch *d, uint32_t rows)
{
	if ( !d || !d->buffers_host || !rows || rows > d->max_rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	K3LayerBuffers *b = d->buffers_host;
	if ( b->kv_shard.degree < 2u ) return SPARK_K3_DISPATCH_OK;
	rows = rows < d->attention_rows ? rows : d->attention_rows;
	b->shard_query_rank_stride = SparkK3KvShardQueryStride(rows, b->kv_shard.degree);
	b->shard_partial_rank_stride = SparkK3KvShardPartialStride(rows, b->kv_shard.degree);
	return SPARK_K3_DISPATCH_OK;
}

#define K3_PAIR_ALIGN16(T, p) ((T *)(((uintptr_t)(p) + 15u) & ~(uintptr_t)15u))

static void K3DispatchPairView(const SparkK3Dispatch *d, const K3LayerBuffers *a, K3LayerBuffers *b, uint32_t rows_a)
{
	K3_STATIC_ASSERT((K3_HIDDEN * sizeof(uint16_t)) % 16u == 0u &&
		(K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t)) % 16u == 0u &&
		(K3_EXPERTS * sizeof(float)) % 16u == 0u, "unaligned pair-view strides are 16-byte aligned");
	const SparkK3ScratchWidths *w = &d->widths;
	const size_t r = rows_a;
	*b = *a;
#define K3_PAIR_SLOT(f, T, el, po, a16) b->f = (a16) ? K3_PAIR_ALIGN16(T, a->f + (po)) : (a->f + (po));
	K3_SCRATCH_SLOTS(K3_PAIR_SLOT)
#undef K3_PAIR_SLOT
	if ( b->shard_gather_running )
		b->shard_gather_running +=
			r * SparkK3KvShardHeads(a->kv_shard.degree) * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK);
	b->positions = a->positions + r;
	b->sequence_of_row = a->sequence_of_row + r;
	b->sequence_row_begin = d->pair_arrays + 2u;
	b->sequence_row_indices = d->pair_arrays + K3_DISPATCH_PAIR_IDENTITY;
	b->dense_row_offset = d->pair_arrays + 6u;
	b->dense_tile_prefix = d->pair_arrays + 10u;
}

static int32_t K3AttachGatherPlan(const SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t sequence,
	uint32_t context, uint32_t most, SparkGpuStream stream)
{
	if ( K3Skl2_k3_dispatch_gather_plan_32(1u, 1u, 1u, 0u, 1u, stream, d->gather_plan, d->sequences, sequence,
		context) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(-1);
	b->shard_gather_most_keys = most;
	b->shard_gather_list = d->gather_plan;
	b->shard_gather_offset = d->gather_plan + d->sequences;
	b->shard_gather_context = d->gather_plan + 2u * d->sequences;
	return 1;
}

static int32_t K3GatherFinish(SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t seq,
	uint32_t ctx, uint32_t first, uint32_t indexed, uint64_t roff, uint64_t srounds, SparkGpuStream stream)
{
	const uint32_t deg = b->kv_shard.degree, most = SparkKvShardGatherKeys(b->kv_shard, ctx);
	const uint64_t unit = (uint64_t)K3_HIDDEN * 2u, kb = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	const uint64_t units = ((uint64_t)most * kb + unit - 1u) / unit, wk = K3GatherWinKeys(d->attention_rows, deg);
	const uint32_t hd = SparkK3KvShardHeads(deg);
	if ( !indexed && b->shard_gather_values && rows >= K3_DISPATCH_EXPANDED_MIN_ROWS && wk &&
		!(hd % K3_EXPANDED_PREFILL_HEADS) &&
			b->shard_gather_values_bytes >= (uint64_t)deg * wk * hd * K3_V_HEAD_DIM * 2u ) {
		const uint64_t passes = ((uint64_t)most + wk - 1u) / wk;
		if ( passes == 1u || b->shard_gather_windows > 1u || units * unit <= roff ) {
			if ( passes > 1u && b->shard_gather_windows <= 1u ) b->shard_gather_running = (float *)(b->shard_gather_send + roff);
			b->shard_gather_expanded = 1u;
			b->shard_gather_passes = (uint32_t)passes;
			b->shard_gather_value_keys = (uint32_t)wk;
		}
	}
	const uint64_t gr = SparkTpMeshDirectChunks(units * K3_HIDDEN * deg, deg, SPARK_TP_MESH_OPERATION_ALL_GATHER,
		SPARK_WEIGHTD_MESH_SLOT_BYTES);
	const uint64_t qpu = SparkK3KvShardQuerySequences(rows, deg) + SparkK3KvShardPartialSequences(rows, deg);
	if ( rows <= d->attention_rows && SparkKvShardExchangeCostNs(gr, (uint64_t)(deg - 1u) * units * unit) >=
		SparkKvShardExchangeCostNs(srounds, (uint64_t)(deg - 1u) * qpu * unit) )
		return 0;
	if ( K3AttachGatherPlan(d, b, seq, ctx, most, stream) < 0 ) return -1;
	b->shard_gather = 1u;
	b->shard_gather_history = b->shard_gather_windows > 1u && first < ctx
		? K3DispatchGatherHistory(b->kv_shard, b->shard_gather_windows, b->shard_gather_window_keys, first) : 0u;
	return 1;
}

static int32_t K3GatherIndirect(SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t sequence,
	uint32_t context, uint32_t first, uint32_t indexed, uint64_t scatter_rounds, SparkGpuStream stream)
{
	const uint32_t deg = b->kv_shard.degree, most = SparkKvShardGatherKeys(b->kv_shard, context);
	const uint64_t unit = (uint64_t)K3_HIDDEN * 2u, kb = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	const uint64_t units = ((uint64_t)most * kb + unit - 1u) / unit;
	const uint64_t land = SparkK3KvShardQueryStride(d->attention_rows, deg) / K3_HIDDEN;
	const uint64_t sb = (uint64_t)deg * SparkK3KvShardPartialStride(d->attention_rows, deg) * 4u;
	const uint64_t rb = (uint64_t)d->max_rows * SparkK3KvShardHeads(deg) *
		LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK) * 4u;
	const uint64_t wk = K3GatherWinKeys(d->attention_rows, deg), roff = sb > rb ? (sb - rb) / 256u * 256u : 0u;
	if ( indexed && units > land ) return 0;
	if ( units <= land ) {
		if ( units * unit > sb ) return 0;
		b->shard_gather_windows = 1u;
		b->shard_gather_window_keys = 0u;
		b->shard_gather_buffer_bytes = 0u;
		b->shard_gather_running = 0;
		b->shard_gather_stride = units * unit;
	} else {
		if ( !wk || (wk * kb) % unit || (uint64_t)most * kb > roff ) return 0;
		b->shard_gather_windows = (uint32_t)(((uint64_t)most + wk - 1u) / wk);
		b->shard_gather_window_keys = (uint32_t)wk;
		b->shard_gather_buffer_bytes = (uint64_t)deg * (land / 2u) * unit;
		b->shard_gather_running = (float *)(b->shard_gather_send + roff);
		b->shard_gather_stride = wk * kb;
	}
	b->shard_gather_window = 0u;
	return K3GatherFinish(d, b, rows, sequence, context, first, indexed, roff, scatter_rounds, stream);
}

static int32_t K3GatherDirect(const SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t seq,
	uint32_t ctx, uint32_t pctx, uint32_t pmost, uint32_t ix, uint64_t srounds, SparkGpuStream stream)
{
	const uint32_t deg = b->kv_shard.degree, hd = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	const uint64_t unit = (uint64_t)K3_HIDDEN * 2u, kb = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	const uint64_t pu = pmost ? ((uint64_t)pmost * kb + unit - 1u) / unit : 0u;
	const uint64_t gr = pu ? SparkTpMeshDirectChunks(pu * K3_HIDDEN * deg, deg, SPARK_TP_MESH_OPERATION_ALL_GATHER,
		SPARK_WEIGHTD_MESH_SLOT_BYTES) : 0u;
	const uint64_t qpu = SparkK3KvShardQuerySequences(rows, deg) + SparkK3KvShardPartialSequences(rows, deg);
	if ( pu && SparkKvShardExchangeCostNs(gr, (uint64_t)(deg - 1u) * pu * unit) >=
		SparkKvShardExchangeCostNs(srounds, (uint64_t)(deg - 1u) * qpu * unit) ) return 0;
	if ( K3AttachGatherPlan(d, b, seq, pctx, pmost, stream) < 0 ) return -1;
	b->shard_gather = b->shard_gather_direct = 1u;
	b->shard_gather_prior_ctx = pctx;
	b->shard_gather_total_ctx = ctx;
	b->shard_gather_windows = pctx ? 1u : 0u;
	b->shard_gather_window_keys = 0u;
	b->shard_gather_buffer_bytes = 0u;
	b->shard_gather_running = 0;
	b->shard_gather_stride = pu * unit;
	b->shard_gather_window = 0u;
	if ( !ix && b->shard_gather_values && rows >= K3_DISPATCH_EXPANDED_MIN_ROWS && !(hd % K3_EXPANDED_PREFILL_HEADS) &&
		(uint64_t)ctx * hd * K3_V_HEAD_DIM * 2u <= b->shard_gather_values_bytes ) {
		b->shard_gather_expanded = b->shard_gather_passes = 1u;
		b->shard_gather_value_keys = ctx;
	}
	return 1;
}

static int32_t K3DispatchGatherPlan(SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t sequence,
	uint32_t context, uint32_t first, uint32_t indexed, SparkGpuStream stream)
{
	const uint32_t degree = b->kv_shard.degree, most = SparkKvShardGatherKeys(b->kv_shard, context);
	const uint64_t unit = (uint64_t)K3_HIDDEN * 2u, key_bytes = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	const uint64_t send_bytes = (uint64_t)degree * SparkK3KvShardPartialStride(d->attention_rows, degree) * 4u;
	const uint64_t query_units = SparkK3KvShardQuerySequences(rows, degree),
		partial_units = SparkK3KvShardPartialSequences(rows, degree);
	const uint64_t scatter_rounds = SparkTpMeshDirectChunks(query_units * K3_HIDDEN * degree, degree,
		SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES) +
		SparkTpMeshAllToAllChunks(partial_units * K3_HIDDEN, degree, SPARK_WEIGHTD_MESH_SLOT_BYTES);
	b->shard_gather = b->shard_gather_expanded = b->shard_gather_passes = b->shard_gather_value_keys =
		b->shard_gather_history = b->shard_gather_prefetched = b->shard_gather_prior_ctx =
		b->shard_gather_total_ctx = b->shard_gather_direct = 0u;
	if ( !d->gather_plan || sequence >= d->sequences || !most ) return 0;
	const uint32_t prior_ctx = context > rows ? context - rows : 0u;
	const uint32_t prior_most = prior_ctx ? SparkKvShardGatherKeys(b->kv_shard, prior_ctx) : 0u;
	const uint64_t prior_units = prior_most ? ((uint64_t)prior_most * key_bytes + unit - 1u) / unit : 0u;
	const uint64_t query_cap_bytes = (uint64_t)degree * SparkK3KvShardQueryStride(d->attention_rows,
		degree) * 2u;
	const uint64_t recv_cap_bytes = b->shard_received_floats * 4u;
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), union_blocks = (rows + 7u) / 8u;
	const uint64_t union_cap = 8u * K3_INDEX_TOPK;
	const uint64_t union_bytes = (uint64_t)union_blocks * union_cap * 4u +
		(((uint64_t)union_blocks * union_cap + 15u) & ~UINT64_C(15)) + (uint64_t)union_blocks * 4u;
	if ( (rows <= d->attention_rows || !indexed) && (heads & 1u) == 0u && (!first || first == prior_ctx) &&
		(uint64_t)context * key_bytes <= query_cap_bytes && prior_units * unit <= send_bytes &&
		(uint64_t)degree * prior_units * unit <= recv_cap_bytes && (!indexed || union_bytes <= recv_cap_bytes) )
		return K3GatherDirect(d, b, rows, sequence, context, prior_ctx, prior_most, indexed, scatter_rounds, stream);
	return K3GatherIndirect(d, b, rows, sequence, context, first, indexed, scatter_rounds, stream);
}

static int32_t K3DispatchMhaPlan(SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t sequences,
	const SparkK3StepInput *in, SparkGpuStream stream)
{
	const uint32_t most = SparkKvShardGatherKeys(b->kv_shard, in->gather_context);
	const uint64_t send_bytes = (uint64_t)b->kv_shard.degree * SparkK3KvShardPartialStride(d->attention_rows,
		b->kv_shard.degree) * sizeof(float);
	if ( !d->mha_keys || !d->gather_plan || sequences != 1u || in->gather_sequence >= d->sequences ||
		rows < K3_DISPATCH_MHA_MIN_ROWS || rows > d->attention_rows ||
			in->gather_context < K3_DISPATCH_MHA_MIN_CONTEXT || !most ||
		(uint64_t)most * K3_MHA_KEY_ELEMENTS * sizeof(uint16_t) > b->shard_mha_keys_bytes ||
		(uint64_t)most * K3_MLA_KV_A_DIM * sizeof(uint16_t) > send_bytes )
		return 0;
	if ( K3AttachGatherPlan(d, b, in->gather_sequence, in->gather_context, most, stream) < 0 ) return -1;
	b->shard_mha = 1u;
	return 1;
}

static int32_t K3DispStepLaunch(SparkK3Dispatch *d, K3LayerBuffers *b, const SparkK3StepInput *in,
	uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows, uint32_t context,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( b->shard_gather && !d->indexed && in->pair_rows && sequences == 1u && d->pair_buffers &&
		d->pair_arrays && d->widths.latent == K3_ROUTED_EXPERT_HIDDEN && in->pair_rows < rows )
	{
		const uint32_t rows_a = in->pair_rows, rows_b = rows - in->pair_rows;
		const uint32_t *row_begin = b->sequence_row_begin, *row_indices = b->sequence_row_indices,
			*dense_offset = b->dense_row_offset;
		uint32_t *dense_tiles = b->dense_tile_prefix;
		if ( K3Skl2_k3_dispatch_pair_256((rows + 255u) / 256u, 1u, 1u, 0u, 1u, stream, d->pair_arrays, rows_a,
			rows_b) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		K3DispatchPairView(d, b, d->pair_buffers, rows_a);
		if ( K3PairReady(d->slice_state, b, d->pair_buffers, rows_a, rows_b) != 0u )
		{
			b->sequence_row_begin = d->pair_arrays;
			b->sequence_row_indices = d->pair_arrays + K3_DISPATCH_PAIR_IDENTITY;
			b->dense_row_offset = d->pair_arrays + 4u;
			b->dense_tile_prefix = d->pair_arrays + 8u;
			d->pair_rows[0] = rows_a;
			d->pair_rows[1] = rows_b;
			d->pair_active = 1u;
			const int32_t status = K3StageSlicePair(&(K3StageArgs){ d->weights, d->slice_state, d->buffers,
				d->pair_buffers, 0, 0, 0,
				d->first_layer, d->layer_count, rows_a, rows_b, 0u, commit, 0u, 0u, multiprocessors, stream });
			d->pair_active = 0u;
			b->sequence_row_begin = row_begin;
			b->sequence_row_indices = row_indices;
			b->dense_row_offset = dense_offset;
			b->dense_tile_prefix = dense_tiles;
			if ( status == LM_LAUNCH_OK ) d->pair_waves++;
			return status;
		}
	}
	if ( rows > d->attention_rows )
	{
		fprintf(stderr, "sparkpipe_k3: refused a %u-row wave: the paired path is not ready\n", rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	}
	d->slice_state->replay_active = !commit;
	const int32_t status = K3StageSlice(&(K3StageArgs){ d->weights, d->slice_state, d->buffers, 0, 0, 0, 0,
		d->first_layer, d->layer_count, rows, 0u, sequences, commit, packed_rows, context, multiprocessors, stream });
	d->slice_state->replay_active = 0u;
	return status;
}

static int32_t K3DispStepExec(SparkK3Dispatch *d, K3LayerBuffers *b, const SparkK3StepInput *in,
	uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows, uint32_t context,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( d->indexed ) K3LayerIndexPlan(b, context);
	if ( d->indexed && rows > d->attention_rows )
	{
		fprintf(stderr, "sparkpipe_k3: refused "
			"a %u-row wave: an indexer pack's TP16 waves attend through the sharded scatter, so they stay within %u "
			"attention rows; longer prompts take the streamed prefill\n", rows, d->attention_rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	}
	if ( b->kv_shard.degree > 1u && rows > LM_SKINNY_ROWS_WIDE && commit )
	{
		const int32_t mha = d->indexed ? 0 : K3DispatchMhaPlan(d, b, rows, sequences, in, stream);
		const int32_t gather = !mha && (in->gather_context >= 512u || (in->gather_context &&
			rows > d->attention_rows)) && sequences == 1u
			? K3DispatchGatherPlan(d, b, rows, in->gather_sequence, in->gather_context, in->gather_first, d->indexed,
				stream) : 0;
		if ( mha < 0 || gather < 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		if ( mha > 0 ) d->mla_mha_waves++;
		else if ( gather > 0 ) d->mla_gather_waves++;
		else d->mla_scatter_waves++;
		if ( !mha && !gather && rows > d->attention_rows )
		{
			fprintf(stderr, "sparkpipe_k3: refused "
				"a %u-row wave at context %u: its keys do not fit the paired gather\n", rows, in->gather_context);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
		}
	}
	if ( !commit && (!d->replay_rows || rows > d->replay_rows ||
		in->pair_rows) ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	return K3DispStepLaunch(d, b, in, rows, sequences, commit, packed_rows, context, multiprocessors, stream);
}

int32_t SparkK3DispatchStep(SparkK3Dispatch *d, const SparkK3StepInput *in, uint32_t rows, uint32_t sequences,
	uint32_t commit, uint32_t packed_rows, uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( !d || !in || !rows || rows > d->max_rows || !sequences || sequences > d->sequences ||
		K3DispShardRows(d, rows) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	SparkGpuSetDevice(d->device);
	K3LayerBuffers *b = d->buffers_host;
	b->hidden_bf16 = (uint16_t *)in->hidden_in;
	b->positions = in->positions;
	b->context_length = in->context_length;
	b->sequence_of_row = in->sequence_of_row;
	b->sequence_row_begin = in->sequence_row_begin;
	b->sequence_row_indices = in->sequence_row_indices;
	b->kda_state_index = in->kda_state_index;
	b->route_expert = in->route_expert;
	b->route_fault = in->route_fault;
	b->route_packed_row = in->route_packed_row;
	b->route_source_token = in->route_source_token;
	b->route_weight = in->route_weight;
	b->group_row_offset = in->group_row_offset;
	b->group_tile_prefix_w1 = in->group_tile_prefix_w1;
	b->group_tile_prefix_w2 = in->group_tile_prefix_w2;
	b->dense_row_offset = in->dense_row_offset;
	b->dense_tile_prefix = in->dense_tile_prefix;
	b->head_candidate_score = in->head_candidate_score;
	b->head_candidate_token = in->head_candidate_token;
	b->output_token = in->output_token;
	b->output_score = in->output_score;
	b->normed_ready = b->defer_partial_add = b->fuse_shared_out = 0u;
	b->pending_partial_add = 0;
	b->row_invariant = !commit;
	b->prefill_wave = in->prefill_wave && commit;
	b->shard_gather = b->shard_gather_expanded = b->shard_gather_history = b->shard_gather_prefetched =
		b->shard_gather_prior_ctx = b->shard_gather_total_ctx = b->shard_gather_direct = b->shard_mha = 0u;
	if ( rows > d->attention_rows && (b->kv_shard.degree < 2u || sequences != 1u || !commit || !in->pair_rows ||
		in->pair_rows > d->attention_rows || rows - in->pair_rows > d->attention_rows || !in->gather_context ||
		!d->pair_buffers || !d->pair_arrays || d->widths.latent != K3_ROUTED_EXPERT_HIDDEN) )
	{
		fprintf(stderr, "sparkpipe_k3: refused "
			"a %u-row wave of %u sequences: waves above %u attention rows must run as two paired halves\n",
			rows, sequences, d->attention_rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	}
	return K3DispStepExec(d, b, in, rows, sequences, commit, packed_rows, context, multiprocessors, stream);
}

int32_t SparkK3DispatchKeep(SparkK3Dispatch *d, const uint32_t *sequence_row_begin,
	const uint32_t *sequence_row_indices,
	const uint32_t *state_index, const uint32_t *kept, uint32_t sequences, uint32_t rows, uint32_t multiprocessors,
		SparkGpuStream stream)
{
	if ( !d || !d->replay_rows || !rows || rows > d->replay_rows || !sequences || sequences > d->sequences ||
		!sequence_row_begin || !state_index || !kept )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	SparkGpuSetDevice(d->device);
	K3LayerBuffers *b = d->buffers_host;
	b->sequence_row_begin = sequence_row_begin;
	b->sequence_row_indices = sequence_row_indices;
	b->kda_state_index = state_index;
	d->slice_state->replay_active = 1u;
	const int32_t status = K3StageFold(&(K3StageArgs){ d->weights, d->slice_state, d->buffers, 0, sequence_row_begin,
		sequence_row_indices, kept, d->first_layer, d->layer_count, rows, 0u, sequences, 0u, 0u, 0u,
			multiprocessors, stream });
	d->slice_state->replay_active = 0u;
	if ( status != LM_LAUNCH_OK || SparkGpuPeekAtLastError() !=
		SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	return SPARK_K3_DISPATCH_OK;
}
