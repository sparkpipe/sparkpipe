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
#undef SparkK3DispatchCreate
#undef SparkK3DispatchAttachKv
#undef SparkK3DispatchStep
#undef SparkK3DispatchKeep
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
K3_STATIC_ASSERT((K3_DISPATCH_GATHER_WINDOW_GRAIN * K3_MLA_KV_A_DIM * 2u) % (K3_HIDDEN * 2u) == 0,
	"a gather window fills whole exchange units");
K3_STATIC_ASSERT(!(K3_DISPATCH_GATHER_WINDOW_GRAIN % K3_EXPANDED_PREFILL_TILE),
	"an expanded value pass starts on an expanded key tile");

static uint64_t K3GatherWinKeys(uint32_t max_rows, uint32_t degree)
{
	uint64_t unit = (uint64_t)K3_HIDDEN * sizeof(uint16_t),
		key_bytes = (uint64_t)K3_MLA_KV_A_DIM * sizeof(uint16_t);
	uint64_t landing_units = SparkK3KvShardQueryStride(max_rows, degree) / K3_HIDDEN;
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
	*offset = (*offset + 15u) & ~15u;
	uint8_t *p = d->scratch + *offset;
	*offset += bytes;
	return p;
}

static uint32_t K3Max(uint32_t a, uint32_t b) { return a > b ? a : b; }

#define K3_RD(f, d) K3_RANK_DIM(b, f, d)
static void K3ScratchWidthsFor(const K3LayerBuffers *b, SparkK3ScratchWidths *w)
{
	uint32_t kda_heads = K3_RD(kda_heads_rank, K3_KDA_HEADS);
	uint32_t mla_heads = K3_RD(mla_heads_rank, K3_MLA_HEADS);
	uint32_t w1 = K3_RD(expert_w1_output, K3_EXPERT_INTERMEDIATE * 2u);
	uint32_t slice = K3_RD(routed_down_rows, K3_ROUTED_EXPERT_HIDDEN);
	uint32_t ranks = K3_ROUTED_EXPERT_HIDDEN / slice, router = 2u * (K3_EXPERTS / ranks);
	uint32_t cells = K3_EXPERT_CELLS(b) ? 1u : 0u;
	w->qkvb = K3_RD(kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS);
	w->query = K3Max(kda_heads * K3_KDA_KEY_DIM, K3_RD(mla_q_up_rows, K3_MLA_Q_DIM));
	w->key = kda_heads * K3_KDA_KEY_DIM;
	w->value = K3Max(K3Max(kda_heads * K3_KDA_VALUE_DIM, mla_heads * K3_V_HEAD_DIM), K3_RD(mla_gate_rows, K3_MLA_OUT_DIM));
	w->gate = K3Max(K3_RD(kda_gate_rows, K3_KDA_V_DIM), K3_RD(mla_gate_rows, K3_MLA_OUT_DIM));
	w->decay = K3_RD(kda_decay_up_rows, K3_KDA_QK_DIM);
	w->latent = cells ? K3Max(K3Max(K3_KDA_KEY_DIM, K3_Q_LORA_RANK + K3_MLA_KV_A_DIM), K3Max(slice + router,
		K3_ROUTED_EXPERT_HIDDEN)) : K3_TOP_K * K3_ROUTED_EXPERT_HIDDEN;
	w->attention_out = K3Max(K3Max(K3_HIDDEN, mla_heads * K3_KV_LORA_RANK), kda_heads * K3_KDA_VALUE_DIM);
	w->gate_up = K3Max(K3_TOP_K * K3Max(w1, K3_ROUTED_EXPERT_HIDDEN),
		K3Max(K3_RD(shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u), K3_RD(dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u)));
	w->intermediate = K3Max(K3_TOP_K * (w1 / 2u),
		K3Max(K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE), K3_RANK_DIM(b, dense_down_input,
			K3_DENSE_INTERMEDIATE)));
	w->retention = kda_heads * K3_KDA_KEY_DIM;
	w->shared_mid = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	w->fused = cells ? K3Max(K3_HIDDEN, K3Max((slice + router) * ranks,
		K3_Q_LORA_RANK + K3_MLA_KV_A_DIM)) : K3_TOP_K * K3_EXPERT_INTERMEDIATE * 2u;
}

#undef K3_RD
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

#define K3_SCRATCH_SLOTS(X, Y) \
	X(hidden_bf16, uint16_t, K3_HIDDEN, 0) \
	X(normed_bf16, uint16_t, K3_HIDDEN, 1) \
	X(fused_qkvb_bf16, uint16_t, w->qkvb, 1) \
	Y(query_bf16, uint16_t, query_elements, r * w->query, 1) \
	X(key_bf16, uint16_t, w->key, 1) \
	X(value_bf16, uint16_t, w->value, 1) \
	X(gate_bf16, uint16_t, w->gate, 1) \
	X(decay_logit_bf16, uint16_t, w->decay, 1) \
	X(latent_bf16, uint16_t, w->latent, 0) \
	X(kv_slot_bf16, uint16_t, K3_MLA_KV_A_DIM, 1) \
	X(attention_out_bf16, uint16_t, w->attention_out, 1) \
	X(shared_out_bf16, uint16_t, K3_HIDDEN, 1) \
	X(attnres_bank_bf16, uint16_t, (size_t)K3_ATTNRES_MAX_SOURCES * K3_HIDDEN, 1) \
	X(attnres_partial_bf16, uint16_t, K3_HIDDEN, 1) \
	X(kda_beta_logit, uint16_t, K3_KDA_HEADS, 1) \
	X(kda_write_gate_out, float, K3_KDA_HEADS, 1) \
	X(gate_up_bf16, uint16_t, w->gate_up, 1) \
	X(intermediate_bf16, uint16_t, w->intermediate, 1) \
	X(kda_retention, float, w->retention, 1) \
	X(router_logits, float, K3_EXPERTS, 0) \
	X(attnres_score_f32, float, K3_ATTNRES_MAX_SOURCES, 1) \
	X(latent_full_bf16, uint16_t, K3_ROUTED_EXPERT_HIDDEN, 0) \
	X(shared_mid_bf16, uint16_t, w->shared_mid, 1)

#define K3_SZ_Y(f, T, el, po, a16) d->scratch_bytes += ((size_t)(el) * sizeof(T) + 31u) & ~(size_t)15u;
#define K3_SZ_X(f, T, wd, a16) K3_SZ_Y(f, T, rows * (wd), 0, a16)
#define K3_CV_Y(f, T, el, po, a16) b->f = (T *)k3_carve(d, &off, (size_t)(el) * sizeof(T) + 16u);
#define K3_CV_X(f, T, wd, a16) K3_CV_Y(f, T, rows * (wd), 0, a16)
static int32_t K3DispCarveTp(SparkK3Dispatch *d, const SparkK3CreateArgs *c, size_t off)
{
	K3LayerBuffers *b = d->buffers_host;
	uint32_t td = c->tp_degree, ar = c->attention_rows;
	size_t qs = SparkK3KvShardQueryStride(ar, td), ps = SparkK3KvShardPartialStride(ar, td);
	b->kv_shard = SparkK3KvShardContext(c->tp_rank, td);
	b->shard_query_gathered_bf16 = (uint16_t *)k3_carve(d, &off, td * qs * sizeof(uint16_t));
	b->shard_partials_f32 = (float *)k3_carve(d, &off, td * ps * sizeof(float));
	b->shard_partials_received_f32 = (float *)k3_carve(d, &off, td * ps * sizeof(float));
	b->shard_received_floats = (uint64_t)td * ps;
	b->shard_gather_send = (uint8_t *)b->shard_partials_f32;
	b->shard_gather_keys = (const uint8_t *)b->shard_query_gathered_bf16;
	b->shard_gather_values_bytes = K3ExpandedValBytes(ar, td);
	b->shard_gather_values = b->shard_gather_values_bytes ? k3_carve(d, &off, b->shard_gather_values_bytes) : 0;
	b->shard_split_done_count = ar * ((K3_MLA_HEADS + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES);
	b->shard_split_done = (uint32_t *)k3_carve(d, &off, b->shard_split_done_count * sizeof(uint32_t) + 16u);
	d->pair_buffers = (K3LayerBuffers *)k3_dispatch_alloc(1u, sizeof(K3LayerBuffers));
	size_t gb = 3u * c->sequences * sizeof(uint32_t);
	size_t pb = (K3_DISPATCH_PAIR_IDENTITY + c->max_rows) * sizeof(uint32_t);
	uint32_t ok_g = d->pair_buffers && K3GpuMalloc(&d->gather_plan, gb) == 0
		&& SparkGpuMemset(d->gather_plan, 0, gb) == 0;
	if ( !ok_g || K3GpuMalloc(&d->pair_arrays, pb) || SparkGpuMemset(d->pair_arrays, 0, pb) ) {
		SparkK3DispatchDestroy(d);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	return SPARK_K3_DISPATCH_OK;
}

static int32_t K3DispCreateScratch(SparkK3Dispatch *d, const SparkK3CreateArgs *c)
{
	size_t off = 0u, rows = c->max_rows;
	const SparkK3ScratchWidths *w = &d->widths;
	size_t qs = c->tp_degree > 1u ? SparkK3KvShardQueryStride(c->attention_rows, c->tp_degree) : 0u;
	size_t query_elements = qs > rows * w->query ? qs : rows * w->query;
	d->scratch_bytes = 256u;
	K3_SCRATCH_SLOTS(K3_SZ_X, K3_SZ_Y)
	if ( c->tp_degree > 1u )
		d->scratch_bytes += SparkK3KvShardScratchBytes(c->attention_rows, c->tp_degree) + 96u +
			K3ExpandedValBytes(c->attention_rows, c->tp_degree) +
			c->attention_rows *
			((K3_MLA_HEADS + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * sizeof(uint32_t);
	if ( K3GpuMalloc(&d->scratch, d->scratch_bytes) != 0 ||
			SparkGpuMemset(d->scratch, 0, d->scratch_bytes) != 0 ) {
		SparkK3DispatchDestroy(d);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	K3LayerBuffers *b = d->buffers_host;
	K3_SCRATCH_SLOTS(K3_CV_X, K3_CV_Y)
	return c->tp_degree > 1u ? K3DispCarveTp(d, c, off) : SPARK_K3_DISPATCH_OK;
}

static int32_t K3DispCreatePools(SparkK3Dispatch *d, const SparkK3CreateArgs *c, uint32_t rank_heads)
{
	uint32_t mc = d->mla_count ? d->mla_count : 1u;
	if ( SparkGpuMemset(d->kda_state_pool, 0, d->state_bytes.kda_state) != 0 ||
			CudaStageAllocKvErrorN(&d->access_error_host, &d->access_error, mc) != 0 ) {
		SparkK3DispatchDestroy(d);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	d->mla_cache = (LmKvView *)k3_dispatch_alloc(mc, sizeof(LmKvView));
	d->weights = (K3LayerWeights *)k3_dispatch_alloc(d->layer_count, sizeof(K3LayerWeights));
	d->slice_state = (K3SliceState *)k3_dispatch_alloc(1u, sizeof(K3SliceState));
	d->buffers = d->buffers_host = (K3LayerBuffers *)k3_dispatch_alloc(1u, sizeof(K3LayerBuffers));
	if ( !d->mla_cache || !d->weights || !d->slice_state || !d->buffers ) {
		SparkK3DispatchDestroy(d);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	for ( uint32_t i = 0u; i < d->mla_count; ++i )
		d->mla_cache[i].access_error = d->access_error + i;
	K3SliceState *st = d->slice_state;
	for ( uint32_t l = 0u; l < K3_LAYERS; ++l )
		st->tap_output[l] = -1;
	st->kda_state = d->kda_state_pool;
	st->kda_q_window = d->kda_q_window_pool;
	st->kda_k_window = d->kda_k_window_pool;
	st->kda_v_window = d->kda_v_window_pool;
	st->mla_cache = d->mla_cache;
	st->sequences = c->sequences;
	st->kda_rank_heads = rank_heads;
	st->first_mla_index = d->first_layer / 4u;
	st->first_kda_index = d->first_layer - (d->first_layer / 4u);
	return K3DispCreateScratch(d, c);
}

static uint32_t K3DispCreateValid(const SparkK3Dispatch *d, const SparkK3CreateArgs *c,
		SparkK3KdaRankLayout *ly, SparkK3RankStateBytes *sp)
{
	if ( !d || !c || !c->sizing || !c->widths ) return 0u;
	if ( !c->sequences || !c->max_rows || !c->attention_rows || c->attention_rows > c->max_rows ) return 0u;
	if ( !c->sizing->layer_count || !SparkK3KdaRankLayoutFor(c->tp_degree, ly) ) return 0u;
	if ( !SparkK3RankStateBytesFor(c->sizing->kda_layer_count, c->sequences, c->tp_degree, sp) ) return 0u;
	return c->tp_degree <= 1u || (c->tp_rank < c->tp_degree && SparkK3KvShardFits(c->tp_degree, c->attention_rows));
}

int32_t SparkK3DispatchCreate(SparkK3Dispatch *d, const SparkK3CreateArgs *c)
{
	SparkK3KdaRankLayout ly;
	SparkK3RankStateBytes sp;
	if ( !K3DispCreateValid(d, c, &ly, &sp) ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	memset(d, 0, sizeof(*d));
	d->tp_degree = c->tp_degree;
	d->kda_rank_heads = ly.heads;
	d->state_bytes = sp;
	SparkGpuSetDevice(c->device);
	d->first_layer = c->sizing->first_layer;
	d->layer_count = c->sizing->layer_count;
	d->kda_count = c->sizing->kda_layer_count;
	d->mla_count = c->sizing->mla_layer_count;
	d->sequences = c->sequences;
	d->max_rows = c->max_rows;
	d->attention_rows = c->attention_rows;
	d->routes_capacity = c->max_rows * K3_TOP_K;
	d->kv_pages_per_view = c->kv_pages_per_view;
	d->kv_page_bytes = c->kv_page_bytes;
	d->widths = *c->widths;
	d->device = c->device;
	uint64_t ns = (uint64_t)d->kda_count * c->sequences;
	uint64_t sb = ns * ly.state_slot_bytes, qb = ns * ly.qk_window_slot_bytes, vb = ns * ly.v_window_slot_bytes;
	if ( sb + 2u * qb + vb != sp.kda_state + sp.kda_windows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	uint32_t ok_a = K3GpuMalloc(&d->kda_state_pool, sb) == 0
		&& K3GpuMalloc(&d->kda_q_window_pool, qb) == 0
		&& K3GpuMalloc(&d->kda_k_window_pool, qb) == 0
		&& K3GpuMalloc(&d->kda_v_window_pool, vb) == 0;
	uint32_t ok_z = ok_a && SparkGpuMemset(d->kda_q_window_pool, 0, qb) == 0
		&& SparkGpuMemset(d->kda_k_window_pool, 0, qb) == 0
		&& SparkGpuMemset(d->kda_v_window_pool, 0, vb) == 0;
	if ( !ok_z ) {
		SparkK3DispatchDestroy(d);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	return K3DispCreatePools(d, c, ly.heads);
}

static uint32_t K3AttachKvOk(const SparkK3Dispatch *d, const SparkK3KvAttachArgs *a)
{
	if ( !d || !a || !d->mla_cache || (!d->indexed) != (!a->index_pool) ) return 0u;
	if ( d->mla_count && (!a->pool || !a->page_table || !a->layer_stride_bytes) ) return 0u;
	if ( d->mla_count && (!a->page_table_stride || !a->pool_page_count) ) return 0u;
	if ( d->mla_count && (!a->sequence_count || a->sequence_count > d->sequences) ) return 0u;
	return !a->index_pool || (d->index_cache &&
		a->index_layer_stride_bytes >= (uint64_t)a->pool_page_count * (K3_INDEX_KV_PAGE_BYTES / d->tp_degree));
}

int32_t K3DispAttachKv(SparkK3Dispatch *d, const SparkK3KvAttachArgs *a)
{
	if ( !K3AttachKvOk(d, a) ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	d->kv_pool = a->pool;
	d->page_table = (uint32_t *)a->page_table;
	for ( uint32_t i = 0u; i < d->mla_count; ++i ) {
		LmKvView *v[2] = { &d->mla_cache[i], a->index_pool ? &d->index_cache[i] : 0 };
		uint8_t *pl[2] = { a->pool + i * a->layer_stride_bytes,
			a->index_pool ? a->index_pool + i * a->index_layer_stride_bytes : 0 };
		for ( uint32_t k = 0u; k < 2u; ++k )
			if ( v[k] ) {
				v[k]->pool = pl[k];
				v[k]->page_table = a->page_table;
				v[k]->page_table_stride = a->page_table_stride;
				v[k]->sequence_count = a->sequence_count;
				v[k]->pool_page_count = a->pool_page_count;
			}
	}
	if ( d->mla_count && d->buffers_host && d->buffers_host->kv_shard.degree > 1u )
		d->buffers_host->cache_shard = (LmKvShardView){ d->mla_cache[0], d->buffers_host->kv_shard };
	d->kv_attached = 1u;
	return SPARK_K3_DISPATCH_OK;
}

static int32_t K3DispAssignIdx(SparkK3Dispatch *d, uint64_t *sz, uint64_t ck, uint64_t sf, uint64_t wd)
{
	K3LayerBuffers *b = d->buffers_host;
	void *cv[10];
	uint64_t tot = 0u;
	for ( uint32_t i = 0u; i < 10u; i++ ) {
		cv[i] = d->index_scratch + tot;
		tot += (sz[i] + 255u) & ~(uint64_t)255u;
	}
	d->index_scratch_bytes = tot;
	for ( uint32_t i = 0u; i < d->mla_count; ++i )
		d->index_cache[i].access_error = d->index_access_error + i;
	b->index_query_bf16 = cv[0];
	b->index_key_bf16 = cv[1];
	b->index_head_bf16 = cv[2];
	b->index_scores = cv[3];
	b->index_score_floats = sf;
	b->index_send = cv[4];
	b->index_received = cv[5];
	b->index_bitmaps = cv[6];
	b->index_bitmap_words = (uint32_t)wd;
	b->index_selected = cv[7];
	b->index_error = cv[8];
	b->index_selected_own = cv[9];
	b->index_chunk_rows = (uint32_t)ck;
	d->slice_state->index_cache = d->index_cache;
	d->indexed = 1u;
	return SPARK_K3_DISPATCH_OK;
}

int32_t K3DispEnableIdx(SparkK3Dispatch *d)
{
	K3LayerBuffers *b = d ? d->buffers_host : 0;
	uint32_t bad = !b || d->indexed || d->kv_attached;
	if ( bad || d->tp_degree < 2u || !d->mla_count || b->kv_shard.degree != d->tp_degree )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	uint64_t r = d->attention_rows, ck = r < K3_DISPATCH_INDEX_CHUNK_ROWS ? r : K3_DISPATCH_INDEX_CHUNK_ROWS;
	uint64_t st = SparkKvShardGatherKeys(b->kv_shard, K3_MAX_CONTEXT), wd = LmIndexSelectBitmapWords(K3_MAX_CONTEXT);
	uint64_t sh = (ck + d->tp_degree - 1u) / d->tp_degree;
	uint64_t sz[10] = {
		r * K3_INDEX_QUERY * sizeof(uint16_t), r * K3_INDEX_DIM * sizeof(uint16_t),
		r * K3_INDEX_HEADS * sizeof(uint16_t), ck * st * sizeof(float),
		sh * d->tp_degree * K3_INDEX_TOPK * sizeof(K3IndexCandidate),
		(uint64_t)d->tp_degree * ck * K3_INDEX_TOPK * sizeof(K3IndexCandidate),
		ck * 2u * wd * sizeof(uint32_t), (r + d->tp_degree) * K3_INDEX_TOPK * sizeof(uint32_t),
		sizeof(LmFrameError), sh * K3_INDEX_TOPK * sizeof(uint32_t)
	};
	uint64_t tot = 0u;
	for ( uint32_t i = 0u; i < 10u; i++ )
		tot += (sz[i] + 255u) & ~(uint64_t)255u;
	d->index_cache = (LmKvView *)k3_dispatch_alloc(d->mla_count, sizeof(LmKvView));
	uint32_t ok_m = d->index_cache && K3GpuMalloc(&d->index_scratch, tot) == 0
		&& SparkGpuMemset(d->index_scratch, 0, tot) == 0;
	if ( !ok_m || CudaStageAllocKvErrorN(
			&d->index_access_error_host, &d->index_access_error, d->mla_count) ) {
		k3_dispatch_free(d->index_cache);
		d->index_cache = 0;
		CudaStageFreeKvErrorN(&d->index_access_error_host, &d->index_access_error);
		SparkGpuFree(d->index_scratch);
		d->index_scratch = 0;
		d->index_scratch_bytes = 0u;
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	return K3DispAssignIdx(d, sz, ck, ck * st, wd);
}

static int32_t K3DispCheckReq(const SparkK3Dispatch *d, const SparkK3BoundLayer *bound, uint32_t off)
{
	int32_t st = k3_require(bound, k3_req_every, (uint32_t)SPARK_K3_COUNT_OF(k3_req_every));
	if ( st != 0 ) return st;
	if ( SparkK3LayerIsMla(d->first_layer + off) ) {
		st = k3_require(bound, k3_req_mla, (uint32_t)SPARK_K3_COUNT_OF(k3_req_mla));
	} else {
		st = k3_require(bound, k3_req_kda, (uint32_t)SPARK_K3_COUNT_OF(k3_req_kda));
		if ( st == 0 ) st = K3RequireHeadTable(bound, "kda_decay_bias",
			(uint64_t)K3_KDA_QK_DIM * 4u);
		if ( st == 0 ) st = K3RequireHeadTable(bound, "kda_head_log_scale",
			(uint64_t)K3_KDA_HEADS * 4u);
	}
	if ( st != 0 ) return st;
	if ( bound->layer_is_dense ) return k3_require(bound, k3_req_dense, (uint32_t)SPARK_K3_COUNT_OF(k3_req_dense));
	st = k3_require(bound, k3_req_moe, (uint32_t)SPARK_K3_COUNT_OF(k3_req_moe));
	return st == 0 ? K3RequireFloatTable(bound, "router_bias", K3_EXPERTS) : st;
}

static int32_t K3DispFinishBind(SparkK3Dispatch *d, SparkK3Pack *pack, SparkWeightdLazyPack *lazy, uint32_t lc)
{
	SparkK3ScratchWidths needs;
	SparkK3PackEntry entry;
	int32_t st = K3PackRankDims(pack, d->first_layer, lc, d->buffers);
	if ( st != 0 ) return st;
	uint32_t kh = d->buffers->kda_qkvb_rows ? d->buffers->kda_heads_rank : (uint32_t)K3_KDA_HEADS;
	if ( kh != d->kda_rank_heads ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	K3ScratchWidthsFor(d->buffers, &needs);
	if ( !K3ScratchFits(&needs, &d->widths) ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	d->buffers_host->attnres_out_weight = 0;
	if ( !SparkK3PackLoadEntry(pack, "model.attnres_out_weight", &entry) ) {
		const void *sl = 0;
		st = SparkWeightdLazyPackSlice(lazy, pack->payload_base + entry.payload_offset, entry.bytes, &sl);
		if ( st != 0 ) return st;
		d->buffers_host->attnres_out_weight = sl;
	}
	d->buffers_host->router_bias = 0;
	return K3DispatchMhaPrepare(d, d->weights, lc);
}

static int32_t K3DispBindLayer(SparkK3Dispatch *d, SparkK3Pack *pack, SparkWeightdLazyPack *lazy,
		const SparkK3BoundLayer *bd, uint32_t off)
{
	K3LayerWeights *w = &d->weights[off];
	for ( uint32_t i = 0u; i < (uint32_t)(sizeof(k3_weight_binds) / sizeof(k3_weight_binds[0])); ++i ) {
		const char *nm = k3_weight_binds[i].name;
		size_t n = strlen(nm);
		if ( n >= 16u && (!strcmp(nm + n - 16u, "expert_w1_weight") || !strcmp(nm + n - 16u, "expert_w2_weight")) )
			continue;
		const SparkK3PackEntry *e = SparkK3BoundEntry(bd, nm);
		if ( !e ) continue;
		const void *pl = 0;
		int32_t st = SparkWeightdLazyPackSlice(lazy, pack->payload_base + e->payload_offset, e->bytes, &pl);
		if ( st != 0 ) return st;
		if ( pl ) memcpy((char *)w + k3_weight_binds[i].offset, &pl, sizeof(pl));
	}
	w->expert_interleave = !bd->layer_is_dense;
	char wn[128];
	uint32_t tk = 0u;
	snprintf(wn, sizeof(wn), "model.layers.%u.expert_w1_weight", d->first_layer + off);
	uint32_t has_tk = w->expert_interleave && !SparkK3PackLoadInterleaveTileK(pack, wn, &tk);
	w->expert_tile_k = (has_tk && (tk == 128u || tk == 32u)) ? tk : 128u;
	return K3DispCheckReq(d, bd, off);
}

int32_t K3DispBindWeights(SparkK3Dispatch *d, SparkK3Pack *pack, SparkK3BoundLayer *bounds,
		uint32_t lc, SparkWeightdLazyPack *lazy)
{
	if ( !d || !pack || !bounds || !lazy ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( lc != d->layer_count ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( !d->weights ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	memset(d->weights, 0, lc * sizeof(K3LayerWeights));
	int32_t st = SPARK_K3_DISPATCH_OK;
	for ( uint32_t off = 0u; off < lc && st == 0; ++off )
		st = K3DispBindLayer(d, pack, lazy, &bounds[off], off);
	if ( st == 0 )
		st = K3DispFinishBind(d, pack, lazy, lc);
	if ( st != 0 )
		memset(d->weights, 0, lc * sizeof(K3LayerWeights));
	return st;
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
	K3_STATIC_ASSERT((K3_HIDDEN * sizeof(uint16_t)) % 16u == 0 &&
		(K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t)) % 16u == 0 &&
		(K3_EXPERTS * sizeof(float)) % 16u == 0, "unaligned pair-view strides are 16-byte aligned");
	const SparkK3ScratchWidths *w = &d->widths;
	size_t r = rows_a;
	*b = *a;
#define K3_PR_Y(f, T, el, po, a16) b->f = (a16) ? K3_PAIR_ALIGN16(T, a->f + (po)) : (a->f + (po));
#define K3_PR_X(f, T, wd, a16) K3_PR_Y(f, T, 0, r * (wd), a16)
	K3_SCRATCH_SLOTS(K3_PR_X, K3_PR_Y)
#undef K3_PR_X
#undef K3_PR_Y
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

typedef struct K3DispGatherReq {
	uint32_t rows, seq, ctx, first, pctx, pmost;
	uint64_t roff, srounds;
	SparkGpuStream stream;
} K3DispGatherReq;

static int32_t K3AttachGatherPlan(
		const SparkK3Dispatch *d, uint32_t seq, uint32_t ctx, uint32_t most, SparkGpuStream sm)
{
	K3LayerBuffers *b = d->buffers_host;
	if ( K3Skl2_k3_dispatch_gather_plan_32(1u, 1u, 1u, 0u, 1u, sm, d->gather_plan, d->sequences, seq, ctx) != 0 )
		SPARK_FAIL(-1);
	b->shard_gather_most_keys = most;
	b->shard_gather_list = d->gather_plan;
	b->shard_gather_offset = d->gather_plan + d->sequences;
	b->shard_gather_context = d->gather_plan + 2u * d->sequences;
	return 1;
}

static int32_t K3GatherFinish(SparkK3Dispatch *d, const K3DispGatherReq *g)
{
	K3LayerBuffers *b = d->buffers_host;
	uint32_t deg = b->kv_shard.degree;
	uint32_t most = SparkKvShardGatherKeys(b->kv_shard, g->ctx), hd = SparkK3KvShardHeads(deg);
	uint64_t unit = (uint64_t)K3_HIDDEN * 2u, kb = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	uint64_t units = ((uint64_t)most * kb + unit - 1u) / unit, wk = K3GatherWinKeys(d->attention_rows, deg);
	uint32_t exp_ok = !d->indexed && b->shard_gather_values && g->rows >= K3_DISPATCH_EXPANDED_MIN_ROWS;
	if ( exp_ok && wk && !(hd % K3_EXPANDED_PREFILL_HEADS) &&
			b->shard_gather_values_bytes >= (uint64_t)deg * wk * hd * K3_V_HEAD_DIM * 2u ) {
		uint64_t ps = ((uint64_t)most + wk - 1u) / wk;
		if ( ps == 1u || b->shard_gather_windows > 1u || units * unit <= g->roff ) {
			if ( ps > 1u && b->shard_gather_windows <= 1u )
				b->shard_gather_running = (float *)(b->shard_gather_send + g->roff);
			b->shard_gather_expanded = 1u;
			b->shard_gather_passes = (uint32_t)ps;
			b->shard_gather_value_keys = (uint32_t)wk;
		}
	}
	uint64_t gr = SparkTpMeshDirectChunks(units * K3_HIDDEN * deg, deg,
		SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES);
	uint64_t qpu = SparkK3KvShardQuerySequences(g->rows, deg) + SparkK3KvShardPartialSequences(g->rows, deg);
	if ( g->rows <= d->attention_rows && SparkKvShardExchangeCostNs(gr, (uint64_t)(deg - 1u) * units * unit) >=
			SparkKvShardExchangeCostNs(g->srounds, (uint64_t)(deg - 1u) * qpu * unit) )
		return 0;
	if ( K3AttachGatherPlan(d, g->seq, g->ctx, most, g->stream) < 0 ) return -1;
	b->shard_gather = 1u;
	b->shard_gather_history = b->shard_gather_windows > 1u && g->first < g->ctx
		? K3DispatchGatherHistory(b->kv_shard, b->shard_gather_windows, b->shard_gather_window_keys, g->first) : 0u;
	return 1;
}

static int32_t K3GatherIndirect(SparkK3Dispatch *d, K3DispGatherReq *g)
{
	K3LayerBuffers *b = d->buffers_host;
	uint32_t deg = b->kv_shard.degree, most = SparkKvShardGatherKeys(b->kv_shard, g->ctx);
	uint64_t unit = (uint64_t)K3_HIDDEN * 2u, kb = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	uint64_t units = ((uint64_t)most * kb + unit - 1u) / unit;
	uint64_t land = SparkK3KvShardQueryStride(d->attention_rows, deg) / K3_HIDDEN;
	uint64_t sb = (uint64_t)deg * SparkK3KvShardPartialStride(d->attention_rows, deg) * 4u;
	uint64_t rb = (uint64_t)d->max_rows *
		SparkK3KvShardHeads(deg) * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK) * 4u;
	uint64_t wk = K3GatherWinKeys(d->attention_rows, deg);
	g->roff = sb > rb ? (sb - rb) / 256u * 256u : 0u;
	if ( d->indexed && units > land ) return 0;
	if ( units <= land ) {
		if ( units * unit > sb ) return 0;
		b->shard_gather_windows = 1u;
		b->shard_gather_window_keys = 0u;
		b->shard_gather_buffer_bytes = 0u;
		b->shard_gather_running = 0;
		b->shard_gather_stride = units * unit;
	} else {
		if ( !wk || (wk * kb) % unit || (uint64_t)most * kb > g->roff ) return 0;
		b->shard_gather_windows = (uint32_t)(((uint64_t)most + wk - 1u) / wk);
		b->shard_gather_window_keys = (uint32_t)wk;
		b->shard_gather_buffer_bytes = (uint64_t)deg * (land / 2u) * unit;
		b->shard_gather_running = (float *)(b->shard_gather_send + g->roff);
		b->shard_gather_stride = wk * kb;
	}
	b->shard_gather_window = 0u;
	return K3GatherFinish(d, g);
}

static int32_t K3GatherDirect(const SparkK3Dispatch *d, const K3DispGatherReq *g)
{
	K3LayerBuffers *b = d->buffers_host;
	uint32_t deg = b->kv_shard.degree, hd = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS);
	uint64_t unit = (uint64_t)K3_HIDDEN * 2u, kb = (uint64_t)K3_MLA_KV_A_DIM * 2u;
	uint64_t pu = g->pmost ? ((uint64_t)g->pmost * kb + unit - 1u) / unit : 0u;
	uint64_t gr = pu ? SparkTpMeshDirectChunks(pu * K3_HIDDEN * deg, deg,
		SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES) : 0u;
	uint64_t qpu = SparkK3KvShardQuerySequences(g->rows, deg) + SparkK3KvShardPartialSequences(g->rows, deg);
	if ( pu && SparkKvShardExchangeCostNs(gr, (uint64_t)(deg - 1u) * pu * unit) >=
			SparkKvShardExchangeCostNs(g->srounds, (uint64_t)(deg - 1u) * qpu * unit) )
		return 0;
	if ( K3AttachGatherPlan(d, g->seq, g->pctx, g->pmost, g->stream) < 0 ) return -1;
	b->shard_gather = b->shard_gather_direct = 1u;
	b->shard_gather_prior_ctx = g->pctx;
	b->shard_gather_total_ctx = g->ctx;
	b->shard_gather_windows = g->pctx ? 1u : 0u;
	b->shard_gather_window_keys = 0u;
	b->shard_gather_buffer_bytes = 0u;
	b->shard_gather_running = 0;
	b->shard_gather_stride = pu * unit;
	b->shard_gather_window = 0u;
	uint32_t exp_ok = !d->indexed && b->shard_gather_values && g->rows >= K3_DISPATCH_EXPANDED_MIN_ROWS;
	if ( exp_ok && !(hd % K3_EXPANDED_PREFILL_HEADS) &&
			(uint64_t)g->ctx * hd * K3_V_HEAD_DIM * 2u <= b->shard_gather_values_bytes ) {
		b->shard_gather_expanded = b->shard_gather_passes = 1u;
		b->shard_gather_value_keys = g->ctx;
	}
	return 1;
}

static void K3ClearGather(K3LayerBuffers *b)
{
	b->shard_gather = b->shard_gather_expanded = b->shard_gather_passes = b->shard_gather_value_keys = 0u;
	b->shard_gather_history = b->shard_gather_prefetched = b->shard_gather_prior_ctx = 0u;
	b->shard_gather_total_ctx = b->shard_gather_direct = b->shard_mha = 0u;
}

static int32_t K3DispatchGatherPlan(SparkK3Dispatch *d, const SparkK3StepCall *sc)
{
	K3LayerBuffers *b = d->buffers_host;
	const SparkK3StepInput *in = sc->in;
	uint32_t deg = b->kv_shard.degree, ctx = in->gather_context, r = sc->rows;
	uint32_t most = SparkKvShardGatherKeys(b->kv_shard, ctx);
	uint64_t u = K3_HIDDEN * 2u, kb = K3_MLA_KV_A_DIM * 2u;
	uint64_t sb = (uint64_t)deg * SparkK3KvShardPartialStride(d->attention_rows, deg) * 4u;
	uint64_t sr = SparkTpMeshDirectChunks(SparkK3KvShardQuerySequences(r, deg) * K3_HIDDEN * deg,
		deg, SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES) +
		SparkTpMeshAllToAllChunks(SparkK3KvShardPartialSequences(r, deg) * K3_HIDDEN, deg, SPARK_WEIGHTD_MESH_SLOT_BYTES);
	K3ClearGather(b);
	if ( !d->gather_plan || in->gather_sequence >= d->sequences || !most ) return 0;
	uint32_t pc = ctx > r ? ctx - r : 0u, pm = pc ? SparkKvShardGatherKeys(b->kv_shard, pc) : 0u;
	uint64_t pu = pm ? (pm * kb + u - 1u) / u : 0u, rc = b->shard_received_floats * 4u;
	uint64_t qc = (uint64_t)deg * SparkK3KvShardQueryStride(d->attention_rows, deg) * 2u;
	uint64_t ub = (r + 7u) / 8u, uc = 8u * K3_INDEX_TOPK, uby = ub * uc * 4u + ((ub * uc + 15u) & ~15ull) + ub * 4u;
	uint32_t da = (r <= d->attention_rows || !d->indexed) && !(K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) & 1u);
	uint32_t db = (!in->gather_first || in->gather_first == pc) && ctx * kb <= qc && pu * u <= sb;
	K3DispGatherReq g = { r, in->gather_sequence, ctx, in->gather_first, pc, pm, 0u, sr, sc->stream };
	uint32_t dc = deg * pu * u <= rc && (!d->indexed || uby <= rc);
	return (da && db && dc) ? K3GatherDirect(d, &g) : K3GatherIndirect(d, &g);
}

static int32_t K3DispatchMhaPlan(SparkK3Dispatch *d, const SparkK3StepCall *sc)
{
	K3LayerBuffers *b = d->buffers_host;
	const SparkK3StepInput *in = sc->in;
	uint32_t most = SparkKvShardGatherKeys(b->kv_shard, in->gather_context);
	uint64_t sb = (uint64_t)b->kv_shard.degree *
		SparkK3KvShardPartialStride(d->attention_rows, b->kv_shard.degree) * sizeof(float);
	uint32_t ok_s = d->mha_keys && d->gather_plan && sc->sequences == 1u && in->gather_sequence < d->sequences;
	uint32_t ok_r = sc->rows >= K3_DISPATCH_MHA_MIN_ROWS && sc->rows <= d->attention_rows
		&& in->gather_context >= K3_DISPATCH_MHA_MIN_CONTEXT && most;
	if ( !ok_s || !ok_r || (uint64_t)most * K3_MHA_KEY_ELEMENTS * sizeof(uint16_t) > b->shard_mha_keys_bytes ||
			(uint64_t)most * K3_MLA_KV_A_DIM * sizeof(uint16_t) > sb )
		return 0;
	if ( K3AttachGatherPlan(d, in->gather_sequence, in->gather_context, most, sc->stream) < 0 ) return -1;
	b->shard_mha = 1u;
	return 1;
}

static int32_t K3DispRunPair(SparkK3Dispatch *d, const SparkK3StepCall *sc, uint32_t ra, uint32_t rb)
{
	K3LayerBuffers *b = d->buffers_host;
	if ( K3Skl2_k3_dispatch_pair_256((sc->rows + 255u) / 256u, 1u, 1u, 0u, 1u,
			sc->stream, d->pair_arrays, ra, rb) != 0 )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	K3DispatchPairView(d, b, d->pair_buffers, ra);
	if ( !K3PairReady(d->slice_state, b, d->pair_buffers, ra, rb) )
		return 1;
	const uint32_t *rbeg = b->sequence_row_begin, *ridx = b->sequence_row_indices, *doff = b->dense_row_offset;
	uint32_t *dtl = b->dense_tile_prefix;
	b->sequence_row_begin = d->pair_arrays;
	b->sequence_row_indices = d->pair_arrays + K3_DISPATCH_PAIR_IDENTITY;
	b->dense_row_offset = d->pair_arrays + 4u;
	b->dense_tile_prefix = d->pair_arrays + 8u;
	d->pair_rows[0] = ra;
	d->pair_rows[1] = rb;
	d->pair_active = 1u;
	int32_t st = K3StageSlicePair(&(K3StageArgs){ d->weights, d->slice_state, d->buffers,
		d->pair_buffers, 0, 0, 0, d->first_layer, d->layer_count, ra, rb, 0u, sc->commit,
		0u, 0u, sc->multiprocessors, sc->stream });
	d->pair_active = 0u;
	b->sequence_row_begin = rbeg;
	b->sequence_row_indices = ridx;
	b->dense_row_offset = doff;
	b->dense_tile_prefix = dtl;
	if ( st == LM_LAUNCH_OK ) d->pair_waves++;
	return st;
}

static int32_t K3DispStepLaunch(SparkK3Dispatch *d, const SparkK3StepCall *sc)
{
	K3LayerBuffers *b = d->buffers_host;
	const SparkK3StepInput *in = sc->in;
	uint32_t pr_a = b->shard_gather && !d->indexed && in->pair_rows && sc->sequences == 1u;
	uint32_t pr_b = d->pair_buffers && d->pair_arrays && d->widths.latent == K3_ROUTED_EXPERT_HIDDEN;
	if ( pr_a && pr_b && in->pair_rows < sc->rows ) {
		int32_t pr = K3DispRunPair(d, sc, in->pair_rows, sc->rows - in->pair_rows);
		if ( pr <= 0 ) return pr;
	}
	if ( sc->rows > d->attention_rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	d->slice_state->replay_active = !sc->commit;
	int32_t st = K3StageSlice(&(K3StageArgs){ d->weights, d->slice_state, d->buffers, 0, 0, 0, 0,
		d->first_layer, d->layer_count, sc->rows, 0u, sc->sequences, sc->commit, sc->packed_rows,
		sc->context, sc->multiprocessors, sc->stream });
	d->slice_state->replay_active = 0u;
	return st;
}

static int32_t K3DispPlanWave(SparkK3Dispatch *d, const SparkK3StepCall *sc)
{
	const SparkK3StepInput *in = sc->in;
	int32_t mha = d->indexed ? 0 : K3DispatchMhaPlan(d, sc);
	uint32_t wg = in->gather_context >= 512u || (in->gather_context && sc->rows > d->attention_rows);
	int32_t gth = (!mha && wg && sc->sequences == 1u) ? K3DispatchGatherPlan(d, sc) : 0;
	if ( mha < 0 || gth < 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	if ( mha > 0 ) d->mla_mha_waves++;
	else if ( gth > 0 ) d->mla_gather_waves++;
	else d->mla_scatter_waves++;
	return (!mha && !gth && sc->rows > d->attention_rows) ? SPARK_K3_DISPATCH_ERR_CAPACITY : 0;
}

static int32_t K3DispStepExec(SparkK3Dispatch *d, const SparkK3StepCall *sc)
{
	K3LayerBuffers *b = d->buffers_host;
	if ( d->indexed ) K3LayerIndexPlan(b, sc->context);
	if ( d->indexed && sc->rows > d->attention_rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	if ( b->kv_shard.degree > 1u && sc->rows > LM_SKINNY_ROWS_WIDE && sc->commit ) {
		int32_t pw = K3DispPlanWave(d, sc);
		if ( pw ) return pw;
	}
	if ( !sc->commit && (!d->replay_rows || sc->rows > d->replay_rows || sc->in->pair_rows) )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	return K3DispStepLaunch(d, sc);
}

static uint32_t K3PairStepOk(const SparkK3Dispatch *d, const K3LayerBuffers *b, const SparkK3StepCall *sc)
{
	const SparkK3StepInput *in = sc->in;
	if ( b->kv_shard.degree < 2u || sc->sequences != 1u || !sc->commit || !in->pair_rows ) return 0u;
	if ( in->pair_rows > d->attention_rows || sc->rows - in->pair_rows > d->attention_rows ) return 0u;
	if ( !in->gather_context || !d->pair_buffers || !d->pair_arrays ) return 0u;
	return d->widths.latent == K3_ROUTED_EXPERT_HIDDEN;
}

int32_t SparkK3DispatchStep(SparkK3Dispatch *d, const SparkK3StepCall *sc)
{
	if ( !d || !sc || !sc->in || !sc->rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( sc->rows > d->max_rows || !sc->sequences || sc->sequences > d->sequences )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( K3DispShardRows(d, sc->rows) != 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	SparkGpuSetDevice(d->device);
	K3LayerBuffers *b = d->buffers_host;
	const SparkK3StepInput *in = sc->in;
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
	b->row_invariant = !sc->commit;
	b->prefill_wave = in->prefill_wave && sc->commit;
	K3ClearGather(b);
	if ( sc->rows > d->attention_rows && !K3PairStepOk(d, b, sc) )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	return K3DispStepExec(d, sc);
}

int32_t SparkK3DispatchKeep(SparkK3Dispatch *d, const SparkK3KeepCall *kc)
{
	if ( !d || !kc || !d->replay_rows || !kc->rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( kc->rows > d->replay_rows || !kc->sequences || kc->sequences > d->sequences )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( !kc->sequence_row_begin || !kc->state_index || !kc->kept ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	SparkGpuSetDevice(d->device);
	K3LayerBuffers *b = d->buffers_host;
	b->sequence_row_begin = kc->sequence_row_begin;
	b->sequence_row_indices = kc->sequence_row_indices;
	b->kda_state_index = kc->state_index;
	d->slice_state->replay_active = 1u;
	int32_t st = K3StageFold(&(K3StageArgs){ d->weights, d->slice_state, d->buffers, 0,
		kc->sequence_row_begin, kc->sequence_row_indices, kc->kept, d->first_layer, d->layer_count,
		kc->rows, 0u, kc->sequences, 0u, 0u, 0u, kc->multiprocessors, kc->stream });
	d->slice_state->replay_active = 0u;
	if ( st != LM_LAUNCH_OK || SparkGpuPeekAtLastError() != 0 )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	return SPARK_K3_DISPATCH_OK;
}
