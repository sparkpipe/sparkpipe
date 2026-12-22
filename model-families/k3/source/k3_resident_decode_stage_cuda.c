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

#ifdef __cplusplus
extern "C" {
#endif
int32_t K3StageSlice(const void *layer_weights, const void *slice_state, void *layer_buffers, uint32_t first_layer,
	uint32_t layer_count, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t packed_rows, uint32_t context,
	uint32_t multiprocessors, void *stream);
int32_t K3StageFold(const void *layer_weights, const void *slice_state, void *layer_buffers, uint32_t first_layer,
	uint32_t layer_count, uint32_t sequences, const uint32_t *verify_row_begin, const uint32_t *verify_row_indices,
	const uint32_t *accepted, uint32_t slab_rows, uint32_t multiprocessors, void *stream);
int32_t K3StageSlicePair(const void *layer_weights, const void *slice_state, void *buffers_a, void *buffers_b,
	uint32_t first_layer, uint32_t layer_count, uint32_t rows_a, uint32_t rows_b, uint32_t commit, uint32_t multiprocessors, void *stream);
#ifdef __cplusplus
}
#endif

#define K3_DISPATCH_PAIR_IDENTITY 16u
#define K3_DISPATCH_GATHER_WINDOW_GRAIN 224u
#define K3_DISPATCH_INDEX_CHUNK_ROWS 256u
#define K3_DISPATCH_EXPANDED_MIN_ROWS 256u
#define K3_DISPATCH_MHA_MIN_ROWS 256u
#define K3_DISPATCH_MHA_MIN_CONTEXT 262144u

K3_STATIC_ASSERT(K3_DISPATCH_GATHER_WINDOW_GRAIN % LM_PREFILL_ATTN_TILE == 0u, "a gather window starts on an attention key tile");
K3_STATIC_ASSERT((K3_DISPATCH_GATHER_WINDOW_GRAIN * K3_MLA_KV_A_DIM * sizeof(uint16_t)) % (K3_HIDDEN * sizeof(uint16_t)) == 0u, "a gather window fills whole exchange units");
K3_STATIC_ASSERT(K3_DISPATCH_GATHER_WINDOW_GRAIN % K3_EXPANDED_PREFILL_TILE == 0u, "an expanded value pass starts on an expanded key tile");

static uint64_t K3DispatchGatherWindowKeys(uint32_t max_rows, uint32_t degree)
{
	const uint64_t unit = (uint64_t)K3_HIDDEN * sizeof(uint16_t), key_bytes = (uint64_t)K3_MLA_KV_A_DIM * sizeof(uint16_t);
	const uint64_t landing_units = SparkK3KvShardQueryStride(max_rows, degree) / K3_HIDDEN;
	return (landing_units / 2u * unit / key_bytes) / K3_DISPATCH_GATHER_WINDOW_GRAIN * K3_DISPATCH_GATHER_WINDOW_GRAIN;
}

static uint64_t K3DispatchExpandedValueBytes(uint32_t max_rows, uint32_t degree)
{
	return (uint64_t)degree * K3DispatchGatherWindowKeys(max_rows, degree) * SparkK3KvShardHeads(degree) * K3_V_HEAD_DIM * sizeof(uint16_t);
}

#include "k3_weight_binds.h"

static const char *const k3_required_every[] = { "attn_norm_weight", "mlp_norm_weight", "attnres_attn_weight", "attnres_mlp_weight" };
static const char *const k3_required_kda[] = {
	"kda_qkv_beta_weight", "kda_decay_down_weight", "kda_q_conv_weight", "kda_k_conv_weight", "kda_v_conv_weight",
	"kda_decay_up_weight", "kda_decay_bias", "kda_head_log_scale", "kda_gate_weight", "kda_out_norm_weight", "kda_out_weight" };
static const char *const k3_required_mla[] = {
	"mla_q_down_weight", "mla_q_norm_weight", "mla_q_up_weight", "mla_kv_a_weight",
	"mla_kv_a_norm_weight", "mla_kv_b_value_weight", "mla_gate_weight", "mla_out_weight" };
static const char *const k3_required_moe[] = {
	"router_weight", "router_bias", "routed_down_weight", "routed_up_weight", "routed_norm_weight",
	"expert_w1_weight", "expert_w2_weight", "shared_w1_weight", "shared_w2_weight" };
static const char *const k3_required_dense[] = { "dense_gate_up_weight", "dense_down_weight" };

static int32_t k3_require(const SparkK3BoundLayer *bound, const char *const *names, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		if ( SparkK3BoundEntry(bound, names[i]) == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	return SPARK_K3_DISPATCH_OK;
}

static int32_t k3_require_whole_head_table(const SparkK3BoundLayer *bound, const char *name, uint64_t bytes)
{
	const SparkK3PackEntry *entry = SparkK3BoundEntry(bound, name);
	if ( entry != 0 && entry->bytes == bytes ) return SPARK_K3_DISPATCH_OK;
	fprintf(stderr, "sparkpipe_k3: %s holds %llu bytes, the per-head table must carry all %u heads (%llu bytes)\n",
		name, (unsigned long long)(entry != 0 ? entry->bytes : 0u), K3_KDA_HEADS, (unsigned long long)bytes);
	SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
}

static int32_t k3_require_f32_table(const SparkK3BoundLayer *bound, const char *name, uint32_t count)
{
	const SparkK3PackEntry *entry = SparkK3BoundEntry(bound, name);
	if ( entry != 0 && entry->kind == SPARK_K3_PACK_KIND_F32 && entry->bytes == (uint64_t)count * sizeof(float) )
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
	w->value = K3Max(K3Max(kda_heads * K3_KDA_VALUE_DIM, mla_heads * K3_V_HEAD_DIM), K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM));
	w->gate = K3Max(K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM), K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM));
	w->decay = K3_RANK_DIM(b, kda_decay_up_rows, K3_KDA_QK_DIM);
	w->latent = cells != 0u ? K3Max(K3Max(K3_KDA_KEY_DIM, K3_Q_LORA_RANK + K3_MLA_KV_A_DIM), K3Max(slice + router, K3_ROUTED_EXPERT_HIDDEN)) : K3_TOP_K * K3_ROUTED_EXPERT_HIDDEN;
	w->attention_out = K3Max(K3Max(K3_HIDDEN, mla_heads * K3_KV_LORA_RANK), kda_heads * K3_KDA_VALUE_DIM);
	w->gate_up = K3Max(K3_TOP_K * K3Max(w1, K3_ROUTED_EXPERT_HIDDEN),
		K3Max(K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u), K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u)));
	w->intermediate = K3Max(K3_TOP_K * (w1 / 2u),
		K3Max(K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE), K3_RANK_DIM(b, dense_down_input, K3_DENSE_INTERMEDIATE)));
	w->retention = kda_heads * K3_KDA_KEY_DIM;
	w->shared_mid = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
	w->fused = cells != 0u ? K3Max(K3_HIDDEN, K3Max((slice + router) * ranks, K3_Q_LORA_RANK + K3_MLA_KV_A_DIM)) : K3_TOP_K * K3_EXPERT_INTERMEDIATE * 2u;
}

static uint32_t K3ScratchFits(const SparkK3ScratchWidths *needs, const SparkK3ScratchWidths *capacity)
{
	static const char *const names[] = { "qkvb", "query", "key", "value", "gate", "decay", "latent",
		"attention_out", "gate_up", "intermediate", "retention", "shared_mid", "fused" };
	const uint32_t *need = (const uint32_t *)needs, *have = (const uint32_t *)capacity;
	uint32_t fits = 1u;
	K3_STATIC_ASSERT(sizeof(SparkK3ScratchWidths) == sizeof(names) / sizeof(names[0]) * sizeof(uint32_t), "every scratch width has a name");
	for ( uint32_t i = 0u; i < sizeof(names) / sizeof(names[0]); ++i )
		if ( need[i] > have[i] )
		{
			fprintf(stderr, "sparkpipe_k3: bound weights need %u %s elements per row, scratch holds %u\n", need[i], names[i], have[i]);
			fits = 0u;
		}
	return fits;
}

static int32_t K3PackRankDims(SparkK3Pack *pack, uint32_t first_layer, uint32_t layer_count, K3LayerBuffers *b)
{
	SparkK3SliceKindLayers kinds;
	SparkK3SliceKindLayersFor(first_layer, layer_count, &kinds);
	const struct { uint32_t layer; const char *name; uint32_t *dst; uint32_t axis; uint32_t rank; } specs[] = {
		{ kinds.kda, "kda_qkv_beta_weight", &b->kda_qkvb_rows, 0u, 2u },
		{ kinds.kda, "kda_gate_weight", &b->kda_gate_rows, 0u, 2u },
		{ kinds.kda, "kda_decay_up_weight", &b->kda_decay_up_rows, 0u, 2u },
		{ kinds.kda, "kda_out_weight", &b->kda_out_input, 1u, 2u },
		{ kinds.mla, "mla_q_up_weight", &b->mla_q_up_rows, 0u, 2u },
		{ kinds.mla, "mla_gate_weight", &b->mla_gate_rows, 0u, 2u },
		{ kinds.mla, "mla_out_weight", &b->mla_out_input, 1u, 2u },
		{ kinds.routed, "routed_down_weight", &b->routed_down_rows, 0u, 2u },
		{ kinds.routed, "routed_up_weight", &b->routed_up_input, 1u, 2u },
		{ kinds.routed, "expert_w1_weight", &b->expert_w1_output, 1u, 2u },
		{ kinds.routed, "shared_w1_weight", &b->shared_w1_rows, 0u, 2u },
		{ kinds.routed, "shared_w2_weight", &b->shared_w2_input, 1u, 2u },
		{ kinds.routed, "expert_w2_weight", &b->expert_w2_input, 2u, 3u },
		{ kinds.dense, "dense_gate_up_weight", &b->dense_gate_up_rows, 0u, 2u },
		{ kinds.dense, "dense_down_weight", &b->dense_down_input, 1u, 2u }
	};
	for ( uint32_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i )
	{
		char dim_name[96];
		SparkK3PackEntry e;
		if ( specs[i].layer == SPARK_K3_SLICE_NO_LAYER ) continue;
		snprintf(dim_name, sizeof(dim_name), "model.layers.%u.%s", specs[i].layer, specs[i].name);
		if ( SparkK3PackLoadEntry(pack, dim_name, &e) != 0 || e.shape_count < specs[i].rank || e.shape[specs[i].axis] == 0u )
		{
			fprintf(stderr, "sparkpipe_k3: rank dimension missing %s\n", dim_name);
			return SPARK_K3_DISPATCH_ERR_BIND;
		}
		*specs[i].dst = (uint32_t)e.shape[specs[i].axis];
	}
	if ( b->kda_qkvb_rows != 0u ) b->kda_heads_rank = b->kda_qkvb_rows / 385u;
	if ( b->mla_gate_rows != 0u ) b->mla_heads_rank = b->mla_gate_rows / K3_V_HEAD_DIM;
	return SPARK_K3_DISPATCH_OK;
}

int32_t SparkK3DispatchScratchWidths(SparkK3Pack *pack, uint32_t first_layer, uint32_t layer_count,
	uint32_t tp_degree, SparkK3ScratchWidths *widths)
{
	if ( pack == 0 || widths == 0 || layer_count == 0u ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	K3LayerBuffers *dims = (K3LayerBuffers *)calloc(1u, sizeof(K3LayerBuffers));
	if ( dims == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	dims->tp_sharded = tp_degree > 1u ? 1u : 0u;
	int32_t status = K3PackRankDims(pack, first_layer, layer_count, dims);
	if ( status == SPARK_K3_DISPATCH_OK && K3ProjectionShapes(dims) != LM_LAUNCH_OK ) status = SPARK_K3_DISPATCH_ERR_BIND;
	if ( status == SPARK_K3_DISPATCH_OK && tp_degree > 1u && dims->expert_w1_output != 0u && !K3_EXPERT_CELLS(dims) )
	{
		fprintf(stderr, "sparkpipe_k3: fatal: this pack splits its experts by K (w1 output %u) and a TP%u lane runs only cell-split experts; "
			"run tools/k3_reshard_cells.py on the pack\n", dims->expert_w1_output, tp_degree);
		status = SPARK_K3_DISPATCH_ERR_BIND;
	}
	if ( status == SPARK_K3_DISPATCH_OK ) K3ScratchWidthsFor(dims, widths);
	free(dims);
	return status;
}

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
	X(attnres_bank_bf16, uint16_t, (size_t)K3_ATTNRES_MAX_SOURCES * rows * K3_HIDDEN, (size_t)K3_ATTNRES_MAX_SOURCES * r * K3_HIDDEN, 1) \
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

int32_t SparkK3DispatchCreate(SparkK3Dispatch *d, const SparkK3PoolSizing *sizing,
	uint32_t sequences, uint32_t max_rows, uint32_t attention_rows, uint32_t kv_pages_per_view,
	uint64_t kv_page_bytes, uint32_t tp_degree, uint32_t tp_rank, const SparkK3ScratchWidths *widths, int32_t device)
{
	SparkK3KdaRankLayout layout;
	SparkK3RankStateBytes state_plan;
	if ( d == 0 || sizing == 0 || widths == 0 || sequences == 0u || max_rows == 0u ||
		attention_rows == 0u || attention_rows > max_rows || sizing->layer_count == 0u ||
		SparkK3KdaRankLayoutFor(tp_degree, &layout) == 0u ||
		SparkK3RankStateBytesFor(sizing->kda_layer_count, sequences, tp_degree, &state_plan) == 0u )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( tp_degree > 1u && (tp_rank >= tp_degree || SparkK3KvShardFits(tp_degree, attention_rows) == 0u) )
	{
		fprintf(stderr, "sparkpipe_k3: the MLA context split cannot run at tp_degree %u rank %u with %u rows\n", tp_degree, tp_rank, max_rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	}
	memset(d, 0, sizeof(*d));
	d->tp_degree = tp_degree; d->kda_rank_heads = layout.heads; d->state_bytes = state_plan;
	SparkGpuSetDevice(device);
	d->first_layer = sizing->first_layer; d->layer_count = sizing->layer_count;
	d->kda_count = sizing->kda_layer_count; d->mla_count = sizing->mla_layer_count;
	d->sequences = sequences; d->max_rows = max_rows; d->attention_rows = attention_rows;
	d->routes_capacity = max_rows * K3_TOP_K; d->kv_pages_per_view = kv_pages_per_view;
	d->kv_page_bytes = kv_page_bytes; d->widths = *widths; d->device = device;
	const uint64_t state_bytes = (uint64_t)d->kda_count * sequences * layout.state_slot_bytes;
	const uint64_t qk_bytes = (uint64_t)d->kda_count * sequences * layout.qk_window_slot_bytes;
	const uint64_t v_bytes = (uint64_t)d->kda_count * sequences * layout.v_window_slot_bytes;
	if ( state_bytes + 2u * qk_bytes + v_bytes != state_plan.kda_state + state_plan.kda_windows )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( SparkGpuMalloc((void **)&d->kda_state_pool, state_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&d->kda_q_window_pool, qk_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&d->kda_k_window_pool, qk_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&d->kda_v_window_pool, v_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_state_pool, 0, state_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_q_window_pool, 0, qk_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_k_window_pool, 0, qk_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->kda_v_window_pool, 0, v_bytes) != SPARK_GPU_SUCCESS ||
		CudaStageAllocKvErrorN(&d->access_error_host, &d->access_error, d->mla_count != 0u ? d->mla_count : 1u) != SPARK_STATUS_OK )
		{ SparkK3DispatchDestroy(d); SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA); }
	d->mla_cache = (LmKvView *)calloc((size_t)(d->mla_count != 0u ? d->mla_count : 1u), sizeof(LmKvView));
	d->weights = (K3LayerWeights *)calloc((size_t)d->layer_count, sizeof(K3LayerWeights));
	d->slice_state = (K3SliceState *)calloc(1u, sizeof(K3SliceState));
	d->buffers = d->buffers_host = (K3LayerBuffers *)calloc(1u, sizeof(K3LayerBuffers));
	if ( d->mla_cache == 0 || d->weights == 0 || d->slice_state == 0 || d->buffers == 0 )
		{ SparkK3DispatchDestroy(d); SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA); }
	for ( uint32_t i = 0u; i < d->mla_count; ++i ) d->mla_cache[i].access_error = d->access_error + i;
	for ( uint32_t layer = 0u; layer < K3_LAYERS; ++layer ) d->slice_state->tap_output[layer] = -1;
	K3SliceState *st = d->slice_state;
	st->kda_state = d->kda_state_pool; st->kda_q_window = d->kda_q_window_pool;
	st->kda_k_window = d->kda_k_window_pool; st->kda_v_window = d->kda_v_window_pool;
	st->mla_cache = d->mla_cache; st->sequences = sequences; st->kda_rank_heads = layout.heads;
	st->first_mla_index = d->first_layer / 4u; st->first_kda_index = d->first_layer - (d->first_layer / 4u);
	size_t off = 0u, rows = max_rows;
	const SparkK3ScratchWidths *w = &d->widths;
	const size_t query_elements = tp_degree > 1u && SparkK3KvShardQueryStride(attention_rows, tp_degree) > rows * w->query
		? (size_t)SparkK3KvShardQueryStride(attention_rows, tp_degree) : rows * w->query;
	d->scratch_bytes = 256u;
#define K3_SIZE_SLOT(field, T, elems, pair_off, align16) d->scratch_bytes += ((size_t)(elems) * sizeof(T) + 31u) & ~(size_t)15u;
	K3_SCRATCH_SLOTS(K3_SIZE_SLOT)
#undef K3_SIZE_SLOT
	if ( tp_degree > 1u )
		d->scratch_bytes += (size_t)SparkK3KvShardScratchBytes(attention_rows, tp_degree) + 48u +
			(size_t)K3DispatchExpandedValueBytes(attention_rows, tp_degree) + 16u +
			(size_t)attention_rows * ((K3_MLA_HEADS + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * sizeof(uint32_t) + 32u;
	if ( SparkGpuMalloc((void **)&d->scratch, d->scratch_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->scratch, 0, d->scratch_bytes) != SPARK_GPU_SUCCESS )
		{ SparkK3DispatchDestroy(d); SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA); }
	K3LayerBuffers *b = d->buffers_host;
#define K3_CARVE_SLOT(field, T, elems, pair_off, align16) b->field = (T *)k3_carve(d, &off, (size_t)(elems) * sizeof(T) + 16u);
	K3_SCRATCH_SLOTS(K3_CARVE_SLOT)
#undef K3_CARVE_SLOT
	if ( tp_degree > 1u )
	{
		const size_t q_stride = SparkK3KvShardQueryStride(attention_rows, tp_degree);
		const size_t p_stride = SparkK3KvShardPartialStride(attention_rows, tp_degree);
		b->kv_shard = SparkK3KvShardContext(tp_rank, tp_degree);
		b->shard_query_gathered_bf16 = (uint16_t *)k3_carve(d, &off, (size_t)tp_degree * q_stride * sizeof(uint16_t));
		b->shard_partials_f32 = (float *)k3_carve(d, &off, (size_t)tp_degree * p_stride * sizeof(float));
		b->shard_partials_received_f32 = (float *)k3_carve(d, &off, (size_t)tp_degree * p_stride * sizeof(float));
		b->shard_received_floats = (uint64_t)tp_degree * p_stride;
		b->shard_gather_send = (uint8_t *)b->shard_partials_f32;
		b->shard_gather_keys = (const uint8_t *)b->shard_query_gathered_bf16;
		b->shard_gather_values_bytes = K3DispatchExpandedValueBytes(attention_rows, tp_degree);
		b->shard_gather_values = b->shard_gather_values_bytes != 0u ? k3_carve(d, &off, (size_t)b->shard_gather_values_bytes) : 0;
		b->shard_split_done_count = attention_rows * ((K3_MLA_HEADS + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES);
		b->shard_split_done = (uint32_t *)k3_carve(d, &off, (size_t)b->shard_split_done_count * sizeof(uint32_t) + 16u);
		if ( SparkGpuMalloc((void **)&d->gather_plan, (size_t)3u * sequences * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMemset(d->gather_plan, 0, (size_t)3u * sequences * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			(d->pair_buffers = (K3LayerBuffers *)calloc(1u, sizeof(K3LayerBuffers))) == 0 ||
			SparkGpuMalloc((void **)&d->pair_arrays, ((size_t)K3_DISPATCH_PAIR_IDENTITY + max_rows) * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMemset(d->pair_arrays, 0, ((size_t)K3_DISPATCH_PAIR_IDENTITY + max_rows) * sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
			{ SparkK3DispatchDestroy(d); SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA); }
	}
	return SPARK_K3_DISPATCH_OK;
}

int32_t SparkK3DispatchAttachKv(SparkK3Dispatch *d, uint8_t *pool, uint64_t layer_stride_bytes, uint8_t *index_pool, uint64_t index_layer_stride_bytes,
	const uint32_t *page_table, uint32_t page_table_stride, uint32_t pool_page_count, uint32_t sequence_count)
{
	if ( d == 0 || d->mla_cache == 0 || (d->mla_count != 0u && (pool == 0 || page_table == 0 || layer_stride_bytes == 0u ||
		page_table_stride == 0u || pool_page_count == 0u || sequence_count == 0u || sequence_count > d->sequences)) )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( (d->indexed != 0u) != (index_pool != 0) || (index_pool != 0 && (d->index_cache == 0 ||
		index_layer_stride_bytes < (uint64_t)pool_page_count * (K3_INDEX_KV_PAGE_BYTES / d->tp_degree))) )
	{
		fprintf(stderr, "sparkpipe_k3: KV attach refused: a pack %s indexer needs %s index-key region, one layer of at least %u pool pages each\n",
			d->indexed != 0u ? "with an" : "without an", d->indexed != 0u ? "an" : "no", pool_page_count);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	}
	d->kv_pool = pool; d->page_table = (uint32_t *)page_table;
	for ( uint32_t i = 0u; i < d->mla_count; ++i )
	{
		LmKvView *v[2] = { &d->mla_cache[i], index_pool != 0 ? &d->index_cache[i] : 0 };
		uint8_t *p[2] = { pool + (size_t)i * layer_stride_bytes, index_pool != 0 ? index_pool + (size_t)i * index_layer_stride_bytes : 0 };
		for ( uint32_t k = 0u; k < 2u; ++k )
			if ( v[k] != 0 ) { v[k]->pool = p[k]; v[k]->page_table = page_table; v[k]->page_table_stride = page_table_stride; v[k]->sequence_count = sequence_count; v[k]->pool_page_count = pool_page_count; }
	}
	if ( d->mla_count != 0u && d->buffers_host != 0 && d->buffers_host->kv_shard.degree > 1u )
	{
		d->buffers_host->cache_shard.pages = d->mla_cache[0];
		d->buffers_host->cache_shard.shard = d->buffers_host->kv_shard;
	}
	d->kv_attached = 1u;
	return SPARK_K3_DISPATCH_OK;
}

int32_t SparkK3DispatchEnableIndex(SparkK3Dispatch *d)
{
	K3LayerBuffers *b = d != 0 ? d->buffers_host : 0;
	if ( b == 0 || d->indexed != 0u || d->kv_attached != 0u || d->tp_degree < 2u || d->mla_count == 0u || b->kv_shard.degree != d->tp_degree )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	const uint64_t rows = d->attention_rows, chunk = rows < K3_DISPATCH_INDEX_CHUNK_ROWS ? rows : K3_DISPATCH_INDEX_CHUNK_ROWS;
	const uint64_t stride = SparkKvShardGatherKeys(b->kv_shard, K3_MAX_CONTEXT), words = LmIndexSelectBitmapWords(K3_MAX_CONTEXT);
	const uint64_t share = (chunk + d->tp_degree - 1u) / d->tp_degree;
	const uint64_t sizes[] = {
		rows * K3_INDEX_QUERY * sizeof(uint16_t), rows * K3_INDEX_DIM * sizeof(uint16_t), rows * K3_INDEX_HEADS * sizeof(uint16_t),
		chunk * stride * sizeof(float), share * d->tp_degree * K3_INDEX_TOPK * sizeof(K3IndexCandidate),
		(uint64_t)d->tp_degree * chunk * K3_INDEX_TOPK * sizeof(K3IndexCandidate), chunk * 2u * words * sizeof(uint32_t),
		(rows + d->tp_degree) * K3_INDEX_TOPK * sizeof(uint32_t), sizeof(LmFrameError), share * K3_INDEX_TOPK * sizeof(uint32_t) };
	uint8_t *carve[sizeof(sizes) / sizeof(sizes[0])];
	uint64_t total = 0u;
	for ( uint32_t i = 0u; i < sizeof(sizes) / sizeof(sizes[0]); i++ ) total += (sizes[i] + 255u) & ~(uint64_t)255u;
	if ( SparkGpuMalloc((void **)&d->index_scratch, total) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(d->index_scratch, 0, total) != SPARK_GPU_SUCCESS ||
		CudaStageAllocKvErrorN(&d->index_access_error_host, &d->index_access_error, d->mla_count) != SPARK_STATUS_OK ||
		(d->index_cache = (LmKvView *)calloc((size_t)d->mla_count, sizeof(LmKvView))) == 0 )
	{
		free(d->index_cache); d->index_cache = 0;
		CudaStageFreeKvErrorN(&d->index_access_error_host, &d->index_access_error);
		SparkGpuFree(d->index_scratch); d->index_scratch = 0; d->index_scratch_bytes = 0u;
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	total = 0u;
	for ( uint32_t i = 0u; i < sizeof(sizes) / sizeof(sizes[0]); i++ ) { carve[i] = d->index_scratch + total; total += (sizes[i] + 255u) & ~(uint64_t)255u; }
	d->index_scratch_bytes = total;
	for ( uint32_t i = 0u; i < d->mla_count; ++i ) d->index_cache[i].access_error = d->index_access_error + i;
	b->index_query_bf16 = (uint16_t *)carve[0]; b->index_key_bf16 = (uint16_t *)carve[1]; b->index_head_bf16 = (uint16_t *)carve[2];
	b->index_scores = (float *)carve[3]; b->index_score_floats = chunk * stride;
	b->index_send = (K3IndexCandidate *)carve[4]; b->index_received = (K3IndexCandidate *)carve[5];
	b->index_bitmaps = (uint32_t *)carve[6]; b->index_bitmap_words = (uint32_t)words;
	b->index_selected = (uint32_t *)carve[7]; b->index_error = (LmFrameError *)carve[8];
	b->index_selected_own = (uint32_t *)carve[9]; b->index_chunk_rows = (uint32_t)chunk;
	d->slice_state->index_cache = d->index_cache; d->indexed = 1u;
	return SPARK_K3_DISPATCH_OK;
}

int32_t SparkK3DispatchResetSlot(SparkK3Dispatch *d, uint32_t slot, uint32_t tp_degree, SparkGpuStream stream)
{
	SparkK3SlotResetSpan spans[SPARK_K3_SLOT_RESET_SPANS_MAX];
	if ( d == 0 || d->kda_state_pool == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	const uint32_t count = SparkK3SlotResetSpans(d->kda_count, d->sequences, tp_degree, slot, spans, SPARK_K3_SLOT_RESET_SPANS_MAX);
	if ( count != d->kda_count * SPARK_K3_SLOT_POOLS ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	uint8_t *pools[SPARK_K3_SLOT_POOLS] = { d->kda_state_pool, (uint8_t *)d->kda_q_window_pool,
		(uint8_t *)d->kda_k_window_pool, (uint8_t *)d->kda_v_window_pool };
	for ( uint32_t i = 0u; i < count; ++i )
		if ( SparkGpuMemsetAsync(pools[spans[i].pool] + spans[i].offset, 0, spans[i].bytes, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	return SPARK_K3_DISPATCH_OK;
}

void SparkK3DispatchDestroy(SparkK3Dispatch *d)
{
	if ( d == 0 ) return;
	void *g[] = { d->kda_state_pool, d->kda_q_window_pool, d->kda_k_window_pool, d->kda_v_window_pool,
		d->scratch, d->gather_plan, d->pair_arrays, d->replay_pool, d->mha_keys, d->mha_query, d->index_scratch };
	void *h[] = { d->pair_buffers, d->mla_cache, d->index_cache, d->weights, d->slice_state, d->buffers };
	for ( uint32_t i = 0u; i < sizeof(g) / sizeof(g[0]); ++i ) SparkGpuFree(g[i]);
	CudaStageFreeKvErrorN(&d->access_error_host, &d->access_error);
	CudaStageFreeKvErrorN(&d->index_access_error_host, &d->index_access_error);
	for ( uint32_t i = 0u; i < sizeof(h) / sizeof(h[0]); ++i ) free(h[i]);
	memset(d, 0, sizeof(*d));
}

static int32_t K3DispatchMhaPrepare(SparkK3Dispatch *d, const K3LayerWeights *host, uint32_t layer_count)
{
	K3LayerBuffers *b = d->buffers_host;
	uint32_t latent = 0u, expanded = 0u;
	for ( uint32_t i = 0u; i < layer_count; ++i )
		if ( K3_LAYER_KIND(d->first_layer + i) == LM_LAYER_LATENT )
		{
			latent++;
			if ( host[i].mla_q_b_weight != 0 && host[i].mla_kv_b_key_full_weight != 0 && host[i].mla_kv_b_value_full_weight != 0 )
				expanded++;
		}
	if ( expanded == 0u || d->tp_degree < 2u || d->streamed_prefill != 0u )
	{
		fprintf(stderr, "sparkpipe_k3: expanded MHA attention off (%s)\n", expanded == 0u ? "the packs carry no expanded attention tensors" :
			d->tp_degree < 2u ? "single rank" : "long prompts go to the streamed prefill");
		return SPARK_K3_DISPATCH_OK;
	}
	if ( expanded != latent )
	{
		fprintf(stderr, "sparkpipe_k3: %u of %u latent attention layers carry the expanded attention tensors; all or none must\n", expanded, latent);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	}
	if ( d->tp_degree * SparkK3KvShardHeads(d->tp_degree) != K3_MLA_HEADS )
	{
		fprintf(stderr, "sparkpipe_k3: expanded MHA attention needs the %u heads split evenly over %u ranks\n", (uint32_t)K3_MLA_HEADS, d->tp_degree);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
	}
	const uint64_t keys = SparkKvShardGatherKeys(b->kv_shard, d->kv_pages_per_view * K3_KV_PAGE_SLOTS);
	const uint64_t key_bytes = keys * K3_MHA_KEY_ELEMENTS * sizeof(uint16_t);
	const uint64_t query_bytes = (uint64_t)d->attention_rows * K3_MLA_HEADS * K3_MHA_QK * sizeof(uint16_t);
	SparkGpuSetDevice(d->device);
	if ( SparkGpuMalloc((void **)&d->mha_keys, key_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&d->mha_query, query_bytes) != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "sparkpipe_k3: expanded MHA attention buffers (%llu local keys, %llu bytes) do not fit\n",
			(unsigned long long)keys, (unsigned long long)(key_bytes + query_bytes));
		SparkGpuFree(d->mha_keys); d->mha_keys = 0; d->mha_query = 0;
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	d->mha_bytes = key_bytes + query_bytes; b->shard_mha_keys = d->mha_keys;
	b->shard_mha_keys_bytes = key_bytes; b->shard_mha_query_bf16 = d->mha_query;
	fprintf(stderr, "sparkpipe_k3: expanded MHA attention on: %u latent layers, %llu local keys, %llu bytes\n",
		latent, (unsigned long long)keys, (unsigned long long)d->mha_bytes);
	return SPARK_K3_DISPATCH_OK;
}

int32_t SparkK3DispatchBindWeights(SparkK3Dispatch *d, SparkK3Pack *pack, SparkK3BoundLayer *bounds, uint32_t layer_count, SparkWeightdLazyPack *lazy)
{
	if ( d == 0 || pack == 0 || bounds == 0 || lazy == 0 || layer_count != d->layer_count ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	K3LayerWeights *host = (K3LayerWeights *)calloc((size_t)layer_count, sizeof(K3LayerWeights));
	if ( host == 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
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
			if ( nlen >= 16u && (strcmp(name + nlen - 16u, "expert_w1_weight") == 0 || strcmp(name + nlen - 16u, "expert_w2_weight") == 0) ) continue;
			const SparkK3PackEntry *entry = SparkK3BoundEntry(bound, name);
			if ( entry == 0 ) continue;
			status = SparkWeightdLazyPackSlice(lazy, pack->payload_base + entry->payload_offset, entry->bytes, &payload);
			if ( status != SPARK_K3_DISPATCH_OK ) { free(host); return status; }
			if ( payload != 0 ) *(const void **)((char *)w + k3_weight_binds[i].offset) = payload;
		}
		w->expert_interleave = bound->layer_is_dense ? 0u : 1u;
		w->expert_tile_k = 128u;
		if ( w->expert_interleave != 0u )
		{
			char w1_name[128];
			uint32_t tile_k = 0u;
			snprintf(w1_name, sizeof(w1_name), "model.layers.%u.expert_w1_weight", d->first_layer + off);
			if ( SparkK3PackLoadInterleaveTileK(pack, w1_name, &tile_k) == SPARK_STATUS_OK && (tile_k == 128u || tile_k == 32u) )
				w->expert_tile_k = tile_k;
		}
		status = k3_require(bound, k3_required_every, (uint32_t)(sizeof(k3_required_every) / sizeof(k3_required_every[0])));
		if ( status != SPARK_K3_DISPATCH_OK ) break;
		if ( SparkK3LayerIsMla(d->first_layer + off) )
			status = k3_require(bound, k3_required_mla, (uint32_t)(sizeof(k3_required_mla) / sizeof(k3_required_mla[0])));
		else
		{
			status = k3_require(bound, k3_required_kda, (uint32_t)(sizeof(k3_required_kda) / sizeof(k3_required_kda[0])));
			if ( status == SPARK_K3_DISPATCH_OK ) status = k3_require_whole_head_table(bound, "kda_decay_bias", (uint64_t)K3_KDA_QK_DIM * sizeof(float));
			if ( status == SPARK_K3_DISPATCH_OK ) status = k3_require_whole_head_table(bound, "kda_head_log_scale", (uint64_t)K3_KDA_HEADS * sizeof(float));
		}
		if ( status != SPARK_K3_DISPATCH_OK ) break;
		if ( bound->layer_is_dense )
			status = k3_require(bound, k3_required_dense, (uint32_t)(sizeof(k3_required_dense) / sizeof(k3_required_dense[0])));
		else
		{
			status = k3_require(bound, k3_required_moe, (uint32_t)(sizeof(k3_required_moe) / sizeof(k3_required_moe[0])));
			if ( status == SPARK_K3_DISPATCH_OK ) status = k3_require_f32_table(bound, "router_bias", K3_EXPERTS);
		}
	}
	if ( status == SPARK_K3_DISPATCH_OK )
	{
		SparkK3ScratchWidths needs;
		SparkK3PackEntry entry;
		if ( (status = K3PackRankDims(pack, d->first_layer, layer_count, d->buffers)) != SPARK_K3_DISPATCH_OK ) { free(host); return status; }
		if ( (d->buffers->kda_qkvb_rows != 0u ? d->buffers->kda_heads_rank : (uint32_t)K3_KDA_HEADS) != d->kda_rank_heads )
		{
			fprintf(stderr, "sparkpipe_k3: pack KDA heads per rank %u != state pool heads per rank %u (tp_degree %u)\n",
				d->buffers->kda_heads_rank, d->kda_rank_heads, d->tp_degree);
			free(host); SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND);
		}
		K3ScratchWidthsFor(d->buffers, &needs);
		if ( K3ScratchFits(&needs, &d->widths) == 0u ) { free(host); SPARK_FAIL(SPARK_K3_DISPATCH_ERR_BIND); }
		d->buffers_host->attnres_out_weight = 0;
		if ( SparkK3PackLoadEntry(pack, "model.attnres_out_weight", &entry) == 0 )
		{
			const void *slice = 0;
			if ( (status = SparkWeightdLazyPackSlice(lazy, pack->payload_base + entry.payload_offset, entry.bytes, &slice)) != SPARK_K3_DISPATCH_OK )
				{ free(host); return status; }
			d->buffers_host->attnres_out_weight = slice;
		}
		d->buffers_host->router_bias = 0;
		status = K3DispatchMhaPrepare(d, host, layer_count);
		if ( status == SPARK_K3_DISPATCH_OK ) memcpy(d->weights, host, (size_t)layer_count * sizeof(K3LayerWeights));
	}
	free(host);
	return status;
}

int32_t SparkK3DispatchShardRows(SparkK3Dispatch *d, uint32_t rows)
{
	if ( d == 0 || d->buffers_host == 0 || rows == 0u || rows > d->max_rows ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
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
	K3_STATIC_ASSERT((K3_HIDDEN * sizeof(uint16_t)) % 16u == 0u && (K3_ROUTED_EXPERT_HIDDEN * sizeof(uint16_t)) % 16u == 0u &&
		(K3_EXPERTS * sizeof(float)) % 16u == 0u, "unaligned pair-view strides are 16-byte aligned");
	const SparkK3ScratchWidths *w = &d->widths;
	const size_t r = rows_a;
	*b = *a;
#define K3_PAIR_SLOT(field, T, elems, pair_off, align16) b->field = (align16) ? K3_PAIR_ALIGN16(T, a->field + (pair_off)) : (a->field + (pair_off));
	K3_SCRATCH_SLOTS(K3_PAIR_SLOT)
#undef K3_PAIR_SLOT
	if ( b->shard_gather_running != 0 )
		b->shard_gather_running += r * SparkK3KvShardHeads(a->kv_shard.degree) * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK);
	b->positions = a->positions + r; b->sequence_of_row = a->sequence_of_row + r;
	b->sequence_row_begin = d->pair_arrays + 2u; b->sequence_row_indices = d->pair_arrays + K3_DISPATCH_PAIR_IDENTITY;
	b->dense_row_offset = d->pair_arrays + 6u; b->dense_tile_prefix = d->pair_arrays + 10u;
}

static uint32_t K3DispatchGatherHistory(SparkKvShard shard, uint32_t windows, uint32_t window_keys, uint32_t first)
{
	SparkKvShard last = shard;
	uint32_t history = 0u;
	last.rank = shard.degree - 1u;
	while ( history + 1u < windows && SparkKvShardLocalPosition(last, (history + 1u) * window_keys - 1u) < first ) history++;
	return history;
}

static int32_t K3DispatchAttachGatherPlan(const SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t sequence, uint32_t context, uint32_t most, SparkGpuStream stream)
{
	if ( K3Skl2_k3_dispatch_gather_plan_32(1u, 1u, 1u, 0u, 1u, stream, d->gather_plan, d->sequences, sequence, context) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(-1);
	b->shard_gather_most_keys = most;
	b->shard_gather_list = d->gather_plan;
	b->shard_gather_offset = d->gather_plan + d->sequences;
	b->shard_gather_context = d->gather_plan + 2u * d->sequences;
	return 1;
}

static int32_t K3DispatchGatherPlan(SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t sequence,
	uint32_t context, uint32_t first, uint32_t indexed, SparkGpuStream stream)
{
	const uint32_t degree = b->kv_shard.degree, most = SparkKvShardGatherKeys(b->kv_shard, context);
	const uint64_t unit = (uint64_t)K3_HIDDEN * sizeof(uint16_t), key_bytes = (uint64_t)K3_MLA_KV_A_DIM * sizeof(uint16_t);
	const uint64_t units = ((uint64_t)most * key_bytes + unit - 1u) / unit;
	const uint64_t landing_units = SparkK3KvShardQueryStride(d->attention_rows, degree) / K3_HIDDEN;
	const uint64_t send_bytes = (uint64_t)degree * SparkK3KvShardPartialStride(d->attention_rows, degree) * sizeof(float);
	const uint64_t running_bytes = (uint64_t)d->max_rows * SparkK3KvShardHeads(degree) * LM_LATENT_SHARD_RECORD_FLOATS(K3_KV_LORA_RANK) * sizeof(float);
	const uint64_t window_keys = K3DispatchGatherWindowKeys(d->attention_rows, degree);
	const uint64_t query_units = SparkK3KvShardQuerySequences(rows, degree), partial_units = SparkK3KvShardPartialSequences(rows, degree);
	const uint64_t scatter_rounds = SparkTpMeshDirectChunks(query_units * K3_HIDDEN * degree, degree, SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES) +
		SparkTpMeshAllToAllChunks(partial_units * K3_HIDDEN, degree, SPARK_WEIGHTD_MESH_SLOT_BYTES);
	b->shard_gather = b->shard_gather_expanded = b->shard_gather_passes = b->shard_gather_value_keys =
		b->shard_gather_history = b->shard_gather_prefetched = b->shard_gather_prior_ctx = b->shard_gather_total_ctx = b->shard_gather_direct = 0u;
	if ( d->gather_plan == 0 || sequence >= d->sequences || most == 0u ) return 0;
	const uint32_t prior_ctx = context > rows ? context - rows : 0u;
	const uint32_t prior_most = prior_ctx != 0u ? SparkKvShardGatherKeys(b->kv_shard, prior_ctx) : 0u;
	const uint64_t prior_units = prior_most != 0u ? ((uint64_t)prior_most * key_bytes + unit - 1u) / unit : 0u;
	const uint64_t query_cap_bytes = (uint64_t)degree * SparkK3KvShardQueryStride(d->attention_rows, degree) * sizeof(uint16_t);
	const uint64_t recv_cap_bytes = b->shard_received_floats * sizeof(float);
	const uint32_t heads = K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS), union_blocks = (rows + 7u) / 8u;
	const uint64_t union_cap = 8u * K3_INDEX_TOPK;
	const uint64_t union_bytes = (uint64_t)union_blocks * union_cap * sizeof(uint32_t) +
		(((uint64_t)union_blocks * union_cap + 15u) & ~UINT64_C(15)) + (uint64_t)union_blocks * sizeof(uint32_t);
	if ( (rows <= d->attention_rows || indexed == 0u) && (heads & 1u) == 0u && (first == 0u || first == prior_ctx) &&
		(uint64_t)context * key_bytes <= query_cap_bytes && prior_units * unit <= send_bytes &&
		(uint64_t)degree * prior_units * unit <= recv_cap_bytes && (indexed == 0u || union_bytes <= recv_cap_bytes) )
	{
		const uint64_t gather_rounds = prior_units != 0u ? SparkTpMeshDirectChunks(prior_units * K3_HIDDEN * degree, degree, SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES) : 0u;
		if ( prior_units != 0u && SparkKvShardExchangeCostNs(gather_rounds, (uint64_t)(degree - 1u) * prior_units * unit) >=
			SparkKvShardExchangeCostNs(scatter_rounds, (uint64_t)(degree - 1u) * (query_units + partial_units) * unit) )
			return 0;
		if ( K3DispatchAttachGatherPlan(d, b, sequence, prior_ctx, prior_most, stream) < 0 ) return -1;
		b->shard_gather = b->shard_gather_direct = 1u; b->shard_gather_prior_ctx = prior_ctx; b->shard_gather_total_ctx = context;
		b->shard_gather_windows = prior_ctx != 0u ? 1u : 0u; b->shard_gather_window_keys = 0u; b->shard_gather_buffer_bytes = 0u;
		b->shard_gather_running = 0; b->shard_gather_stride = prior_units * unit; b->shard_gather_window = 0u;
		if ( indexed == 0u && b->shard_gather_values != 0 && rows >= K3_DISPATCH_EXPANDED_MIN_ROWS && heads % K3_EXPANDED_PREFILL_HEADS == 0u &&
			(uint64_t)context * heads * K3_V_HEAD_DIM * sizeof(uint16_t) <= b->shard_gather_values_bytes )
			{ b->shard_gather_expanded = b->shard_gather_passes = 1u; b->shard_gather_value_keys = context; }
		return 1;
	}
	if ( indexed != 0u && units > landing_units ) return 0;
	const uint64_t running_offset = send_bytes > running_bytes ? (send_bytes - running_bytes) / 256u * 256u : 0u;
	if ( units <= landing_units )
	{
		if ( units * unit > send_bytes ) return 0;
		b->shard_gather_windows = 1u; b->shard_gather_window_keys = 0u; b->shard_gather_buffer_bytes = 0u;
		b->shard_gather_running = 0; b->shard_gather_stride = units * unit;
	}
	else
	{
		if ( window_keys == 0u || (window_keys * key_bytes) % unit != 0u || (uint64_t)most * key_bytes > running_offset ) return 0;
		b->shard_gather_windows = (uint32_t)(((uint64_t)most + window_keys - 1u) / window_keys);
		b->shard_gather_window_keys = (uint32_t)window_keys;
		b->shard_gather_buffer_bytes = (uint64_t)degree * (landing_units / 2u) * unit;
		b->shard_gather_running = (float *)(b->shard_gather_send + running_offset);
		b->shard_gather_stride = window_keys * key_bytes;
	}
	b->shard_gather_window = 0u;
	if ( indexed == 0u && b->shard_gather_values != 0 && rows >= K3_DISPATCH_EXPANDED_MIN_ROWS && window_keys != 0u &&
		SparkK3KvShardHeads(degree) % K3_EXPANDED_PREFILL_HEADS == 0u &&
		b->shard_gather_values_bytes >= (uint64_t)degree * window_keys * SparkK3KvShardHeads(degree) * K3_V_HEAD_DIM * sizeof(uint16_t) )
	{
		const uint64_t passes = ((uint64_t)most + window_keys - 1u) / window_keys;
		if ( passes == 1u || b->shard_gather_windows > 1u || units * unit <= running_offset )
		{
			if ( passes > 1u && b->shard_gather_windows <= 1u ) b->shard_gather_running = (float *)(b->shard_gather_send + running_offset);
			b->shard_gather_expanded = 1u; b->shard_gather_passes = (uint32_t)passes; b->shard_gather_value_keys = (uint32_t)window_keys;
		}
	}
	const uint64_t gather_rounds = SparkTpMeshDirectChunks(units * K3_HIDDEN * degree, degree, SPARK_TP_MESH_OPERATION_ALL_GATHER, SPARK_WEIGHTD_MESH_SLOT_BYTES);
	if ( rows <= d->attention_rows && SparkKvShardExchangeCostNs(gather_rounds, (uint64_t)(degree - 1u) * units * unit) >=
		SparkKvShardExchangeCostNs(scatter_rounds, (uint64_t)(degree - 1u) * (query_units + partial_units) * unit) )
		return 0;
	if ( K3DispatchAttachGatherPlan(d, b, sequence, context, most, stream) < 0 ) return -1;
	b->shard_gather = 1u;
	b->shard_gather_history = b->shard_gather_windows > 1u && first < context
		? K3DispatchGatherHistory(b->kv_shard, b->shard_gather_windows, b->shard_gather_window_keys, first) : 0u;
	return 1;
}

static int32_t K3DispatchMhaPlan(SparkK3Dispatch *d, K3LayerBuffers *b, uint32_t rows, uint32_t sequences,
	const SparkK3StepInput *in, SparkGpuStream stream)
{
	const uint32_t most = SparkKvShardGatherKeys(b->kv_shard, in->gather_context);
	const uint64_t send_bytes = (uint64_t)b->kv_shard.degree * SparkK3KvShardPartialStride(d->attention_rows, b->kv_shard.degree) * sizeof(float);
	if ( d->mha_keys == 0 || d->gather_plan == 0 || sequences != 1u || in->gather_sequence >= d->sequences ||
		rows < K3_DISPATCH_MHA_MIN_ROWS || rows > d->attention_rows || in->gather_context < K3_DISPATCH_MHA_MIN_CONTEXT || most == 0u ||
		(uint64_t)most * K3_MHA_KEY_ELEMENTS * sizeof(uint16_t) > b->shard_mha_keys_bytes ||
		(uint64_t)most * K3_MLA_KV_A_DIM * sizeof(uint16_t) > send_bytes )
		return 0;
	if ( K3DispatchAttachGatherPlan(d, b, in->gather_sequence, in->gather_context, most, stream) < 0 ) return -1;
	b->shard_mha = 1u;
	return 1;
}

int32_t SparkK3DispatchStep(SparkK3Dispatch *d, const SparkK3StepInput *in, uint32_t rows, uint32_t sequences,
	uint32_t commit, uint32_t packed_rows, uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( d == 0 || in == 0 || rows == 0u || rows > d->max_rows || sequences == 0u || sequences > d->sequences ||
		SparkK3DispatchShardRows(d, rows) != SPARK_K3_DISPATCH_OK )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	SparkGpuSetDevice(d->device);
	K3LayerBuffers *b = d->buffers_host;
	b->hidden_bf16 = (uint16_t *)in->hidden_in; b->positions = in->positions; b->context_length = in->context_length;
	b->sequence_of_row = in->sequence_of_row; b->sequence_row_begin = in->sequence_row_begin; b->sequence_row_indices = in->sequence_row_indices;
	b->kda_state_index = in->kda_state_index; b->route_expert = in->route_expert; b->route_fault = in->route_fault;
	b->route_packed_row = in->route_packed_row; b->route_source_token = in->route_source_token; b->route_weight = in->route_weight;
	b->group_row_offset = in->group_row_offset; b->group_tile_prefix_w1 = in->group_tile_prefix_w1; b->group_tile_prefix_w2 = in->group_tile_prefix_w2;
	b->dense_row_offset = in->dense_row_offset; b->dense_tile_prefix = in->dense_tile_prefix;
	b->head_candidate_score = in->head_candidate_score; b->head_candidate_token = in->head_candidate_token;
	b->output_token = in->output_token; b->output_score = in->output_score;
	b->normed_ready = b->defer_partial_add = b->fuse_shared_out = 0u; b->pending_partial_add = 0;
	b->row_invariant = commit == 0u ? 1u : 0u; b->prefill_wave = in->prefill_wave != 0u && commit != 0u ? 1u : 0u;
	b->shard_gather = b->shard_gather_expanded = b->shard_gather_history = b->shard_gather_prefetched =
		b->shard_gather_prior_ctx = b->shard_gather_total_ctx = b->shard_gather_direct = b->shard_mha = 0u;
	if ( rows > d->attention_rows && (b->kv_shard.degree < 2u || sequences != 1u || commit == 0u || in->pair_rows == 0u ||
		in->pair_rows > d->attention_rows || rows - in->pair_rows > d->attention_rows || in->gather_context == 0u ||
		d->pair_buffers == 0 || d->pair_arrays == 0 || d->widths.latent != K3_ROUTED_EXPERT_HIDDEN) )
	{
		fprintf(stderr, "sparkpipe_k3: refused a %u-row wave of %u sequences: waves above %u attention rows must run as two paired halves\n",
			rows, sequences, d->attention_rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	}
	if ( d->indexed != 0u ) K3LayerIndexPlan(b, context);
	if ( d->indexed != 0u && rows > d->attention_rows )
	{
		fprintf(stderr, "sparkpipe_k3: refused a %u-row wave: an indexer pack's TP16 waves attend through the sharded scatter, so they stay within %u "
			"attention rows; longer prompts take the streamed prefill\n", rows, d->attention_rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	}
	if ( b->kv_shard.degree > 1u && rows > LM_SKINNY_ROWS_WIDE && commit != 0u )
	{
		const int32_t mha = d->indexed != 0u ? 0 : K3DispatchMhaPlan(d, b, rows, sequences, in, stream);
		const int32_t gather = mha == 0 && (in->gather_context >= 512u || (in->gather_context != 0u && rows > d->attention_rows)) && sequences == 1u
			? K3DispatchGatherPlan(d, b, rows, in->gather_sequence, in->gather_context, in->gather_first, d->indexed, stream) : 0;
		if ( mha < 0 || gather < 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		if ( mha > 0 ) d->mla_mha_waves++;
		else if ( gather > 0 ) d->mla_gather_waves++;
		else d->mla_scatter_waves++;
		if ( mha == 0 && gather == 0 && rows > d->attention_rows )
		{
			fprintf(stderr, "sparkpipe_k3: refused a %u-row wave at context %u: its keys do not fit the paired gather\n", rows, in->gather_context);
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
		}
	}
	if ( commit == 0u && (d->replay_rows == 0u || rows > d->replay_rows || in->pair_rows != 0u) ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	if ( b->shard_gather != 0u && d->indexed == 0u && in->pair_rows != 0u && sequences == 1u && d->pair_buffers != 0 &&
		d->pair_arrays != 0 && d->widths.latent == K3_ROUTED_EXPERT_HIDDEN && in->pair_rows < rows )
	{
		const uint32_t rows_a = in->pair_rows, rows_b = rows - in->pair_rows;
		const uint32_t *row_begin = b->sequence_row_begin, *row_indices = b->sequence_row_indices, *dense_offset = b->dense_row_offset;
		uint32_t *dense_tiles = b->dense_tile_prefix;
		if ( K3Skl2_k3_dispatch_pair_256((rows + 255u) / 256u, 1u, 1u, 0u, 1u, stream, d->pair_arrays, rows_a, rows_b) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
		K3DispatchPairView(d, b, d->pair_buffers, rows_a);
		if ( K3PairReady(d->slice_state, b, d->pair_buffers, rows_a, rows_b) != 0u )
		{
			b->sequence_row_begin = d->pair_arrays; b->sequence_row_indices = d->pair_arrays + K3_DISPATCH_PAIR_IDENTITY;
			b->dense_row_offset = d->pair_arrays + 4u; b->dense_tile_prefix = d->pair_arrays + 8u;
			d->pair_rows[0] = rows_a; d->pair_rows[1] = rows_b; d->pair_active = 1u;
			const int32_t status = K3StageSlicePair(d->weights, d->slice_state, d->buffers, d->pair_buffers, d->first_layer,
				d->layer_count, rows_a, rows_b, commit, multiprocessors, (void *)stream);
			d->pair_active = 0u;
			b->sequence_row_begin = row_begin; b->sequence_row_indices = row_indices;
			b->dense_row_offset = dense_offset; b->dense_tile_prefix = dense_tiles;
			if ( status == LM_LAUNCH_OK ) d->pair_waves++;
			return status;
		}
	}
	if ( rows > d->attention_rows )
	{
		fprintf(stderr, "sparkpipe_k3: refused a %u-row wave: the paired path is not ready\n", rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CAPACITY);
	}
	d->slice_state->replay_active = commit == 0u ? 1u : 0u;
	const int32_t status = K3StageSlice(d->weights, d->slice_state, d->buffers, d->first_layer, d->layer_count,
		rows, sequences, commit, packed_rows, context, multiprocessors, (void *)stream);
	d->slice_state->replay_active = 0u;
	return status;
}

int32_t SparkK3DispatchEnableVerify(SparkK3Dispatch *d, uint32_t rows)
{
	if ( d == 0 || d->slice_state == 0 || rows == 0u || rows > d->max_rows || d->replay_pool != 0 ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	const uint64_t heads = d->kda_rank_heads, layers_rows = (uint64_t)d->kda_count * rows;
	const uint64_t qk = layers_rows * heads * K3_KDA_KEY_DIM, v = layers_rows * heads * K3_KDA_VALUE_DIM;
	const uint64_t bytes = 2u * qk * sizeof(uint16_t) + v * sizeof(uint16_t) + qk * sizeof(float) + layers_rows * heads * sizeof(float);
	SparkGpuSetDevice(d->device);
	if ( SparkGpuMalloc((void **)&d->replay_pool, bytes) != SPARK_GPU_SUCCESS )
	{
		d->replay_pool = 0;
		fprintf(stderr, "sparkpipe_k3: verify replay buffers (%llu bytes for %u rows) do not fit\n", (unsigned long long)bytes, rows);
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	}
	K3SliceState *st = d->slice_state;
	uint8_t *cur = d->replay_pool;
	st->replay_conv_q = (uint16_t *)cur; cur += qk * sizeof(uint16_t);
	st->replay_conv_k = (uint16_t *)cur; cur += qk * sizeof(uint16_t);
	st->replay_conv_v = (uint16_t *)cur; cur += v * sizeof(uint16_t);
	st->replay_retention = (float *)cur; cur += qk * sizeof(float);
	st->replay_write_gate = (float *)cur;
	st->verify_rows = rows; st->replay_active = 0u; d->replay_bytes = bytes; d->replay_rows = rows;
	return SPARK_K3_DISPATCH_OK;
}

int32_t SparkK3DispatchKeep(SparkK3Dispatch *d, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_indices,
	const uint32_t *state_index, const uint32_t *kept, uint32_t sequences, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{
	if ( d == 0 || d->replay_rows == 0u || rows == 0u || rows > d->replay_rows || sequences == 0u || sequences > d->sequences ||
		sequence_row_begin == 0 || state_index == 0 || kept == 0 )
		SPARK_FAIL(SPARK_K3_DISPATCH_ERR_ARGUMENT);
	SparkGpuSetDevice(d->device);
	K3LayerBuffers *b = d->buffers_host;
	b->sequence_row_begin = sequence_row_begin; b->sequence_row_indices = sequence_row_indices; b->kda_state_index = state_index;
	d->slice_state->replay_active = 1u;
	const int32_t status = K3StageFold(d->weights, d->slice_state, d->buffers, d->first_layer, d->layer_count, sequences,
		sequence_row_begin, sequence_row_indices, kept, rows, multiprocessors, (void *)stream);
	d->slice_state->replay_active = 0u;
	if ( status != LM_LAUNCH_OK || SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_K3_DISPATCH_ERR_CUDA);
	return SPARK_K3_DISPATCH_OK;
}
