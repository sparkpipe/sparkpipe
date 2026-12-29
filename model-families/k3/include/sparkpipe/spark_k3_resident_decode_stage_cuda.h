#pragma once
#include <stddef.h>
#include <stdint.h>
#include "sparkpipe/spark_k3_bind.h"
#include "sparkpipe/spark_k3_pack_load.h"
#include "sparkpipe/spark_k3_pool_sizing.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"

struct K3SliceState;
struct K3LayerBuffers;
struct LmKvView;
struct LmFrameError;

typedef struct K3LayerWeights
{
	const void *attn_norm_weight;
	const void *mlp_norm_weight;
	const void *kda_qkv_beta_weight;
	const void *kda_decay_down_weight;
	const float *kda_q_conv_weight;
	const float *kda_k_conv_weight;
	const float *kda_v_conv_weight;
	const void *kda_decay_up_weight;
	const float *kda_decay_bias;
	const float *kda_head_log_scale;
	const void *kda_gate_weight;
	const float *kda_out_norm_weight;
	const void *kda_out_weight;
	const void *kda_out_scale;
	const void *mla_q_down_weight;
	const void *mla_q_down_scale;
	const void *mla_q_norm_weight;
	const void *mla_q_up_weight;
	const void *mla_q_up_scale;
	const void *mla_kv_a_weight;
	const void *mla_kv_a_scale;
	const void *mla_kv_a_norm_weight;
	const void *mla_kv_b_value_weight;
	const void *mla_q_b_weight;
	const void *mla_kv_b_key_full_weight;
	const void *mla_kv_b_value_full_weight;
	const void *mla_kv_b_scale;
	const void *mla_gate_weight;
	const void *mla_out_weight;
	const void *mla_out_scale;
	const void *mla_index_query_weight;
	const void *mla_index_key_weight;
	const void *mla_index_head_weight;
	const void *mla_index_norm_weight;
	const void *mla_index_norm_bias;
	const void *router_weight;
	const float *router_bias;
	const void *routed_down_weight;
	const void *routed_down_scale;
	const void *routed_up_weight;
	const void *routed_up_scale;
	const void *routed_norm_weight;
	const void *expert_w1_weight;
	const void *expert_w2_weight;
	uint32_t expert_interleave;
	uint32_t expert_tile_k;
	const void *shared_w1_weight;
	const void *shared_w1_scale;
	const void *shared_w2_weight;
	const void *shared_w2_scale;
	const void *dense_gate_up_weight;
	const void *dense_gate_up_scale;
	const void *dense_down_weight;
	const void *dense_down_scale;
	const void *attnres_attn_weight;
	const void *attnres_mlp_weight;
} K3LayerWeights;


#define SPARK_K3_DISPATCH_OK 0
#define SPARK_K3_DISPATCH_ERR_ARGUMENT -1
#define SPARK_K3_DISPATCH_ERR_CUDA -2
#define SPARK_K3_DISPATCH_ERR_BIND -3
#define SPARK_K3_DISPATCH_ERR_CAPACITY -4

typedef struct SparkK3StepInput
{
	const uint16_t *hidden_in;
	const uint32_t *positions;
	const uint32_t *context_length;
	const uint32_t *sequence_of_row;
	const uint32_t *sequence_row_begin;
	const uint32_t *sequence_row_indices;
	const uint32_t *kda_state_index;
	uint32_t *route_expert;
	uint32_t *route_fault;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	float *route_weight;
	uint32_t *group_row_offset;
	uint32_t *group_tile_prefix_w1;
	uint32_t *group_tile_prefix_w2;
	uint32_t *dense_row_offset;
	uint32_t *dense_tile_prefix;
	float *head_candidate_score;
	uint32_t *head_candidate_token;
	uint32_t *output_token;
	float *output_score;
	uint32_t gather_sequence;
	uint32_t gather_context;
	uint32_t gather_first;
	uint32_t pair_rows;
	uint32_t prefill_wave;
} SparkK3StepInput;

typedef struct SparkK3ScratchWidths
{
	uint32_t qkvb;
	uint32_t query;
	uint32_t key;
	uint32_t value;
	uint32_t gate;
	uint32_t decay;
	uint32_t latent;
	uint32_t attention_out;
	uint32_t gate_up;
	uint32_t intermediate;
	uint32_t retention;
	uint32_t shared_mid;
	uint32_t fused;
} SparkK3ScratchWidths;

typedef struct SparkK3Dispatch
{
	uint32_t first_layer;
	uint32_t layer_count;
	uint32_t kda_count;
	uint32_t mla_count;
	uint32_t sequences;
	uint32_t max_rows;
	uint32_t attention_rows;
	uint32_t routes_capacity;
	uint32_t kv_pages_per_view;
	uint64_t kv_page_bytes;
	K3LayerWeights *weights;
	struct K3SliceState *slice_state;
	struct K3LayerBuffers *buffers;
	struct K3LayerBuffers *buffers_host;
	struct LmKvView *mla_cache;
	struct LmFrameError *access_error;
	struct LmFrameError *access_error_host;
	uint8_t *kv_pool;
	uint32_t *page_table;
	uint8_t *kda_state_pool;
	uint16_t *kda_q_window_pool;
	uint16_t *kda_k_window_pool;
	uint16_t *kda_v_window_pool;
	uint8_t *scratch;
	size_t scratch_bytes;
	SparkK3ScratchWidths widths;
	uint32_t *gather_plan;
	uint64_t mla_gather_waves;
	uint64_t mla_scatter_waves;
	uint64_t mla_mha_waves;
	uint8_t *mha_keys;
	uint16_t *mha_query;
	uint64_t mha_bytes;
	struct K3LayerBuffers *pair_buffers;
	uint32_t *pair_arrays;
	uint32_t pair_active;
	uint32_t pair_rows[2];
	uint64_t pair_waves;
	uint32_t tp_degree;
	uint32_t kda_rank_heads;
	uint32_t streamed_prefill;
	SparkK3RankStateBytes state_bytes;
	uint32_t kv_attached;
	uint8_t *replay_pool;
	uint64_t replay_bytes;
	uint32_t replay_rows;
	uint32_t indexed;
	struct LmKvView *index_cache;
	struct LmFrameError *index_access_error;
	struct LmFrameError *index_access_error_host;
	uint8_t *index_scratch;
	uint64_t index_scratch_bytes;
	int32_t device;
} SparkK3Dispatch;

static inline int32_t K3GpuMalloc(void *dst, size_t bytes)
{
	void *p = 0;
	int32_t e = (int32_t)SparkGpuMalloc(&p, bytes);
	if ( !e ) memcpy(dst, &p, sizeof(p));
	return e;
}

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SparkK3CreateArgs {
	const SparkK3PoolSizing *sizing;
	const SparkK3ScratchWidths *widths;
	uint64_t kv_page_bytes;
	uint32_t sequences, max_rows, attention_rows, kv_pages_per_view, tp_degree, tp_rank;
	int32_t device;
} SparkK3CreateArgs;

typedef struct SparkK3KvAttachArgs {
	uint8_t *pool, *index_pool;
	uint64_t layer_stride_bytes, index_layer_stride_bytes;
	const uint32_t *page_table;
	uint32_t page_table_stride, pool_page_count, sequence_count;
} SparkK3KvAttachArgs;

typedef struct SparkK3StepCall {
	const SparkK3StepInput *in;
	uint32_t rows, sequences, commit, packed_rows, context, multiprocessors;
	SparkGpuStream stream;
} SparkK3StepCall;

typedef struct SparkK3KeepCall {
	const uint32_t *sequence_row_begin, *sequence_row_indices, *state_index, *kept;
	uint32_t sequences, rows, multiprocessors;
	SparkGpuStream stream;
} SparkK3KeepCall;

int32_t SparkK3DispatchCreate(SparkK3Dispatch *d, const SparkK3CreateArgs *a);
int32_t SparkK3DispatchScratchWidths(SparkK3Pack *pack, uint32_t first_layer, uint32_t layer_count,
	uint32_t tp_degree, SparkK3ScratchWidths *widths);
void SparkK3DispatchDestroy(SparkK3Dispatch *d);
int32_t SparkK3DispatchAttachKv(SparkK3Dispatch *d, const SparkK3KvAttachArgs *a);
int32_t SparkK3DispatchEnableIndex(SparkK3Dispatch *d);
int32_t SparkK3DispatchResetSlot(SparkK3Dispatch *d, uint32_t slot, uint32_t tp_degree, SparkGpuStream stream);
int32_t SparkK3DispatchBindWeights(SparkK3Dispatch *d, SparkK3Pack *pack,
	SparkK3BoundLayer *bounds, uint32_t layer_count, SparkWeightdLazyPack *lazy);
int32_t SparkK3DispatchShardRows(SparkK3Dispatch *d, uint32_t rows);
int32_t SparkK3DispatchStep(SparkK3Dispatch *d, const SparkK3StepCall *a);
int32_t SparkK3DispatchEnableVerify(SparkK3Dispatch *d, uint32_t rows);
int32_t SparkK3DispatchKeep(SparkK3Dispatch *d, const SparkK3KeepCall *a);

#ifdef __cplusplus
}
#endif



#define SparkK3DispatchCreate(d, sz, sq, mr, ar, kp, kb, td, tr, wd, dv) \
	(SparkK3DispatchCreate)((d), &(const SparkK3CreateArgs){ (sz), (wd), (kb), (sq), (mr), (ar), (kp), (td), (tr), (dv) })
#define SparkK3DispatchAttachKv(d, pl, ls, ip, ils, pt, pts, pc, sc) \
	(SparkK3DispatchAttachKv)((d), &(const SparkK3KvAttachArgs){ (pl), (ip), (ls), (ils), (pt), (pts), (pc), (sc) })
#define SparkK3DispatchStep(d, in, rw, sq, cm, pk, cx, mp, sm) \
	(SparkK3DispatchStep)((d), &(const SparkK3StepCall){ (in), (rw), (sq), (cm), (pk), (cx), (mp), (sm) })
#define SparkK3DispatchKeep(d, rb, ri, si, kp, sq, rw, mp, sm) \
	(SparkK3DispatchKeep)((d), &(const SparkK3KeepCall){ (rb), (ri), (si), (kp), (sq), (rw), (mp), (sm) })
