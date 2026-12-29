#ifndef DSV41_FLASH_STAGE_TYPES_H
#define DSV41_FLASH_STAGE_TYPES_H

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_dsv41_flash_family.h"
#include "sparkpipe/spark_dsv41_flash_stage_model.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_row_file.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/cell_mma.h"
#include "inference/kernels/hc.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "inference/kernels/formats/mxfp8.h"
#include "runtime/gemm.h"
#include "sparkpipe/spark_dsv41_flash_stagepack.h"
#include "dsv41_flash_stage_kernels.h"
#include "dsv41_flash_attend.h"
#include "sparkpipe/spark_gpu.h"

#define D41_TP SPARK_DSV41_FLASH_STAGE_TP_DEGREE
#define D41_KV_TP SPARK_DSV41_FLASH_STAGE_KV_DEGREE
#define D41_ATP SPARK_DSV41_FLASH_STAGE_ATTENTION_DEGREE
#define D41_ROWS (D41_ATP == 1u && D41_TP > 1u)
#define D41_WHOLE (D41_KV_TP == 1u)
#define D41_KV_RANK(s) (D41_WHOLE ? 0u : (s)->base.tp_rank)
#define D41_ATTENTION_RANK(s) ((s)->base.tp_rank % D41_ATP)
#define D41_RECORDED_ROWS(s) \
	(D41_WHOLE && (s)->base.max_rows > D41_WHOLE_RECORD_ROWS ? D41_WHOLE_RECORD_ROWS : (s)->base.max_rows)
#define D41_ENGRAM_DISK (D41_TP != 16u)
#define D41_HIDDEN SPARK_DSV41_FLASH_STAGE_HIDDEN
#define D41_LAYERS 40u
#define D41_VOCAB 129280u
#define D41_HEADS 64u
#define D41_HEAD_DIM 512u
#define D41_ROPE 64u
#define D41_QLORA 1280u
#define D41_OLORA 1024u
#define D41_OGROUPS 8u
#define D41_WINDOW 128u
#define D41_INDEX_HEADS 32u
#define D41_INDEX_DIM 128u
#define D41_INDEX_TOPK 512u
#define D41_EXPERTS 384u
#define D41_TOPK 6u
#define D41_MOE_INTER 2304u
#define D41_ROUTE_SCALE 1.5f
#define D41_SWIGLU_LIMIT 10.0f
#define D41_EPS 1e-20f
#define D41_HC_ITERATIONS 20u
#define D41_HC_EPS 1e-6f
#define D41_ROPE_THETA 10000.0
#define D41_COMPRESS_THETA 160000.0
#define D41_YARN_FACTOR 16.0
#define D41_YARN_ORIGINAL 65536.0
#define D41_BETA_FAST 32.0
#define D41_BETA_SLOW 1.0
#define D41_CANDIDATE_SOURCE 20u
#define D41_CANDIDATE_BLOCKS 2048u
#define D41_CANDIDATE_ROWS (D41_CANDIDATE_BLOCKS * D41_GRAIN)
#define D41_ENGRAM_HEAD_DIM 256u
#define D41_ENGRAM_COLUMNS 24u
#define D41_ENGRAM_MULTIPLIERS 4u
#define D41_ENGRAM_ORDERS 3u
#define D41_ENGRAM_HEADS 8u
#define D41_ENGRAM_KV_ROWS ((D41K_HC + 1u) * D41_HIDDEN)
#define D41_ENGRAM_EMBED (D41_ENGRAM_COLUMNS * D41_ENGRAM_HEAD_DIM)
#define D41_ENGRAM_KV_LOCAL (D41_ENGRAM_KV_ROWS / D41_TP)
#define D41_FP8_BLOCK 32u
#define D41_SHARED_GRANULE 128u
#define D41_THREADS 256u
#define D41_SLOT_BYTES SPARK_DSV41_FLASH_STAGE_SLOT_BYTES
#define D41_PAGE_TOKENS SPARK_DSV41_FLASH_STAGE_PAGE_TOKENS
#define D41_GRAIN SPARK_DSV41_FLASH_STAGE_SHARD_GRAIN
#define D41_LOCAL_HEADS (D41_HEADS / D41_ATP)
#define D41_LOCAL_INDEX_HEADS (D41_INDEX_HEADS / D41_ATP)
#define D41_LOCAL_EXPERTS (D41_EXPERTS / D41_TP)
#define D41_EXPERT_SLICE (D41_MOE_INTER / D41_TP)
#define D41_HIDDEN_SLICE (D41_HIDDEN / D41_TP)
#define D41_MOE_CODES (D41_TP != 16u && D41_EXPERT_SLICE % (2u * D41_FP8_BLOCK) == 0u ? 1u : 0u)
#define D41_MOE_ROUTE_ELEMENTS \
	(D41_MOE_CODES ? D41_EXPERT_SLICE / 2u + D41_EXPERT_SLICE / (2u * D41_FP8_BLOCK) : D41_EXPERT_SLICE)
#define D41_SHARED_ROUTED D41_MOE_CODES
#define D41_SHARED_SLICE_MAX \
	((D41_MOE_INTER / D41_SHARED_GRANULE + D41_TP - 1u) / D41_TP * D41_SHARED_GRANULE)
#define D41_MOE_SHARED_ELEMENTS (D41_SHARED_ROUTED ? \
	(D41_SHARED_SLICE_MAX / 2u + D41_SHARED_SLICE_MAX / (2u * D41_FP8_BLOCK) + 7u) / 8u * 8u : 0u)
#define D41_MOE_ROW_ELEMENTS (D41_SHARED_ROUTED ? \
	(D41_MOE_SHARED_ELEMENTS + D41_TOPK * D41_MOE_ROUTE_ELEMENTS + 7u) / 8u * 8u : \
	(D41_TOPK * D41_MOE_ROUTE_ELEMENTS + D41_HIDDEN_SLICE + 7u) / 8u * 8u)
#define D41_WO_A_ROWS (D41_OGROUPS * D41_OLORA / D41_ATP)
#define D41_RING_ROWS (D41_WINDOW / D41_KV_TP)
#define D41_VERIFY_ROWS SPARK_DSV41_FLASH_STAGE_VERIFY_ROWS
#define D41_PAIR_CACHES 3u
#define D41_SELECTION_CHUNK 64u
#define D41_INDEX_PACK ((D41_LOCAL_INDEX_HEADS * (D41_INDEX_DIM + 1u) + 7u) / 8u * 8u)
#define D41_GROUP_WIDTH (D41_HEADS / D41_OGROUPS * D41_HEAD_DIM)
#define D41_LOCAL_GROUPS (D41_ATP > D41_OGROUPS ? 1u : D41_OGROUPS / D41_ATP)
#define D41_GROUP_ROWS (D41_WO_A_ROWS / D41_LOCAL_GROUPS)
#define D41_ENGRAM_KV_PARTS SPARK_DSV41_FLASH_STAGE_ENGRAM_KV_PARTS
#define D41_ENGRAM_CACHE_ROWS 1048576u
#define D41_ENGRAM_READERS 4u
#define D41_SELECT_BYTES (1ull << 30)
#define D41_ENGRAM_TABLES_MAGIC 0x45313444u
#define D41_GEMM_TILE_N 128u
#define D41_ACT_BLOCKS 4096u
#define D41_Q_CODE_ELEMENTS ((D41_QLORA + D41_QLORA / D41_FP8_BLOCK) / 2u)
#define D41_SKINNY_EXPERT_ROWS 0u
#define D41_MX_MIN_ROWS 1u
#define D41_VERIFY_INVARIANT_SEQS 8u
#define D41_SHARED_SPLIT_ROWS 256u
#define D41_ATTEND_TILES 2u
#define D41_OWN_ROWS_MIN ((!D41_ROWS && D41_WHOLE) ? 512u : (D41_WHOLE ? 256u : UINT32_MAX))
#define D41_FFN_GATHER_ELEMENTS ((D41_HIDDEN + D41_HIDDEN / D41_FP8_BLOCK + 8u * D41_TOPK + 15u) / 16u * 8u)
#define D41_BACKUP_LAYERS (D41_ROWS ? D41_LAYERS : 0u)
#define D41_BACKUP_COPIES (D41_ROWS && D41_TP >= 4u ? 2u : 1u)
#define D41_HELD_EXPERTS ((1u + D41_BACKUP_COPIES) * D41_LOCAL_EXPERTS)
#define D41_BACKUP_PASS (D41_LOCAL_EXPERTS / 2u)
#define D41_BACKUP_PAIR 2u
#define D41_OWNER_OUTPUT_ELEMENTS ((D41_WO_A_ROWS + D41_WO_A_ROWS / D41_FP8_BLOCK) / 2u)
#define D41_OWN_ROWS_STEP SPARK_DSV41_FLASH_STAGE_OWN_ROWS_STEP
#define D41_WINDOW_EDGE_ROWS 256u
#define D41_WHOLE_RECORD_ROWS \
	(D41_LOCAL_HEADS > D41A_QUERIES ? 2u * D41_OWN_ROWS_STEP : 2u * SPARK_STAGE_RUNNER_GRAPH_ROWS)
#define D41_MX_BASE (D41_ENGRAM_EMBED > D41_HIDDEN ? D41_ENGRAM_EMBED : D41_HIDDEN)
#define D41_MX_WIDTH (D41_ROWS && D41_WO_A_ROWS > D41_MX_BASE ? D41_WO_A_ROWS : D41_MX_BASE)
#define D41_NORM_SPLIT_ROWS 16u
#define D41_TAIL_MIN_ROWS \
	(LM_SKINNY_ROWS_WIDE > D41_SKINNY_EXPERT_ROWS ? LM_SKINNY_ROWS_WIDE : D41_SKINNY_EXPERT_ROWS)
#define D41_RECORD_ROW_ELEMENTS (D41_LOCAL_HEADS * D41K_RECORD * 2u)
#define D41_ENGRAM_SPLIT_ROWS SPARK_DSV41_FLASH_STAGE_ENGRAM_SPLIT_ROWS
#define D41_ENGRAM_HALF (D41_ENGRAM_EMBED / 2u)
#define D41_RING_ELEMENTS (D41_RING_ROWS * D41_HEAD_DIM)
#define D41_RING_LANDING_ROWS ((D41_LAYERS * D41_RING_ELEMENTS + D41_HIDDEN - 1u) / D41_HIDDEN)
#define D41_PAIR_RECORD_ROWS \
	((uint32_t)(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / (4u * D41_RECORD_ROW_ELEMENTS)))
#define D41_PAIR_RECORD_CHOSEN_ROWS 1u
#define D41_SPREAD_HEADS (D41_HEADS / D41_TP)
#define D41_SPREAD (D41_ROWS && D41_HEADS % D41_TP == 0u && \
	(D41_HEADS / D41_OGROUPS) % D41_SPREAD_HEADS == 0u && \
	D41_WO_A_ROWS % D41_TP == 0u && D41_HIDDEN % D41_TP == 0u)
#define D41_SPREAD_ROWS D41_VERIFY_ROWS

static inline uint32_t D41BackupCopies(uint32_t layer)
{
	return layer < D41_CANDIDATE_SOURCE ? D41_BACKUP_COPIES : 1u;
}

static inline uint32_t D41HasBackupLayer(uint32_t layer)
{
	uint32_t lim = D41_BACKUP_LAYERS;
	return layer < lim;
}

typedef struct D41Counts {
	uint32_t pair[D41_TP * D41_TP], direct_pair[D41_TP];
	uint16_t routes[D41_EXPERTS], direct_sole[D41_EXPERTS];
	uint8_t sole[D41_TP * D41_EXPERTS];
} D41Counts;

typedef struct D41Totals {
	uint32_t pair[D41_TP * D41_TP], direct_pair[D41_TP * D41_TP], routes[D41_EXPERTS];
	uint16_t sole[D41_TP * D41_EXPERTS], direct_sole[D41_TP * D41_EXPERTS];
} D41Totals;

typedef struct D41ReceivedRowsLocal {
	uint32_t first[D41_TP + 1u];
} D41ReceivedRowsLocal;

D41_STATIC_ASSERT(D41_GRAIN == 8u && (D41_TP == 16u || D41_TP == 8u || D41_TP == 4u) &&
	D41_HIDDEN == SPARK_DSV41_FLASH_MODEL_HIDDEN_DIMENSION &&
	D41_HELD_EXPERTS < 255u && sizeof(D41Counts) % 16u == 0u &&
	D41_MOE_ROW_ELEMENTS <= D41_HIDDEN && D41K_HC == 4u && D41_HIDDEN % D41_THREADS == 0u &&
	D41_LOCAL_GROUPS <= D41_MX_MAX_GROUPS &&
	D41_HEADS % (D41_ATTEND_TILES * D41A_QUERIES) == 0u &&
	(!D41_SPREAD || (D41_LOCAL_HEADS == D41_HEADS && D41_SPREAD_ROWS <= D41_OWN_ROWS_MIN &&
		D41_SPREAD_ROWS <= D41_VERIFY_ROWS && D41_SPREAD_HEADS * D41_HEAD_DIM <= D41_HIDDEN)),
	"dsv41_flash geometry");

#include "dsv41_flash_fused.h"

#define D41_RATIO2_PAGE_SLOTS (D41_PAGE_TOKENS / 2u)
#define D41_RATIO2_PAGE_BYTES (D41_SLOT_BYTES * D41_RATIO2_PAGE_SLOTS)
#define D41_RATIO1_PAGE_SLOTS D41_PAGE_TOKENS
#define D41_RATIO1_PAGE_BYTES (D41_SLOT_BYTES * D41_RATIO1_PAGE_SLOTS)

typedef SparkDsv41FlashStagePackHeader D41PackHeader;
typedef SparkDsv41FlashStagePackEntry D41PackEntry;

typedef struct D41Fp8Linear {
	const uint8_t *weight, *scale;
	const uint16_t *wide;
	uint32_t out_d, in_d;
} D41Fp8Linear;

typedef struct D41Mx {
	uint8_t *codes, *scales;
	uint32_t grid;
} D41Mx;

typedef struct D41Layer {
	const uint16_t *attn_norm, *ffn_norm, *q_norm, *kv_norm;
	D41Fp8Linear q_a, q_b, kv_a, o_a[D41_LOCAL_GROUPS], o_b, idx_q_b;
	const uint16_t *idx_wk, *idx_wp, *idx_kn, *c_wkv, *c_wgate, *c_norm, *router;
	const float *sink, *group_sink, *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
	const float *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale, *router_bias;
	const uint8_t *e_w13, *e_w13_scale, *e_w2, *e_w2_scale;
	const uint8_t *e_w13_cells, *e_w2_cells, *e_w13_backup, *e_w2_backup;
	D41Fp8Linear sh_w1, sh_w2, sh_w3, sh_w2_part[D41_SHARED_ROUTED ? D41_TP : 1u];
	D41Fp8Linear sh_w1_split, sh_w3_split, sh_w2_split;
} D41Layer;

struct D41ModelState;

typedef struct D41EngramCall {
	struct D41ModelState *state;
	uint32_t which, rows;
} D41EngramCall;

typedef struct D41EngramAhead {
	pthread_t thread;
	pthread_mutex_t lock;
	pthread_cond_t wake, done;
	uint32_t started, stop, busy, pending, finished, failed, rows;
} D41EngramAhead;

typedef struct D41Engram {
	const uint8_t *payload, *scale;
	D41Fp8Linear wkv, wkv_whole;
	const uint16_t *q_weight, *k_weight;
	uint64_t first_row, local_rows, part, table_rows;
	int64_t *multipliers, *primes, *offsets;
} D41Engram;

typedef struct D41ModelState {
	CudaStageState base;
	const SparkStageRunnerConfiguration *configuration;
	const SparkStageRunnerStep *cur_step;
	SparkGpuStream cur_stream;
	const uint32_t *sk_len, *sk_bnd;
	uint32_t sk_max;
	uint32_t context_slots, max_positions, select_rows, shared_first, shared_width, moe_whole, engram_ahead_step;
	FILE *dump;
	D41PackHeader header;
	D41PackEntry *entries, engram_entries[8];
	SparkWeightdLazyPack *engram_pack;
	char engram_path[1024], engram_sha256[72];
	uint64_t engram_bytes, fp8_side_bytes, cells_bytes, backup_group13, backup_group2, backup_filled;
	uint64_t tap_stride, topk_entries, engram_resident_bytes, ring_bytes, compressor_bytes, history_bytes;
	uint64_t recurrent_bytes, landing_stride[2];
	int32_t engram_pad, *token_map;
	D41Layer layers[D41_LAYERS];
	D41Engram engram[2];
	float *full_frequency, *compress_frequency, *dump_weights;
	uint8_t *fp8_side, *cells, *expert_backup, *expert_group, *owner_host, *backup_host, *group_host;
	uint8_t *backup_cells, *expert_owner, *expert_slot, *engram_rows, *engram_rows_host, *engram_resident;
	uint8_t *engram_ahead_rows_host[2], *engram_ahead_rows[2];
	uint32_t local_score_stride, global_score_stride, step_score_stride, step_ratio2_stride, step_blocks;
	uint32_t candidate_blocks, local_block_stride, global_block_stride, local_block_keep, global_block_keep;
	uint32_t block_round_parts, exchange_rows, exchange_live, exchange_direct, shuffle_rows, moe_rows;
	uint32_t mix_collapsed, own_first, own_rows, own_pad, o_b_ready, owner_reduced, x_complete, tail_owned;
	uint32_t mx_valid, post_mode, tail_target, tail_first_position, compress_done, row_invariant, step_reach;
	uint32_t local_attention, local_upper, landing_keys[2], landing_rows[2], engram_capacity[2], tap_reach, taps;
	uint16_t *exchange_quota_host, *expert_at_host, *dump_streams, *tap_slab;
	int16_t tap_output[D41_LAYERS];
	uint32_t *exchange_counts_host, *tap_first_row, *dump_routes, *dump_step_host;
	D41Totals *exchange_totals_host;
	SparkGpuEvent counts_ready, shared_fork, shared_join;
	SparkGpuStream shared_stream;
	D41ReceivedRowsLocal exchange_received, shuffle_received;
	int64_t *engram_ids_host, *engram_ahead_ids_host[2], *engram_ahead_ids[2];
	D41Mx mx;
	SparkRowFile *engram_file[2];
	D41EngramCall *engram_calls;
	D41EngramAhead engram_ahead;
	_Atomic uint32_t engram_failed;
	LmKvShardView latent_views[4], index_views[4];
	SparkKvShard shard;

	uint16_t *streams, *streams_whole;
	float *pre_whole;
	uint16_t *own_x, *own_out, *own_q, *window_edges;
	float *own_c;
	uint32_t *own_selected, *exchange_slot, *exchange_slot_count, *route_output_row;
	D41Counts *exchange_count, *exchange_counts;
	D41Totals *exchange_totals;
	uint16_t *exchange_quota;
	uint8_t *o_b_all, *o_b_all_scale, *mx_codes, *mx_scales;
	uint16_t *x, *xq, *kv, *window_kv;
	float *mixes;
	uint32_t *mix_counters, *route_counters;
	float *pre_attn, *post_attn, *comb_attn, *post_ffn, *comb_ffn, *pre_head, *pre_init, *c_kv, *c_score;
	uint16_t *c_latent, *c_latent_store;
	uint32_t *emit_row, *bound_ratio2, *bound_ratio1;
	D41Float2 *rope_sc_full, *rope_sc_compress;
	uint32_t *length_ratio2, *length_ratio1, *fork_ratio2, *offset_ratio2, *row_lane, *row_ordinal;
	uint32_t *tail_row_begin, *wave_row_indices, *selected;
	uint8_t *block_mask;
	uint16_t *verify_window;
	float *verify_c_kv, *verify_c_score;
	uint8_t *landing;
	uint16_t *ring_send, *ring_landing;
	uint32_t *gather_plan, *split_selected, *split_offsets;
	uint16_t *attn_merged, *attn_gathered, *partial;
#if !D41_WHOLE
	uint16_t *expert_act;
#endif
	uint16_t *moe_send, *moe_received, *moe_gathered;
	int64_t *engram_ids, *engram_ids_next;
	uint32_t *engram_slot, *engram_counts;
	uint8_t *recurrent;

	uint16_t *engram_embed;
	uint8_t *engram_send, *engram_received;
	uint16_t *engram_kv, *engram_kv_local, *engram_kv_gathered;

	uint16_t *q_latent, *qrq, *q_local, *q_gathered, *idx_key, *idx_pack_local, *idx_query, *idx_w_full;
	float *local_scores, *topk_values;
	uint32_t *topk_positions, *local_selected;
	D41U32x2 *candidates, *candidates_gathered;
	float *block_scores;
	uint32_t *block_local_selected;
	D41U32x2 *block_candidates, *block_gathered;
	uint32_t *block_selected;
	float *records_send, *records_received;
	uint16_t *wo_a_group, *group_input, *wo_a_out;

	float *router_logits, *route_weight, *packed_weight;
	uint32_t *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token;
	uint32_t *tile_prefix_up, *tile_prefix_down;
	uint16_t *expert_gate_up;
#if D41_WHOLE
	uint16_t *expert_act;
#endif
	uint16_t *expert_slice, *moe_final, *shared_gate, *shared_up, *shared_act, *shared_out;
} D41ModelState;

typedef struct D41Frame {
	const SparkStageRunnerStep *root, *step, *current;
	SparkGpuStream stream;
	SparkStageRunnerStep wave_step, tail;
	uint32_t shifted, wave_split, wave_next, wave_first, wave_seq, wave_active;
	uint16_t *streams;
	float *pre_head;
	uint32_t *selected;
	uint8_t *block_mask;
	D41Float2 *rope_sc_full, *rope_sc_compress;
} D41Frame;

static inline SparkGpuError DfSyncCopy(void *dst, const void *src, size_t b, SparkGpuCopyKind k);
static inline SparkGpuError DfHostAlloc(void **host, size_t b, uint32_t flags);
static inline SparkStatus DfHostMap(void **host, void **dev, uint64_t b);
static inline SparkStatus DfHostLaunch(SparkGpuStream st, SparkGpuHostFunction fn, D41EngramCall *c);

static inline void DfSyncFrame(D41ModelState *s, const D41Frame *f)
{
	s->cur_step = f->current;
	s->cur_stream = f->stream;
}

static inline uint64_t DfDim(uint32_t a, uint32_t b)
{
	return ((uint64_t)a << 32) | b;
}

static inline uint32_t DfHi(uint64_t x)
{
	return (uint32_t)(x >> 32);
}

static inline uint32_t DfLo(uint64_t x)
{
	return (uint32_t)x;
}

static inline uint32_t DfPack3(uint32_t a, uint32_t b, uint32_t c)
{
	return a | (b << 8) | (c << 16);
}

static inline uint32_t DfRoutedRows(uint32_t first, uint32_t own, uint32_t rows)
{
	if (first >= rows)
		return 0u;
	return rows - first < own ? rows - first : own;
}

__attribute__((format(printf, 2, 3)))
static inline SparkStatus DfFail(SparkStatus st, const char *fmt, ...)
{
	va_list ap;
	fputs("sparkpipe_dsv41_flash: ", stderr);
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	fputc('\n', stderr);
	SPARK_FAIL(st);
}

#define D41_GPU(e) do { if ((e) != SPARK_GPU_SUCCESS) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); } while (0)
#define D41_LM(e) do { if ((e) != LM_LAUNCH_OK) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); } while (0)
#define D41_TRY(e) do { SparkStatus s_ = (e); if (s_ != SPARK_STATUS_OK) return s_; } while (0)

static inline uint32_t D41Blocks(uint64_t elements)
{
	uint32_t b = LmGridBlocksC(elements, D41_THREADS);
	if (!b)
		return 1u;
	return b < 1024u ? b : 1024u;
}

static inline SparkStatus D41LaunchedAt(uint32_t line)
{
	SparkGpuError e = SparkGpuPeekAtLastError();
	return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK :
		DfFail(SPARK_STATUS_INTERNAL_ERROR, "CUDA error at line %u: %s", line, SparkGpuGetErrorString(e));
}

#define D41Launched() D41LaunchedAt(__LINE__)

static inline SparkStatus DfRound(D41ModelState *s, uint32_t op, uint64_t rows_w, const void *send, void *recv)
{
	uint32_t rows = DfHi(rows_w), w = DfLo(rows_w);
	D41_TRY(D41Launched());
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER)
		return CudaStageRoundNoWire(&s->base, s->cur_stream, op, rows, w, send, recv);
	return CudaStageRound(&s->base, s->cur_stream, op, rows, w, send, recv);
}

#define D41Round(s, op, r, w, snd, rcv) \
	DfRound((s), SPARK_TP_DEVICE_COLLECTIVE_OPERATION_##op, DfDim((r), (w)), (snd), (rcv))

static inline SparkStatus DfHcRound(D41ModelState *s, uint32_t flags, uint64_t rows_w, const void *send, void *recv)
{
	uint32_t op = flags & 0xffu, ffn = (flags >> 8) & 0xffu, fb = flags >> 16, rows = DfHi(rows_w);
	D41_TRY(D41Launched());
	if (!s->dump)
		SparkTpMeshArEpilogueArmHc4(s->cur_stream, (uint64_t)rows * D41_HIDDEN, D41_HIDDEN,
			ffn ? s->post_ffn : s->post_attn, ffn ? s->comb_ffn : s->comb_attn, s->streams);
	SparkStatus st = CudaStageRound(&s->base, s->cur_stream, op, rows, DfLo(rows_w), send, recv);
	if (SparkTpMeshArEpilogueConsumed())
		s->post_mode = 4u;
	else if (st == SPARK_STATUS_OK && fb)
		s->post_mode = fb;
	return st;
}

#define D41PadZeroBf16(dst, pad, cols, stream) \
	do { \
		if ((pad) != 0u) \
			SparkGpuMemsetAsync((dst), 0, (uint64_t)(pad) * (cols) * sizeof(uint16_t), (stream)); \
	} while (0)

static inline uint32_t D41MxReady(const D41Mx *mx, uint32_t rows, uint32_t in_d, uint32_t row_inv)
{
	if (!mx || !mx->codes || rows < D41_MX_MIN_ROWS)
		return 0u;
	if (row_inv && rows > 128u)
		return 0u;
	return in_d % D41_MX_TILE_K == 0u && in_d <= D41_MX_WIDTH;
}

static inline uint32_t DfMxOk(const D41ModelState *s, uint32_t rows, uint32_t in_d)
{
	return D41MxReady(&s->mx, rows, in_d, s->row_invariant);
}

static inline uint32_t D41RowsAttention(const D41ModelState *s)
{
	return D41_ROWS && s->own_rows && DfMxOk(s, s->own_rows, D41_QLORA);
}

static inline uint32_t D41AttentionSplitOwn(const D41ModelState *s, const SparkStageRunnerStep *step)
{
	uint32_t r = step->rows;
	uint32_t sp = (r + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	if (!D41_ROWS || s->own_rows || !step->commit || s->dump)
		return 0u;
	if (s->row_invariant || r <= 160u || !s->own_out || sp * D41_TP > s->base.max_rows)
		return 0u;
	return DfMxOk(s, sp, D41_QLORA) ? sp : 0u;
}

static inline const float *D41CollapsePre(const D41ModelState *s, uint32_t i, D41Part p)
{
	if (p == D41_FFN_PART)
		return s->pre_attn;
	return i == 0u ? s->pre_init : s->pre_head;
}

static inline const uint32_t *D41ForkPositions(const D41ModelState *s, const SparkStageRunnerStep *step, uint32_t r)
{
	if (!step->tree)
		return 0;
	return r == 2u ? s->fork_ratio2 : step->fork_positions;
}

static inline const uint32_t *D41SlotOffsets(const D41ModelState *s, const SparkStageRunnerStep *step, uint32_t r)
{
	if (!step->tree)
		return 0;
	return r == 2u ? s->offset_ratio2 : step->slot_offsets;
}

static inline uint64_t D41DestinationStride(uint32_t rows, uint32_t h)
{
	return (uint64_t)rows * h * D41K_RECORD;
}

static inline uint16_t *D41WindowDst(const D41ModelState *s, uint32_t index, const SparkStageRunnerStep *step)
{
	if (step->commit)
		return s->window_kv;
	return step->rows > D41_VERIFY_ROWS ? 0 : s->verify_window + (uint64_t)index * D41_VERIFY_ROWS * D41_HEAD_DIM;
}

static inline D41Fp8Linear D41RowsOf(const D41Fp8Linear *lin, uint32_t first, uint32_t out_d)
{
	uint64_t f = first;
	return (D41Fp8Linear){
		lin->weight + f * lin->in_d,
		lin->scale + f * (lin->in_d / D41_FP8_BLOCK),
		lin->wide ? lin->wide + f * lin->in_d : 0,
		out_d, lin->in_d
	};
}

static inline void D41SharedSlice(uint32_t rank, uint32_t *first, uint32_t *width)
{
	D41SharedPart(D41_ROWS ? 0u : rank, D41_ROWS ? 1u : D41_TP,
		D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, first, width);
}

static inline SparkStatus DfDumpRoutes(D41ModelState *s, uint32_t routes)
{
	size_t b = (size_t)routes * 4u;
	if (!s->dump)
		return SPARK_STATUS_OK;
	if (SparkGpuStreamSynchronize(s->cur_stream) != SPARK_GPU_SUCCESS ||
		DfSyncCopy(s->dump_routes, s->route_expert, b, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
		DfSyncCopy(s->dump_weights, s->route_weight, b, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus D41DumpRows(D41ModelState *s, uint64_t layer_kind, const uint16_t *rows_bf16, uint64_t rows_w);

#endif
