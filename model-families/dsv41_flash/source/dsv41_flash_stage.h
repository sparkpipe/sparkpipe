#pragma once
#define SPARKPIPE_DSV41_FLASH_STAGE_H 1

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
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
#define D41_KV_RANK(state) (D41_WHOLE ? 0u : (state)->base.tp_rank)
#define D41_ATTENTION_RANK(state) ((state)->base.tp_rank % D41_ATP)
#define D41_RECORDED_ROWS(state) (D41_WHOLE && (state)->base.max_rows > D41_WHOLE_RECORD_ROWS ? D41_WHOLE_RECORD_ROWS : (state)->base.max_rows)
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
D41_STATIC_ASSERT(D41_GRAIN == 8u, "a DSV4.1 candidate block is one context shard grain, so each block lives on one rank");
D41_STATIC_ASSERT(D41_FP8_BLOCK == SPARK_DSV41_FLASH_STAGEPACK_FP8_BLOCK, "the stage reads fp8 scales in the pack's blocks");
D41_STATIC_ASSERT(D41_HIDDEN == SPARK_DSV41_FLASH_MODEL_HIDDEN_DIMENSION && D41_LAYERS == SPARK_DSV41_FLASH_MODEL_LAYER_COUNT &&
	D41_VOCAB == SPARK_DSV41_FLASH_MODEL_OUTPUT_VOCAB_COUNT && D41_HEADS == SPARK_DSV41_FLASH_MODEL_ATTENTION_HEAD_COUNT &&
	D41_HEAD_DIM == SPARK_DSV41_FLASH_MODEL_HEAD_DIMENSION && D41_HEAD_DIM == SPARK_DSV41_FLASH_MODEL_KV_LATENT_DIMENSION &&
	D41_ROPE == SPARK_DSV41_FLASH_MODEL_QK_ROPE_HEAD_DIMENSION && D41_QLORA == SPARK_DSV41_FLASH_MODEL_QUERY_LORA_RANK &&
	D41_OLORA == SPARK_DSV41_FLASH_MODEL_OUTPUT_LORA_RANK && D41_OGROUPS == SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT &&
	D41_INDEX_HEADS == SPARK_DSV41_FLASH_MODEL_INDEX_HEAD_COUNT && D41_INDEX_DIM == SPARK_DSV41_FLASH_MODEL_INDEX_HEAD_DIMENSION &&
	D41_EXPERTS == SPARK_DSV41_FLASH_MODEL_ROUTED_EXPERT_COUNT && D41_TOPK == SPARK_DSV41_FLASH_MODEL_EXPERTS_PER_TOKEN &&
	D41_MOE_INTER == SPARK_DSV41_FLASH_MODEL_MOE_INTERMEDIATE_DIMENSION,
	"the stage reads the tensors the pack contract shapes");
#define D41_A2A_HEADS SPARK_DSV41_FLASH_STAGE_A2A_HEADS
#define D41_LOCAL_HEADS (D41_HEADS / D41_ATP)
#define D41_LOCAL_INDEX_HEADS (D41_INDEX_HEADS / D41_ATP)
#define D41_LOCAL_EXPERTS (D41_EXPERTS / D41_TP)
#define D41_EXPERT_SLICE (D41_MOE_INTER / D41_TP)
#define D41_HIDDEN_SLICE (D41_HIDDEN / D41_TP)
#define D41_MOE_CODES (D41_TP != 16u && D41_EXPERT_SLICE % (2u * D41_FP8_BLOCK) == 0u ? 1u : 0u)
#define D41_MOE_ROUTE_ELEMENTS (D41_MOE_CODES != 0u ? D41_EXPERT_SLICE / 2u + D41_EXPERT_SLICE / (2u * D41_FP8_BLOCK) : D41_EXPERT_SLICE)
#define D41_SHARED_ROUTED D41_MOE_CODES
#define D41_SHARED_SLICE_MAX ((D41_MOE_INTER / D41_SHARED_GRANULE + D41_TP - 1u) / D41_TP * D41_SHARED_GRANULE)
#define D41_MOE_SHARED_ELEMENTS (D41_SHARED_ROUTED != 0u ? (D41_SHARED_SLICE_MAX / 2u + D41_SHARED_SLICE_MAX / (2u * D41_FP8_BLOCK) + 7u) / 8u * 8u : 0u)
#define D41_MOE_ROW_ELEMENTS (D41_SHARED_ROUTED != 0u ? (D41_MOE_SHARED_ELEMENTS + D41_TOPK * D41_MOE_ROUTE_ELEMENTS + 7u) / 8u * 8u : \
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
static inline uint32_t D41BackupCopies(uint32_t layer) { return layer < D41_CANDIDATE_SOURCE ? D41_BACKUP_COPIES : 1u; }
static inline uint32_t D41HasBackupLayer(uint32_t layer) { const uint32_t limit = D41_BACKUP_LAYERS; return layer < limit ? 1u : 0u; }

typedef struct D41Counts
{
	uint32_t pair[D41_TP * D41_TP];
	uint32_t direct_pair[D41_TP];
	uint16_t routes[D41_EXPERTS];
	uint16_t direct_sole[D41_EXPERTS];
	uint8_t sole[D41_TP * D41_EXPERTS];
} D41Counts;

typedef struct D41Totals
{
	uint32_t pair[D41_TP * D41_TP];
	uint32_t direct_pair[D41_TP * D41_TP];
	uint32_t routes[D41_EXPERTS];
	uint16_t sole[D41_TP * D41_EXPERTS];
	uint16_t direct_sole[D41_TP * D41_EXPERTS];
} D41Totals;

typedef struct D41ReceivedRowsLocal
{
	uint32_t first[D41_TP + 1u];
} D41ReceivedRowsLocal;

D41_STATIC_ASSERT(D41_HELD_EXPERTS < 255u && D41_BACKUP_LAYERS <= 64u && sizeof(D41Counts) % 16u == 0u &&
	sizeof(D41Counts) <= D41_HIDDEN * sizeof(uint16_t) && offsetof(D41Counts, routes) % 16u == 0u,
	"held groups fit a byte, filled layers a 64-bit mask, and a rank's counts gather as whole 16-byte rows");
#define D41_OWNER_OUTPUT_ELEMENTS ((D41_WO_A_ROWS + D41_WO_A_ROWS / D41_FP8_BLOCK) / 2u)
#define D41_OWN_ROWS_STEP SPARK_DSV41_FLASH_STAGE_OWN_ROWS_STEP
#define D41_WINDOW_EDGE_ROWS 256u
#define D41_WHOLE_RECORD_ROWS (D41_LOCAL_HEADS > D41A_QUERIES ? 2u * D41_OWN_ROWS_STEP : 2u * SPARK_STAGE_RUNNER_GRAPH_ROWS)
#define D41_MX_BASE (D41_ENGRAM_EMBED > D41_HIDDEN ? D41_ENGRAM_EMBED : D41_HIDDEN)
#define D41_MX_WIDTH (D41_ROWS && D41_WO_A_ROWS > D41_MX_BASE ? D41_WO_A_ROWS : D41_MX_BASE)
#define D41_NORM_SPLIT_ROWS 16u
#define D41_TAIL_MIN_ROWS (LM_SKINNY_ROWS_WIDE > D41_SKINNY_EXPERT_ROWS ? LM_SKINNY_ROWS_WIDE : D41_SKINNY_EXPERT_ROWS)
#define D41_RECORD_ROW_ELEMENTS (D41_LOCAL_HEADS * D41K_RECORD * (uint32_t)(sizeof(float) / sizeof(uint16_t)))
#define D41_ENGRAM_SPLIT_ROWS SPARK_DSV41_FLASH_STAGE_ENGRAM_SPLIT_ROWS
#define D41_ENGRAM_HALF (D41_ENGRAM_EMBED / 2u)

#define D41_RING_ELEMENTS (D41_RING_ROWS * D41_HEAD_DIM)
#define D41_RING_LANDING_ROWS ((D41_LAYERS * D41_RING_ELEMENTS + D41_HIDDEN - 1u) / D41_HIDDEN)
#define D41_PAIR_RECORD_ROWS ((uint32_t)(SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / (2u * D41_RECORD_ROW_ELEMENTS * sizeof(uint16_t))))
D41_STATIC_ASSERT(D41_WHOLE || D41_PAIR_RECORD_ROWS >= 1u, "a pair-duplicated record row fits a staging slot");
#define D41_PAIR_RECORD_CHOSEN_ROWS 1u
D41_STATIC_ASSERT(D41_WHOLE || D41_PAIR_RECORD_CHOSEN_ROWS <= D41_PAIR_RECORD_ROWS, "pair-duplicated records are chosen only where they fit a staging slot");
D41_STATIC_ASSERT(D41_WHOLE || (D41_RECORD_ROW_ELEMENTS <= D41_HIDDEN && D41_RECORD_ROW_ELEMENTS % 8u == 0u),
	"one row of attention records fits a collective row and keeps 16-byte copies");
D41_STATIC_ASSERT(D41_ENGRAM_EMBED % 2u == 0u && D41_ENGRAM_HALF <= D41_HIDDEN && D41_ENGRAM_HALF % 8u == 0u,
	"an engram embedding row splits into two collective rows");
D41_STATIC_ASSERT((D41_WHOLE ? D41_INDEX_PACK : D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) <= D41_HIDDEN && D41_INDEX_PACK % 8u == 0u,
	"the index query pack rides in a collective row, with the queries where the context is cut across ranks, and keeps 16-byte copies");
D41_STATIC_ASSERT(D41_TP == 16u || D41_TP == 8u || D41_TP == 4u, "the stage is built for sixteen, eight or four ranks");
D41_STATIC_ASSERT(D41_ATP != 16u || (D41_INDEX_PACK == 264u && D41_LOCAL_GROUPS == 1u && D41_GROUP_ROWS == 512u && D41_ENGRAM_KV_PARTS == 1u),
	"sixteen ranks keep the exchange rows their packs and caches were made with");
D41_STATIC_ASSERT(D41_WHOLE == (D41_ATP <= D41_OGROUPS) && D41_WINDOW % D41_KV_TP == 0u && D41_GROUP_ROWS % D41_FP8_BLOCK == 0u &&
	D41_LOCAL_HEADS * D41_HEAD_DIM == D41_GROUP_WIDTH * D41_LOCAL_GROUPS / (D41_ATP > D41_OGROUPS ? 2u : 1u),
	"a rank that keeps the whole context holds whole output groups, and a rank of sixteen holds half of one");
D41_STATIC_ASSERT(D41_WINDOW == D41K_WINDOW_KEYS && (!D41_WHOLE || D41_RING_ROWS == D41_WINDOW), "a rank that keeps the whole window folds all of its keys in one pass");
D41_STATIC_ASSERT(D41_ENGRAM_KV_LOCAL % D41_ENGRAM_KV_PARTS == 0u && D41_ENGRAM_KV_LOCAL / D41_ENGRAM_KV_PARTS <= D41_HIDDEN &&
	D41_ENGRAM_KV_LOCAL / D41_ENGRAM_KV_PARTS % 8u == 0u, "a rank's engram key/value slice gathers as whole collective rows");
D41_STATIC_ASSERT(D41_HEAD_DIM % D41_THREADS == 0u && (D41_HEAD_DIM - D41_ROPE) % D41_FP8_BLOCK == 0u && D41_ROPE == 2u * D41K_ROPE_PAIRS,
	"the key/value norm covers whole rows per thread block, and its rotary pairs sit in whole fp8 groups of one warp");
D41_STATIC_ASSERT(D41_MOE_INTER % D41_TP == 0u && D41_HIDDEN % D41_TP == 0u && D41_EXPERT_SLICE % 16u == 0u && D41_HIDDEN_SLICE % 32u == 0u,
	"every rank holds whole 16-neuron cells of each expert slice and whole 32-wide tensor-core tiles of the down slice");
D41_STATIC_ASSERT(D41_MOE_ROW_ELEMENTS <= D41_HIDDEN && D41_MOE_ROW_ELEMENTS % 8u == 0u && D41_HIDDEN_SLICE % 8u == 0u,
	"the MoE exchange rows fit a collective row and keep 16-byte copies");
D41_STATIC_ASSERT(D41_MOE_INTER % D41_THREADS == 0u, "the activation assembly covers whole fp8 groups with full warps");
D41_STATIC_ASSERT(D41_MOE_CODES == 0u || (D41_EXPERT_SLICE % 16u == 0u && (D41_EXPERT_SLICE / D41_FP8_BLOCK) % 2u == 0u && D41_MOE_INTER % 128u == 0u),
	"the down projection's fp8 rows assemble from 16-byte code vectors and 2-byte scale pairs of one source each and split into 128-wide tiles");
D41_STATIC_ASSERT(!D41_WHOLE || (D41_HIDDEN % D41_FP8_BLOCK == 0u && D41_FFN_GATHER_ELEMENTS <= D41_HIDDEN && 2u * D41_FFN_GATHER_ELEMENTS <= D41_TP * D41_MOE_ROW_ELEMENTS),
	"an owner's expert input rows cross as fp8 codes, scales and routes inside the MoE exchange buffers");
D41_STATIC_ASSERT(!D41_WHOLE || (D41_WO_A_ROWS % D41_MX_TILE_K == 0u && D41_OWNER_OUTPUT_ELEMENTS % 8u == 0u && D41_OWNER_OUTPUT_ELEMENTS <= D41_HIDDEN &&
	D41_OWNER_OUTPUT_ELEMENTS <= D41_TP * D41_MOE_ROW_ELEMENTS && D41_WO_A_ROWS / 2u <= D41_HIDDEN),
	"an owner's attention output rows cross as fp8 codes with their scales inside the MoE exchange buffers, and every rank's o_b rows gather as collective rows");
D41_STATIC_ASSERT(!D41_WHOLE || D41_HIDDEN <= D41_TP * D41_MOE_ROW_ELEMENTS,
	"an owner's tap rows gather to every rank as hidden-wide collective rows inside the MoE exchange buffers");
D41_STATIC_ASSERT(D41_SHARED_ROUTED == 0u || (D41_SHARED_GRANULE % (4u * D41_FP8_BLOCK) == 0u && D41_HIDDEN_SLICE % D41_FP8_BLOCK == 0u),
	"a routed shared slice is whole 16-byte rows of fp8 codes with 4-byte scale rows, and each rank's down columns are whole fp8 row blocks");
D41_STATIC_ASSERT(D41_WINDOW_EDGE_ROWS >= D41_WINDOW + D41_OWN_ROWS_STEP - 1u && D41_HEAD_DIM == D41K_LATENT,
	"a rank's last rows cover the next rank's window and the step's last window past any padding rows");
D41_STATIC_ASSERT(D41_ENGRAM_HEAD_DIM == D41K_ENGRAM_DIM && D41K_ENGRAM_RECORD_BYTES % 16u == 0u, "an engram record holds one fp8 row, its scales and padding to 16 bytes");
D41_STATIC_ASSERT(D41_ENGRAM_KV_ROWS % (D41_TP * D41_FP8_BLOCK) == 0u, "the engram key/value rows split into whole fp8 blocks per rank");
D41_STATIC_ASSERT(D41_ENGRAM_KV_ROWS == SPARK_DSV41_FLASH_ENGRAM_KV_ROWS && D41_ENGRAM_EMBED == SPARK_DSV41_FLASH_ENGRAM_EMBED_COLUMNS &&
	D41_ENGRAM_HEAD_DIM == SPARK_DSV41_FLASH_MODEL_ENGRAM_HEAD_DIMENSION && D41K_HC == SPARK_DSV41_FLASH_MODEL_HC_MULT, "the stage reads the engram shard the format check accepts");
D41_STATIC_ASSERT(!D41_ROWS || D41_MOE_INTER / D41_SHARED_GRANULE >= D41_TP, "every rank takes at least one granule of the shared expert");
D41_STATIC_ASSERT(D41_MOE_INTER % D41_SHARED_GRANULE == 0u && D41_SHARED_GRANULE % D41_FP8_BLOCK == 0u,
	"the shared expert width splits into whole fp8 blocks and whole dense GEMM k tiles");
D41_STATIC_ASSERT(D41K_HC == 4u, "the stream expansion writes every hyper-connection stream");

#include "dsv41_flash_fused.h"

#define D41_RATIO2_PAGE_SLOTS (D41_PAGE_TOKENS / 2u)
#define D41_RATIO2_PAGE_BYTES (D41_SLOT_BYTES * D41_RATIO2_PAGE_SLOTS)
#define D41_RATIO1_PAGE_SLOTS D41_PAGE_TOKENS
#define D41_RATIO1_PAGE_BYTES (D41_SLOT_BYTES * D41_RATIO1_PAGE_SLOTS)

typedef SparkDsv41FlashStagePackHeader D41PackHeader;
typedef SparkDsv41FlashStagePackEntry D41PackEntry;

typedef struct D41Fp8Linear
{
	const uint8_t *weight, *scale;
	const uint16_t *wide;
} D41Fp8Linear;

typedef struct D41Mx
{
	uint8_t *codes, *scales;
	uint32_t grid;
} D41Mx;

typedef struct D41Layer
{
	const uint16_t *attn_norm, *ffn_norm, *q_norm, *kv_norm;
	D41Fp8Linear q_a, q_b, kv_a, o_a[D41_LOCAL_GROUPS], o_b, idx_q_b;
	const uint16_t *idx_wk, *idx_wp, *idx_kn, *c_wkv, *c_wgate, *c_norm;
	const float *sink, *group_sink, *hc_attn_fn, *hc_attn_base, *hc_attn_scale, *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
	const uint16_t *router;
	const float *router_bias;
	const uint8_t *e_w13, *e_w13_scale, *e_w2, *e_w2_scale;
	const uint8_t *e_w13_cells, *e_w2_cells, *e_w13_backup, *e_w2_backup;
	D41Fp8Linear sh_w1, sh_w2, sh_w3, sh_w2_part[D41_SHARED_ROUTED != 0u ? D41_TP : 1u];
	D41Fp8Linear sh_w1_split, sh_w3_split, sh_w2_split;
} D41Layer;

struct D41ModelState;

typedef struct D41EngramCall
{
	struct D41ModelState *state;
	uint32_t which, rows;
} D41EngramCall;

typedef struct D41EngramAhead
{
	pthread_t thread;
	pthread_mutex_t lock;
	pthread_cond_t wake, done;
	uint32_t started, stop, busy, pending, finished, failed, rows;
} D41EngramAhead;

typedef struct D41Engram
{
	const uint8_t *payload, *scale;
	D41Fp8Linear wkv, wkv_whole;
	const uint16_t *q_weight, *k_weight;
	uint64_t first_row, local_rows, part, table_rows;
	int64_t *multipliers, *primes, *offsets;
} D41Engram;

typedef struct D41ModelState
{
	CudaStageState base;
	const SparkStageRunnerConfiguration *configuration;
	uint32_t context_slots, max_context;
	FILE *pack_file;
	D41PackHeader header;
	D41PackEntry *entries;
	SparkWeightdLazyPack *engram_pack;
	char engram_path[1024], engram_sha256[72];
	uint64_t engram_bytes;
	D41PackEntry engram_entries[8];
	int32_t engram_pad;
	int32_t *token_map;
	D41Layer layers[D41_LAYERS];
	D41Engram engram[2];
	float *full_frequency, *compress_frequency;
	D41Float2 *rope_sc_full, *rope_sc_compress;
	uint8_t *fp8_side;
	uint64_t fp8_side_bytes;
	uint8_t *cells;
	uint64_t cells_bytes;
	uint64_t record_chunk_floats, a2a_units;
	uint32_t local_score_stride, global_score_stride, step_score_stride, step_ratio2_stride, step_blocks;
	uint32_t candidate_blocks, local_block_stride, global_block_stride, local_block_keep, global_block_keep, block_round_parts;
	uint16_t *streams, *x, *xq, *q_latent, *qrq, *q_local, *q_gathered, *kv, *window_kv;
	uint16_t *own_x, *own_out, *own_q, *window_edges, *streams_whole;
	float *own_c;
	uint32_t *own_selected, *exchange_slot, *exchange_slot_count, *exchange_counts_host, *route_output_row;
	D41Counts *exchange_count, *exchange_counts;
	D41Totals *exchange_totals, *exchange_totals_host;
	uint16_t *exchange_quota, *exchange_quota_host, *expert_at_host;
	uint8_t *expert_backup, *expert_group, *owner_host, *backup_host, *group_host, *backup_cells;
	uint64_t backup_group13, backup_group2, backup_filled;
	SparkGpuEvent counts_ready;
	SparkGpuStream shared_stream;
	SparkGpuEvent shared_fork, shared_join;
	uint32_t exchange_rows, exchange_live, exchange_direct, shuffle_rows, moe_rows;
	D41ReceivedRowsLocal exchange_received, shuffle_received;
	uint8_t *expert_owner, *expert_slot;
	int64_t *engram_ids_next;
	uint32_t *engram_slot, *engram_counts, engram_capacity[2];
	uint8_t *engram_send, *engram_received;
	D41Mx mx;
	float *mixes, *pre_attn, *post_attn, *comb_attn, *post_ffn, *comb_ffn, *pre_head, *pre_whole;
	uint32_t *mix_counters, mix_collapsed, *route_counters;
	uint32_t own_first, own_rows, own_pad, o_b_ready, owner_reduced, x_complete, tail_owned, mx_valid, post_mode;
	uint8_t *o_b_all, *o_b_all_scale;
	float *c_kv, *c_score;
	uint16_t *c_latent, *c_latent_store, *idx_key, *idx_pack_local, *idx_query, *idx_w_full;
	uint32_t *emit_row, *bound_ratio2, *bound_ratio1, *length_ratio2, *length_ratio1, *fork_ratio2, *offset_ratio2, *row_lane, *row_ordinal, *tail_row_begin, *wave_row_indices;
	uint32_t tail_target, tail_first_position, compress_done, row_invariant, step_reach;
	uint32_t local_attention, local_upper, landing_keys[2], landing_rows[2];
	int16_t tap_output[D41_LAYERS];
	uint16_t *tap_slab;
	uint64_t tap_stride;
	uint32_t *tap_first_row;
	uint32_t tap_reach, taps;
	uint64_t landing_stride[2];
	uint8_t *landing;
	uint16_t *ring_send, *ring_landing;
	uint32_t *gather_plan, *split_selected, *split_offsets;
	float *local_scores, *topk_values;
	uint32_t *local_selected, *selected, *topk_positions;
	uint64_t topk_entries;
	D41U32x2 *candidates, *candidates_gathered;
	float *block_scores;
	uint32_t *block_local_selected, *block_selected;
	D41U32x2 *block_candidates, *block_gathered;
	uint8_t *block_mask;
	uint16_t *verify_window;
	float *verify_c_kv, *verify_c_score;
	float *records_send, *records_received;
	uint16_t *attn_merged, *attn_gathered, *group_input, *wo_a_out, *partial;
	float *pre_init;
	uint32_t max_positions;
	float *router_logits, *route_weight, *packed_weight;
	uint32_t *route_expert, *route_global, *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	uint16_t *expert_gate_up, *expert_act, *expert_slice, *moe_send, *moe_received, *moe_final, *moe_gathered;
	uint16_t *moe_out, *shared_gate, *shared_up, *shared_act, *shared_out;
	int64_t *engram_ids;
	uint16_t *engram_embed, *engram_kv, *engram_kv_local, *engram_kv_gathered;
	SparkRowFile *engram_file[2];
	int64_t *engram_ids_host;
	uint8_t *engram_rows, *engram_rows_host, *engram_resident;
	uint64_t engram_resident_bytes;
	D41EngramCall *engram_calls;
	D41EngramAhead engram_ahead;
	int64_t *engram_ahead_ids_host[2], *engram_ahead_ids[2];
	uint8_t *engram_ahead_rows_host[2], *engram_ahead_rows[2];
	uint32_t engram_ahead_step;
	volatile uint32_t engram_failed;
	uint32_t select_rows;
	uint16_t *wo_a_group;
	uint32_t shared_first, shared_width, moe_whole;
	uint8_t *recurrent;
	uint64_t ring_bytes, compressor_bytes, history_bytes, recurrent_bytes;
	LmKvShardView latent_views[4], index_views[4];
	FILE *dump;
	uint16_t *dump_streams;
	uint32_t *dump_routes;
	float *dump_weights;
	SparkKvShard shard;
} D41ModelState;

static uint32_t D41Blocks(uint64_t elements) { const uint32_t b = LmGridBlocksC(elements, D41_THREADS); return b < 1024u ? (b == 0u ? 1u : b) : 1024u; }
static SparkStatus D41LaunchedAt(uint32_t line)
{
	const SparkGpuError e = SparkGpuPeekAtLastError();
	if ( e == SPARK_GPU_SUCCESS ) return SPARK_STATUS_OK;
	fprintf(stderr, "sparkpipe_dsv41_flash: CUDA error seen at line %u: %s\n", line, SparkGpuGetErrorString(e));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}
#define D41Launched() D41LaunchedAt(__LINE__)
#define D41Round(st, stream, op, rows, width, send, recv) (SPARK_TP_DEVICE_COLLECTIVE_OPERATION_##op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER ? CudaStageRoundNoWire(&(st)->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_##op, rows, width, send, recv) : CudaStageRound(&(st)->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_##op, rows, width, send, recv))
#define D41PadZeroBf16(dst, pad, cols, stream) do { if ( (pad) != 0u ) { const uint64_t pb_ = (uint64_t)(pad) * (cols) * sizeof(uint16_t); (void)SparkGpuMemsetAsync((dst), 0, pb_, (stream)); } } while ( 0 )

static int32_t D41ProjectSkip(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_d, uint32_t out_d,
	uint32_t sms, uint32_t row_inv, SparkGpuStream stream, const uint32_t *s_seq, const uint32_t *s_ctx, const uint32_t *s_pos, uint32_t s_max)
{
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_inv != 0u || (out_d <= 32u && rows <= 64u) )
	{
		LmSkinnyArguments a; memset(&a, 0, sizeof(a));
		a.weight = (const uint8_t *)w; a.activation = src; a.output_bf16 = dst; a.output_f32 = dst_f32; a.scale = LmScaleTensorNone();
		a.rows = rows; a.input_dimension = in_d; a.output_dimension = out_d;
		a.skip_sequence_of_row = s_seq; a.skip_context_length = s_ctx; a.skip_row_position = s_pos; a.skip_max_context = s_max;
		const int32_t st = LmSkinnyLaunchC(LM_FMT_BF16, &a, stream, row_inv != 0u || rows > LM_SKINNY_ROWS_WIDE ? 1u : 0u, 1u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		LM_LAUNCH_REFUSE("dsv41 linear: the skinny kernel refused %u rows of a %u x %u projection; waves of up to %u rows and row-invariant waves run on it, so the weight and activation need 16-byte alignment and an input that is a multiple of 8\n", rows, out_d, in_d, LM_SKINNY_ROWS_WIDE);
	}
	const int32_t st = LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dst, dst_f32, rows, in_d, out_d, 0u, 0u, sms, stream);
	if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	LM_LAUNCH_REFUSE("dsv41 linear: the stream GEMM refused %u rows of a %u x %u projection; prefill waves run on it, so the input must be a multiple of 64, the output even and the operands 16-byte aligned\n", rows, out_d, in_d);
}
static inline int32_t D41Project(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t sms, uint32_t row_inv, SparkGpuStream stream)
{ return D41ProjectSkip(w, src, dst, dst_f32, rows, in_d, out_d, sms, row_inv, stream, 0, 0, 0, 0u); }

static uint32_t D41MxReady(const D41Mx *mx, uint32_t rows, uint32_t in_d, uint32_t row_inv)
{ return mx != 0 && mx->codes != 0 && rows >= D41_MX_MIN_ROWS && (row_inv == 0u || rows <= 128u) && in_d % D41_MX_TILE_K == 0u && in_d <= D41_MX_WIDTH ? 1u : 0u; }
static uint32_t D41RowsAttention(const D41ModelState *s) { return D41_ROWS && s->own_rows != 0u && D41MxReady(&s->mx, s->own_rows, D41_QLORA, s->row_invariant) != 0u ? 1u : 0u; }
static uint32_t D41AttentionSplitOwn(const D41ModelState *s, const SparkStageRunnerStep *step)
{
	const uint32_t r = step->rows, sp = (r + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	return D41_ROWS && s->own_rows == 0u && step->commit != 0u && s->dump == 0 && s->row_invariant == 0u && r > 160u && s->own_out != 0 &&
		sp * D41_TP <= s->base.max_rows && D41MxReady(&s->mx, sp, D41_QLORA, s->row_invariant) != 0u ? sp : 0u;
}
static uint32_t D41MxSmallReady(const D41Mx *mx, const D41Fp8Linear *lin, const void *dst, uint32_t rows, uint32_t in_d, uint32_t out_d)
{
	return rows != 0u && rows <= 256u && in_d % D41_MX_TILE_K == 0u && out_d != 0u && (out_d & 1u) == 0u &&
		(((uintptr_t)mx->codes | (uintptr_t)lin->weight) & 15u) == 0u && (((uintptr_t)mx->scales | (uintptr_t)lin->scale | (uintptr_t)dst) & 3u) == 0u ? 1u : 0u;
}
static void D41MxBatchSet(D41MxBatchDesc *d, uint32_t i, const D41Mx *mx, const D41Fp8Linear *lin, uint16_t *out, uint32_t in_d, uint32_t out_d, uint32_t stride, uint32_t col)
{
	d->act[i] = mx->codes; d->act_scale[i] = mx->scales; d->w[i] = lin->weight; d->ws[i] = lin->scale; d->out[i] = out;
	d->in_dim[i] = in_d; d->out_dim[i] = out_d; d->out_stride[i] = stride != 0u ? stride : out_d; d->out_col[i] = col;
}
static int32_t D41LaunchMxBatch(D41MxBatchDesc desc, uint32_t count, uint32_t rows, SparkGpuStream stream)
{
	uint32_t acc = 0u, my = (rows + 15u) / 16u;
	for ( uint32_t i = 0u; i < 4u; ++i ) { if ( i < count ) acc += (desc.out_dim[i] + 15u) / 16u; desc.tile_end[i] = acc; }
	uint32_t tn = 16u;
	if ( acc * my < 48u ) { tn = 8u; acc = 0u; for ( uint32_t i = 0u; i < 4u; ++i ) { if ( i < count ) acc += (desc.out_dim[i] + 7u) / 8u; desc.tile_end[i] = acc; } }
	return D41MxGemmBatch16LaunchC(tn, D41Grid2(acc, my), stream, &desc, rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static int32_t D41LaunchMxSmallC(uint32_t out_f32, uint32_t wide, const D41Mx *mx, const D41Fp8Linear *first, void *first_dst, uint32_t first_dim,
	const D41Fp8Linear *second, void *second_dst, uint32_t second_dim, uint32_t rows, uint32_t in_d, uint32_t out_stride, uint32_t out_col,
	const uint32_t *s_seq, const uint32_t *s_ctx, const uint32_t *s_pos, uint32_t s_max, SparkGpuStream stream)
{
	const uint32_t tm = wide != 0u ? 32u : 16u, tn = wide != 0u ? 64u : 32u;
	const uint32_t gx = (first_dim + tn - 1u) / tn + (second_dim != 0u ? (second_dim + tn - 1u) / tn : 0u);
	return D41MxGemmSmallLaunchC(tm, out_f32, D41Grid2(gx, (rows + tm - 1u) / tm), stream,
		mx->codes, mx->scales, first->weight, first->scale, first_dst, first_dim, second != 0 ? second->weight : (const uint8_t *)0,
		second != 0 ? second->scale : (const uint8_t *)0, second_dst, second_dim, rows, in_d, out_stride, out_col,
		s_seq, s_ctx, s_pos, s_max) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static int32_t D41LinearMxEx(const D41Fp8Linear *lin, const D41Mx *mx, uint16_t *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t sms,
	SparkGpuStream stream, uint32_t out_stride, uint32_t out_col, const uint32_t *s_seq, const uint32_t *s_ctx, const uint32_t *s_pos, uint32_t s_max, uint32_t row_inv)
{
	LmWeightPrefetchNote(stream, lin->weight, (uint64_t)out_d * in_d);
	if ( D41MxSmallReady(mx, lin, dst, rows, in_d, out_d) != 0u && ((out_stride | out_col) & 1u) == 0u )
	{
		if ( rows <= 16u || row_inv != 0u )
		{
			D41MxBatchDesc desc; memset(&desc, 0, sizeof(desc));
			D41MxBatchSet(&desc, 0u, mx, lin, dst, in_d, out_d, out_stride, out_col);
			desc.skip_seq = s_seq; desc.skip_len = s_ctx; desc.skip_bound = s_pos; desc.skip_max = s_max;
			return D41LaunchMxBatch(desc, 1u, rows, stream);
		}
		if ( ((rows + 31u) / 32u) * ((out_d + 127u) / 128u) < sms )
			return D41LaunchMxSmallC(0u, (rows > 16u && ((rows + 31u) / 32u) * ((out_d + 63u) / 64u) >= sms) ? 1u : 0u,
				mx, lin, dst, out_d, (const D41Fp8Linear *)0, (void *)0, 0u, rows, in_d, out_stride, out_col, s_seq, s_ctx, s_pos, s_max, stream);
	}
	return D41MxGemmDenseGrid(mx->codes, mx->scales, lin->weight, lin->scale, dst, rows, in_d, out_d, out_stride, out_col, sms, mx->grid != 0u ? mx->grid : sms, stream);
}
static inline int32_t D41LinearMx(const D41Fp8Linear *lin, const D41Mx *mx, uint16_t *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t sms, SparkGpuStream stream)
{ return D41LinearMxEx(lin, mx, dst, rows, in_d, out_d, sms, stream, 0u, 0u, 0, 0, 0, 0u, 0u); }
static int32_t D41LinearMxF32(const D41Fp8Linear *lin, const D41Mx *mx, float *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, SparkGpuStream stream, uint32_t row_inv)
{
	LmWeightPrefetchNote(stream, lin->weight, (uint64_t)out_d * in_d);
	if ( D41MxSmallReady(mx, lin, dst, rows, in_d, out_d) == 0u ) return LM_LAUNCH_ERR_SHAPE;
	return D41LaunchMxSmallC(1u, (rows > 16u && row_inv == 0u) ? 1u : 0u, mx, lin, dst, out_d, (const D41Fp8Linear *)0, (void *)0, 0u, rows, in_d, 0u, 0u, 0, 0, 0, 0u, stream);
}
static int32_t D41SkinnyFp8(const D41Fp8Linear *lin, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t stride, uint32_t col, uint32_t row_inv, SparkGpuStream stream)
{
	LmSkinnyArguments a; memset(&a, 0, sizeof(a));
	a.weight = lin->weight; a.activation = src; a.output_bf16 = dst; a.output_f32 = dst_f32;
	a.scale = LmScaleTensorBlockUe8m0(lin->scale, 1u, out_d, in_d, 1u, LM_MXFP8_GROUP);
	a.rows = rows; a.input_dimension = in_d; a.output_dimension = out_d; a.output_row_stride = stride; a.output_column_offset = col;
	return LmSkinnyLaunchC(LM_FMT_MXFP8, &a, stream, row_inv, 1u);
}
static inline int32_t D41SkinnyLinear(const D41Fp8Linear *lin, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t stride, uint32_t col, uint32_t row_inv, SparkGpuStream stream)
{ return D41SkinnyFp8(lin, src, dst, (float *)0, rows, in_d, out_d, stride, col, row_inv, stream); }
static inline int32_t D41LinearF32(const D41Fp8Linear *lin, const uint16_t *src, float *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t row_inv, SparkGpuStream stream)
{ return D41SkinnyFp8(lin, src, (uint16_t *)0, dst, rows, in_d, out_d, 0u, 0u, row_inv, stream); }
static int32_t D41Linear(const D41Fp8Linear *lin, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t sms, uint32_t row_inv, const D41Mx *mx, SparkGpuStream stream)
{
	if ( D41MxReady(mx, rows, in_d, row_inv) != 0u )
	{
		const int32_t st = D41MxQuantize(src, mx->codes, mx->scales, (uint64_t)rows * in_d, stream);
		return st != LM_LAUNCH_OK ? st : D41LinearMxEx(lin, mx, dst, rows, in_d, out_d, sms, stream, 0u, 0u, 0, 0, 0, 0u, row_inv);
	}
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_inv != 0u )
	{
		const int32_t st = D41SkinnyLinear(lin, src, dst, rows, in_d, out_d, 0u, 0u, row_inv, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		LM_LAUNCH_REFUSE("dsv41 fp8 linear: the skinny kernel refused %u rows of a %u x %u projection; waves of up to %u rows and row-invariant waves run on it, so the weight needs 16-byte alignment, an input that is a multiple of 32 and a ue8m0 scale for every 32-wide block\n", rows, out_d, in_d, LM_SKINNY_ROWS_WIDE);
	}
	if ( lin->wide == 0 ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmStreamGemmDenseC(LM_FMT_BF16_B32, lin->wide, LmScaleTensorNone(), src, dst, (float *)0, rows, in_d, out_d, 0u, 0u, sms, stream);
}
static LmSkinnyDenseTarget D41Target(const D41Fp8Linear *lin, uint16_t *dst, uint32_t in_d, uint32_t out_d)
{
	LmSkinnyDenseTarget t; memset(&t, 0, sizeof(t));
	t.weight = lin->weight; t.output_bf16 = dst; t.output_dimension = out_d;
	t.scale = LmScaleTensorBlockUe8m0(lin->scale, 1u, out_d, in_d, 1u, LM_MXFP8_GROUP);
	return t;
}
static int32_t D41LinearPairMxEx(const D41Fp8Linear *a, const D41Fp8Linear *b, const D41Mx *mx, uint16_t *da, uint16_t *db, uint32_t rows, uint32_t in_d,
	uint32_t dim_a, uint32_t dim_b, uint32_t sms, SparkGpuStream stream, const uint32_t *s_seq, const uint32_t *s_ctx, const uint32_t *s_pos, uint32_t s_max, uint32_t row_inv)
{
	LmWeightPrefetchNote(stream, a->weight, (uint64_t)dim_a * in_d);
	LmWeightPrefetchNote(stream, b->weight, (uint64_t)dim_b * in_d);
	if ( D41MxSmallReady(mx, a, da, rows, in_d, dim_a) != 0u && D41MxSmallReady(mx, b, db, rows, in_d, dim_b) != 0u )
	{
		if ( rows <= 16u || row_inv != 0u )
		{
			D41MxBatchDesc desc; memset(&desc, 0, sizeof(desc));
			D41MxBatchSet(&desc, 0u, mx, a, da, in_d, dim_a, dim_a, 0u);
			D41MxBatchSet(&desc, 1u, mx, b, db, in_d, dim_b, dim_b, 0u);
			desc.skip_seq = s_seq; desc.skip_len = s_ctx; desc.skip_bound = s_pos; desc.skip_max = s_max; desc.skip_grp = 1u;
			return D41LaunchMxBatch(desc, 2u, rows, stream);
		}
		if ( ((rows + 31u) / 32u) * (((dim_a + 127u) / 128u) + ((dim_b + 127u) / 128u)) < sms )
			return D41LaunchMxSmallC(0u, (rows > 16u && ((rows + 31u) / 32u) * (((dim_a + 63u) / 64u) + ((dim_b + 63u) / 64u)) >= sms) ? 1u : 0u,
				mx, a, da, dim_a, b, db, dim_b, rows, in_d, 0u, 0u, s_seq, s_ctx, s_pos, s_max, stream);
	}
	const int32_t st = D41LinearMx(a, mx, da, rows, in_d, dim_a, sms, stream);
	return st != LM_LAUNCH_OK ? st : D41LinearMxEx(b, mx, db, rows, in_d, dim_b, sms, stream, 0u, 0u, s_seq, s_ctx, s_pos, s_max, 0u);
}
static inline int32_t D41LinearPairMx(const D41Fp8Linear *a, const D41Fp8Linear *b, const D41Mx *mx, uint16_t *da, uint16_t *db, uint32_t rows, uint32_t in_d, uint32_t dim_a, uint32_t dim_b, uint32_t sms, SparkGpuStream stream)
{ return D41LinearPairMxEx(a, b, mx, da, db, rows, in_d, dim_a, dim_b, sms, stream, 0, 0, 0, 0u, 0u); }
static int32_t D41LinearPairEx(const D41Fp8Linear *a, const D41Fp8Linear *b, const uint16_t *src, uint16_t *da, uint16_t *db, uint32_t rows, uint32_t in_d,
	uint32_t dim_a, uint32_t dim_b, uint32_t sms, uint32_t row_inv, const D41Mx *mx, SparkGpuStream stream, const uint32_t *s_seq, const uint32_t *s_ctx, const uint32_t *s_pos, uint32_t s_max)
{
	if ( D41MxReady(mx, rows, in_d, row_inv) != 0u )
	{
		const int32_t st = D41MxQuantize(src, mx->codes, mx->scales, (uint64_t)rows * in_d, stream);
		return st != LM_LAUNCH_OK ? st : D41LinearPairMxEx(a, b, mx, da, db, rows, in_d, dim_a, dim_b, sms, stream, s_seq, s_ctx, s_pos, s_max, row_inv);
	}
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_inv != 0u )
	{
		const LmSkinnyDenseTarget targets[2] = { D41Target(a, da, in_d, dim_a), D41Target(b, db, in_d, dim_b) };
		const int32_t st = LmSkinnyDenseMultiC(LM_FMT_MXFP8, targets, 2u, src, rows, in_d, stream, row_inv, 0u, s_max != 0u ? 1u : LM_SKINNY_MULTI_MAX, s_seq, s_ctx, s_pos, s_max);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		LM_LAUNCH_REFUSE("dsv41 fp8 pair: the fused launch refused %u rows of %u + %u outputs over %u inputs; waves of up to %u rows and row-invariant waves run on it, so both weights need 16-byte alignment, an input that is a multiple of 32 and a ue8m0 scale for every 32-wide block\n", rows, dim_a, dim_b, in_d, LM_SKINNY_ROWS_WIDE);
	}
	const int32_t st = D41Linear(a, src, da, rows, in_d, dim_a, sms, 0u, (const D41Mx *)0, stream);
	return st != LM_LAUNCH_OK ? st : D41Linear(b, src, db, rows, in_d, dim_b, sms, 0u, (const D41Mx *)0, stream);
}
static inline int32_t D41LinearPair(const D41Fp8Linear *a, const D41Fp8Linear *b, const uint16_t *src, uint16_t *da, uint16_t *db, uint32_t rows, uint32_t in_d, uint32_t dim_a, uint32_t dim_b, uint32_t sms, uint32_t row_inv, const D41Mx *mx, SparkGpuStream stream)
{ return D41LinearPairEx(a, b, src, da, db, rows, in_d, dim_a, dim_b, sms, row_inv, mx, stream, 0, 0, 0, 0u); }
static int32_t D41QdqLinear(const D41Fp8Linear *lin, uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t sms, uint32_t row_inv, const D41Mx *mx, SparkGpuStream stream)
{
	if ( D41MxReady(mx, rows, in_d, row_inv) == 0u ) (void)SparkDsv41FlashLaunchFp8Qdq(stream, src, (uint64_t)rows * in_d);
	return D41Linear(lin, src, dst, rows, in_d, out_d, sms, row_inv, mx, stream);
}
static SparkGpuError D41RmsNorm(const uint16_t *in, const uint16_t *w, uint16_t *out, uint32_t rows, uint32_t width, SparkGpuStream stream)
{ return NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, in, (const uint16_t *)0, w, (uint16_t *)0, out, width, width, D41_EPS); }
static uint32_t D41NormParts(uint32_t rows, uint32_t width) { return rows <= D41_NORM_SPLIT_ROWS ? width / D41_THREADS : 1u; }
static void D41QKvNormRopeQdq(const uint16_t *q_in, const uint16_t *q_w, uint16_t *q_qdq, uint8_t *mx_codes, uint8_t *mx_scales,
	const uint16_t *kv_in, const uint16_t *kv_w, const uint32_t *positions, const float *freq, uint16_t *kv_out, uint32_t rows, SparkGpuStream stream, const D41Float2 *rope_sc)
{
	const uint32_t qp = D41NormParts(rows, D41_QLORA);
	(void)D41QKvNormRopeQdqLaunchC(D41Grid2(rows, qp + 1u), (D41_QLORA + 8u) * sizeof(float), stream, q_in, q_w, q_qdq, mx_codes, mx_scales, D41_QLORA, qp, kv_in, kv_w, positions, freq, kv_out, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, D41_EPS, rope_sc);
}
static void D41CollapseNormQdq(const uint16_t *streams, const float *pre, const uint16_t *w, uint16_t *out, uint16_t *q, uint32_t rows, SparkGpuStream stream, uint8_t *mc, uint8_t *ms)
{
	D41_STATIC_ASSERT(D41_HIDDEN % D41_THREADS == 0u, "the hidden row splits evenly over the norm block");
	(void)D41RmsNormQdqLaunchC(D41Grid2(rows, D41NormParts(rows, D41_HIDDEN)), (D41_HIDDEN + 8u) * sizeof(float), stream, (const uint16_t *)0, streams, pre, w, out, q, D41_HIDDEN, D41_EPS, mc, ms);
}
static void D41Rope(uint16_t *data, uint32_t rows, uint32_t heads, uint32_t stride, uint32_t off, const uint32_t *pos, int32_t shift, const float *freq, uint32_t inv, const uint32_t *valid, SparkGpuStream stream, const D41Float2 *sc)
{ (void)D41RopeRowsLaunchC(D41Grid2(rows, heads), stream, data, heads, stride, off, pos, shift, freq, inv, valid, sc); }
static const float *D41CollapsePre(const D41ModelState *s, uint32_t i, D41Part p) { return p == D41_FFN_PART ? s->pre_attn : i == 0u ? s->pre_init : s->pre_head; }
static int32_t D41LaunchQaKva(D41ModelState *s, const D41Layer *l, const uint16_t *src, uint32_t rows, uint32_t sms, uint32_t in_mx, SparkGpuStream stream)
{
	return in_mx != 0u ? D41LinearPairMxEx(&l->q_a, &l->kv_a, &s->mx, s->q_latent, s->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, stream, 0, 0, 0, 0u, s->row_invariant) :
		D41LinearPair(&l->q_a, &l->kv_a, src, s->q_latent, s->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, s->row_invariant, &s->mx, stream);
}
static int32_t D41LaunchQbIdx(D41ModelState *s, const D41Fp8Linear *qb, const D41Fp8Linear *iqb, uint32_t rows, uint32_t width, uint32_t indexed,
	uint32_t q_mx, uint32_t sms, const uint32_t *s_seq, const uint32_t *s_len, const uint32_t *s_bnd, uint32_t s_max, SparkGpuStream stream)
{
	const uint32_t iw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	if ( q_mx != 0u )
		return indexed != 0u ? D41LinearPairMxEx(qb, iqb, &s->mx, s->q_local, s->idx_pack_local, rows, D41_QLORA, width, iw, sms, stream, s_seq, s_len, s_bnd, s_max, s->row_invariant) :
			D41LinearMxEx(qb, &s->mx, s->q_local, rows, D41_QLORA, width, sms, stream, 0u, 0u, 0, 0, 0, 0u, s->row_invariant);
	return indexed != 0u ? D41LinearPairEx(qb, iqb, s->qrq, s->q_local, s->idx_pack_local, rows, D41_QLORA, width, iw, sms, s->row_invariant, &s->mx, stream, s_seq, s_len, s_bnd, s_max) :
		D41Linear(qb, s->qrq, s->q_local, rows, D41_QLORA, width, sms, s->row_invariant, &s->mx, stream);
}
static void D41RingStore(const D41ModelState *s, const SparkStageRunnerStep *step, const uint16_t *src, uint16_t *ring, uint32_t kv_tp, uint32_t kv_rank, uint32_t commit, const uint32_t *kept, const uint32_t *path, SparkGpuStream stream)
{
	(void)D41WindowRingStoreLaunchC(D41Grid1(step->rows), stream, src, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin,
		step->recurrent_index, s->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, kv_tp, kv_rank, step->rows, commit, kept, path);
}

static SparkStatus D41HcMixes(D41ModelState *s, const uint16_t *streams, const float *fn, const float *base, const float *scale, float *pre, float *post, float *comb, uint32_t rows, SparkGpuStream stream)
{
	if ( LmHcSinkhornMixes4C(streams, fn, scale, base, s->mixes, pre, post, comb, rows, D41_HIDDEN, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static void D41EngramFetch(void *arg)
{
	const D41EngramCall *c = (const D41EngramCall *)arg;
	D41ModelState *s = c->state;
	if ( SparkRowFileFetch(s->engram_file[c->which], s->engram_ids_host, (uint64_t)c->rows * D41_ENGRAM_COLUMNS, (int64_t)s->engram[c->which].first_row, s->engram_rows_host, D41_ENGRAM_HEAD_DIM) != SPARK_STATUS_OK ) s->engram_failed = 1u;
}
static void *D41EngramAheadWork(void *arg)
{
	D41ModelState *s = (D41ModelState *)arg;
	D41EngramAhead *a = &s->engram_ahead;
	pthread_mutex_lock(&a->lock);
	for ( ;; )
	{
		while ( a->stop == 0u && a->pending == 0u ) pthread_cond_wait(&a->wake, &a->lock);
		if ( a->stop != 0u ) break;
		const uint32_t w = (a->pending & 1u) != 0u ? 0u : 1u, rows = a->rows;
		a->pending &= ~(1u << w); a->busy = 1u; pthread_mutex_unlock(&a->lock);
		const SparkStatus st = SparkRowFileFetch(s->engram_file[w], s->engram_ahead_ids_host[w], (uint64_t)rows * D41_ENGRAM_COLUMNS, (int64_t)s->engram[w].first_row, s->engram_ahead_rows_host[w], D41_ENGRAM_HEAD_DIM);
		pthread_mutex_lock(&a->lock); a->busy = 0u; a->finished |= 1u << w; if ( st != SPARK_STATUS_OK ) a->failed |= 1u << w; pthread_cond_broadcast(&a->done);
	}
	pthread_mutex_unlock(&a->lock);
	return 0;
}
static void D41EngramAheadStart(void *arg)
{
	const D41EngramCall *c = (const D41EngramCall *)arg; D41EngramAhead *a = &c->state->engram_ahead;
	pthread_mutex_lock(&a->lock); while ( a->busy != 0u ) pthread_cond_wait(&a->done, &a->lock);
	a->rows = c->rows; a->pending = 3u; a->finished = 0u; a->failed = 0u;
	pthread_cond_signal(&a->wake); pthread_mutex_unlock(&a->lock);
}
static void D41EngramAheadJoin(void *arg)
{
	const D41EngramCall *c = (const D41EngramCall *)arg; D41EngramAhead *a = &c->state->engram_ahead;
	pthread_mutex_lock(&a->lock); while ( (a->finished & (1u << c->which)) == 0u ) pthread_cond_wait(&a->done, &a->lock);
	if ( (a->failed & (1u << c->which)) != 0u ) c->state->engram_failed = 1u;
	pthread_mutex_unlock(&a->lock);
}
static const uint32_t *D41ForkPositions(const D41ModelState *s, const SparkStageRunnerStep *step, uint32_t r) { return step->tree != 0u ? (r == 2u ? s->fork_ratio2 : step->fork_positions) : (const uint32_t *)0; }
static const uint32_t *D41SlotOffsets(const D41ModelState *s, const SparkStageRunnerStep *step, uint32_t r) { return step->tree != 0u ? (r == 2u ? s->offset_ratio2 : step->slot_offsets) : (const uint32_t *)0; }
static void D41EngramHash(D41ModelState *s, uint32_t w, const SparkStageRunnerStep *step, int64_t *ids, SparkGpuStream stream)
{
	const D41Engram *e = &s->engram[w];
	const int32_t *hist = (const int32_t *)(s->recurrent + s->ring_bytes + s->compressor_bytes);
	const uint32_t stride = (uint32_t)(s->recurrent_bytes / sizeof(int32_t));
	if ( step->tree != 0u ) (void)D41TreeNgramHashLaunchC(D41Grid1((step->rows + 63u) / 64u), stream, step->token_ids, s->token_map, step->positions, step->parent_rows, step->recurrent_index, hist, stride, e->multipliers, e->primes, e->offsets, ids, step->rows, D41_ENGRAM_ORDERS, D41_ENGRAM_HEADS, s->engram_pad);
	else (void)D41NgramHashLaunchC(D41Grid1((step->rows + 63u) / 64u), stream, step->token_ids, s->token_map, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, hist, stride, e->multipliers, e->primes, e->offsets, ids, step->rows, D41_ENGRAM_ORDERS, D41_ENGRAM_HEADS, s->engram_pad, -1, 0u);
}
static D41EngramCall *D41EngramCallOf(D41ModelState *s, uint32_t w, uint32_t rows)
{ D41EngramCall *c = &s->engram_calls[(uint64_t)w * (s->base.max_rows + 1u) + rows]; c->state = s; c->which = w; c->rows = rows; return c; }
static SparkStatus D41EngramAheadBegin(D41ModelState *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	s->engram_ahead_step = 0u;
	if ( s->engram_ahead.started == 0u || step->rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS ) return SPARK_STATUS_OK;
	for ( uint32_t w = 0u; w < 2u; ++w ) D41EngramHash(s, w, step, s->engram_ahead_ids[w], stream);
	if ( SparkGpuLaunchHostFunc(stream, D41EngramAheadStart, D41EngramCallOf(s, 0u, step->rows)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->engram_ahead_step = step->rows;
	return D41Launched();
}
static void D41NgramHistory(D41ModelState *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	(void)D41NgramHistoryLaunchC(D41Grid1((step->sequences + 63u) / 64u), stream, step->token_ids, s->token_map, step->sequence_row_begin, step->sequence_row_indices,
		step->recurrent_index, (int32_t *)(s->recurrent + s->ring_bytes + s->compressor_bytes), (uint32_t)(s->recurrent_bytes / sizeof(int32_t)), step->sequences, D41_ENGRAM_ORDERS, step->commit, (const uint32_t *)0);
}
static SparkStatus D41EngramPlanExchange(D41ModelState *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	uint32_t *ch = s->exchange_counts_host + D41_TP * D41_TP;
	const size_t cb = 2u * D41_TP * D41_TP * sizeof(uint32_t);
	for ( uint32_t w = 0u; w < 2u; ++w )
		(void)D41EngramSlotsLaunchC(D41_TP, D41Grid1(D41_TP), stream, w == 0u ? s->engram_ids : s->engram_ids_next, step->rows, s->own_rows, D41_ENGRAM_COLUMNS, s->engram[w].part, s->engram[w].table_rows, s->engram_slot + (uint64_t)w * s->base.max_rows * D41_ENGRAM_COLUMNS, s->engram_counts + w * D41_TP * D41_TP);
	if ( D41Launched() != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( step->rows <= 128u ) { s->engram_capacity[0] = s->engram_capacity[1] = s->own_rows * D41_ENGRAM_COLUMNS; return SPARK_STATUS_OK; }
	if ( SparkGpuMemcpyAsync(ch, s->engram_counts, cb, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for ( uint32_t w = 0u; w < 2u; ++w )
	{
		uint32_t cap = 0u;
		for ( uint32_t i = 0u; i < D41_TP * D41_TP; ++i ) if ( ch[w * D41_TP * D41_TP + i] > cap ) cap = ch[w * D41_TP * D41_TP + i];
		cap = cap != 0u ? (cap + 7u) / 8u * 8u : 8u;
		if ( cap > s->own_rows * D41_ENGRAM_COLUMNS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s->engram_capacity[w] = cap;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus D41EngramFinishOwn(D41ModelState *s, const D41Engram *e, uint32_t own, uint32_t sms, SparkGpuStream stream)
{
	if ( D41QdqLinear(&e->wkv_whole, s->engram_kv_local, s->engram_kv, own, D41_ENGRAM_EMBED, D41_ENGRAM_KV_ROWS, sms, s->row_invariant, &s->mx, stream) != LM_LAUNCH_OK ||
		SparkDsv41FlashLaunchEngramGate(stream, s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN, s->engram_kv, e->q_weight, e->k_weight, own, D41K_HC, D41_HIDDEN, D41_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41EngramExchange(D41ModelState *s, uint32_t w, const int64_t *ids, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const D41Engram *e = &s->engram[w];
	const uint32_t own = s->own_rows, cap = s->engram_capacity[w];
	const uint32_t *slot = s->engram_slot + (uint64_t)w * s->base.max_rows * D41_ENGRAM_COLUMNS;
	(void)D41EngramPackLaunchC(D41Grid1(step->rows), stream, ids, slot, e->payload, e->scale, own, D41_ENGRAM_COLUMNS, e->first_row, e->local_rows, cap, s->engram_send);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_TO_ALL, cap, D41K_ENGRAM_RECORD_BYTES / 2u, s->engram_send, s->engram_received);
	if ( st != SPARK_STATUS_OK ) return st;
	(void)D41EngramUnpackLaunchC(D41Grid2(own, D41_ENGRAM_COLUMNS), stream, ids, slot, s->engram_received, step->rows, s->own_first, D41_ENGRAM_COLUMNS, e->part, e->table_rows, cap, s->engram_kv_local);
	return D41EngramFinishOwn(s, e, own, step->multiprocessors, stream);
}
static SparkStatus D41EngramApply(D41ModelState *s, uint32_t w, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, split = rows <= D41_ENGRAM_SPLIT_ROWS ? 1u : 0u, ahead = s->engram_ahead_step == rows ? 1u : 0u;
	const uint32_t ar_rows = split != 0u ? 2u * rows : (rows * D41_ENGRAM_EMBED + D41_HIDDEN - 1u) / D41_HIDDEN, ar_width = split != 0u ? D41_ENGRAM_HALF : D41_HIDDEN;
	const uint32_t own = D41_WHOLE && split == 0u && s->row_invariant == 0u ? s->own_rows : 0u;
	const D41Engram *e = &s->engram[w];
	const int64_t *ids = !D41_ENGRAM_DISK && w != 0u ? s->engram_ids_next : s->engram_ids;
	const uint64_t eb = (own != 0u ? (uint64_t)own * D41_TP * D41_ENGRAM_EMBED : (uint64_t)ar_rows * ar_width) * sizeof(uint16_t);
	if ( ahead == 0u && (D41_ENGRAM_DISK || w == 0u) ) D41EngramHash(s, w, step, s->engram_ids, stream);
	if ( !D41_ENGRAM_DISK && w == 0u )
	{
		D41EngramHash(s, 1u, step, s->engram_ids_next, stream);
		D41NgramHistory(s, step, stream);
		if ( own != 0u && D41EngramPlanExchange(s, step, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !D41_ENGRAM_DISK && own != 0u ) return D41EngramExchange(s, w, ids, step, stream);
	(void)SparkGpuMemsetAsync(s->engram_embed, 0, eb, stream);
	if ( ahead != 0u )
	{
		if ( SparkGpuLaunchHostFunc(stream, D41EngramAheadJoin, D41EngramCallOf(s, w, rows)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41NgramGatherFetchedE8m0LaunchC(D41Grid2(rows, D41_ENGRAM_COLUMNS), stream, s->engram_ahead_ids[w], s->engram_ahead_rows[w], e->scale, s->engram_embed, e->first_row, e->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	}
	else if ( D41_ENGRAM_DISK )
	{
		if ( SparkGpuLaunchHostFunc(stream, D41EngramFetch, D41EngramCallOf(s, w, rows)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41NgramGatherFetchedE8m0LaunchC(D41Grid2(rows, D41_ENGRAM_COLUMNS), stream, s->engram_ids, s->engram_rows, e->scale, s->engram_embed, e->first_row, e->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	}
	else (void)D41NgramGatherE8m0LaunchC(D41Grid2(rows, D41_ENGRAM_COLUMNS), stream, ids, e->payload, e->scale, s->engram_embed, e->first_row, e->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK && own != 0u )
	{
		st = D41Round(s, stream, REDUCE_SCATTER_SUM_BF16, 2u * own * D41_TP, D41_ENGRAM_HALF, s->engram_embed, s->engram_kv_local);
		return st != SPARK_STATUS_OK ? st : D41EngramFinishOwn(s, e, own, step->multiprocessors, stream);
	}
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_REDUCE_SUM_BF16, ar_rows, ar_width, s->engram_embed, s->engram_embed);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( D41QdqLinear(&e->wkv, s->engram_embed, s->engram_kv_local, rows, D41_ENGRAM_EMBED, D41_ENGRAM_KV_LOCAL, step->multiprocessors, s->row_invariant, &s->mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = D41Round(s, stream, ALL_GATHER, rows * D41_ENGRAM_KV_PARTS, D41_ENGRAM_KV_LOCAL / D41_ENGRAM_KV_PARTS, s->engram_kv_local, s->engram_kv_gathered);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_ENGRAM_KV_ROWS / 8u), rows, 1u, 0u, 1u, stream, s->engram_kv_gathered, s->engram_kv, rows, D41_ENGRAM_KV_LOCAL, D41_TP, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41PadZeroBf16(s->engram_kv + (uint64_t)rows * D41_ENGRAM_KV_ROWS, s->own_pad, D41_ENGRAM_KV_ROWS, stream);
	if ( SparkDsv41FlashLaunchEngramGate(stream, s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN, s->engram_kv + (uint64_t)s->own_first * D41_ENGRAM_KV_ROWS, e->q_weight, e->k_weight, s->own_rows != 0u ? s->own_rows : rows, D41K_HC, D41_HIDDEN, D41_EPS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41Compress(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, ratio = D41Ratio(index), cache = D41CacheIndex(index), sms = step->multiprocessors;
	float *cs = (float *)(s->recurrent + s->ring_bytes) + (uint64_t)cache * 2u * D41_HEAD_DIM;
	const uint32_t s_stride = (uint32_t)(s->recurrent_bytes / sizeof(float));
	if ( ratio > 1u && step->commit == 0u && (rows > D41_VERIFY_ROWS || cache >= D41_PAIR_CACHES) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	float *const c_kv = (ratio > 1u && step->commit == 0u) ? (s->verify_c_kv + (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM) : s->c_kv;
	float *const c_score = (ratio > 1u && step->commit == 0u) ? (s->verify_c_score + (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM) : s->c_score;
	if ( D41_ROWS && s->own_rows != 0u && s->x_complete == 0u )
	{
		const uint32_t own = s->own_rows;
		float *okv = s->own_c, *osc = s->own_c + (uint64_t)own * D41_HEAD_DIM;
		if ( D41Project(l->c_wkv, s->own_x, 0, okv, own, D41_HIDDEN, D41_HEAD_DIM, sms, s->row_invariant, stream) != LM_LAUNCH_OK ||
			(ratio > 1u && D41Project(l->c_wgate, s->own_x, 0, osc, own, D41_HIDDEN, D41_HEAD_DIM, sms, s->row_invariant, stream) != LM_LAUNCH_OK) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		SparkStatus st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, own, 2u * D41_HEAD_DIM, okv, c_kv);
		if ( st == SPARK_STATUS_OK && ratio > 1u ) st = D41Round(s, stream, ALL_GATHER, own, 2u * D41_HEAD_DIM, osc, c_score);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	else if ( ratio > 1u && (rows <= LM_SKINNY_ROWS_WIDE || s->row_invariant != 0u) )
	{
		LmSkinnyDenseTarget t[2]; memset(t, 0, sizeof(t));
		t[0].weight = (const uint8_t *)l->c_wkv; t[0].output_f32 = c_kv; t[0].output_dimension = D41_HEAD_DIM; t[0].scale = LmScaleTensorNone();
		t[1].weight = (const uint8_t *)l->c_wgate; t[1].output_f32 = c_score; t[1].output_dimension = D41_HEAD_DIM; t[1].scale = LmScaleTensorNone();
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, s->x, rows, D41_HIDDEN, stream, s->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( D41Project(l->c_wkv, s->x, 0, c_kv, rows, D41_HIDDEN, D41_HEAD_DIM, sms, s->row_invariant, stream) != LM_LAUNCH_OK ||
		(ratio > 1u && D41Project(l->c_wgate, s->x, 0, c_score, rows, D41_HIDDEN, D41_HEAD_DIM, sms, s->row_invariant, stream) != LM_LAUNCH_OK) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t save_inline = ratio > 1u && step->commit != 0u && step->tree == 0u && rows == 1u ? 1u : 0u;
	(void)D41CompressorRowsLaunchC(D41Grid1(rows), stream, c_kv, c_score, s->c_latent, s->emit_row, cs, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, ratio, s_stride, D41_HEAD_DIM, step->tree != 0u ? step->slots : (const uint32_t *)0, step->tree != 0u ? step->parent_rows : (const uint32_t *)0, l->c_norm, D41_EPS, save_inline);
	if ( ratio > 1u && step->commit != 0u && save_inline == 0u )
		(void)D41CompressorSaveLaunchC(D41Grid1(rows), stream, c_kv, c_score, cs, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->recurrent_index, rows, ratio, s_stride, D41_HEAD_DIM, step->commit, (const uint32_t *)0, (const uint32_t *)0);
	if ( D41Project(l->idx_wk, s->c_latent, s->idx_key, 0, rows, D41_HEAD_DIM, D41_INDEX_DIM, sms, s->row_invariant, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41CompressFinishStoreLaunchC(cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS, D41_SLOT_BYTES, D41Grid1(rows), stream, s->latent_views[cache], s->c_latent, s->idx_key, l->idx_kn, step->positions, 1 - (int32_t)ratio, s->compress_frequency, s->emit_row, step->sequence_of_row, D41_INDEX_DIM, D41_EPS);
	return D41Launched();
}
static SparkStatus D41CandidateBlocks(D41ModelState *s, const SparkStageRunnerStep *step, const uint32_t *bound, const uint32_t *length, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, keep = s->local_block_keep;
	const SparkKvShard blocks = { D41_TP, s->shard.rank, 1u };
	if ( SparkDsv41FlashLaunchShardBlockMax(stream, s->local_scores, s->step_score_stride, s->shard, step->sequence_of_row, length, bound, s->block_scores, s->local_block_stride, rows) != SPARK_GPU_SUCCESS ||
		LmTopkExactLaunchC(s->block_scores, rows, s->local_block_stride, keep, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries, s->block_local_selected, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
		LmIndexShardCandidatePackLaunchC(blocks, s->block_scores, s->local_block_stride, s->block_local_selected, keep, rows, s->block_candidates, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t first = 0u; first < rows; first += D41_SELECTION_CHUNK )
	{
		const uint32_t count = rows - first < D41_SELECTION_CHUNK ? rows - first : D41_SELECTION_CHUNK;
		const SparkStatus st = D41Round(s, stream, ALL_GATHER, count * s->block_round_parts, keep * (uint32_t)(sizeof(D41U32x2) / sizeof(uint16_t)) / s->block_round_parts, s->block_candidates + (uint64_t)first * keep, s->block_gathered);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( LmIndexShardCandidateTopkLaunchC(D41_CANDIDATE_BLOCKS, s->block_gathered, (uint64_t)count * keep, D41_TP, keep, count, s->global_block_stride, s->global_block_keep, 0u, s->block_selected, stream) != SPARK_GPU_SUCCESS ||
			SparkDsv41FlashLaunchShardBlockMask(stream, s->global_block_stride, s->block_selected, s->global_block_keep, blocks, s->block_mask + (uint64_t)first * s->local_block_stride, s->local_block_stride, count) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41Launched();
}
static SparkStatus D41IndexQuerySkip(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, uint16_t *packed, SparkGpuStream stream, const uint32_t *s_len, const uint32_t *s_bnd, uint32_t s_max)
{
	const uint32_t rows = step->rows, lw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const uint32_t *s_seq = s_max != 0u ? step->sequence_of_row : (const uint32_t *)0;
	if ( s->candidate_blocks != 0u && index >= D41_CANDIDATE_SOURCE && D41Ratio(index) != 1u ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( D41ProjectSkip(l->idx_wp, s->x, s->idx_w_full, 0, rows, D41_HIDDEN, D41_LOCAL_INDEX_HEADS, step->multiprocessors, s->row_invariant, stream, s_seq, s_len, s_bnd, s_max) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41IndexQueryPrepLaunchC(D41Grid2(rows, D41_LOCAL_INDEX_HEADS), stream, s->idx_pack_local, s->idx_w_full, step->positions, s->compress_frequency, D41_LOCAL_INDEX_HEADS, D41_INDEX_DIM, (float)(1.0 / sqrt((double)D41_INDEX_DIM) / sqrt((double)D41_INDEX_HEADS)), s_seq, s_len, s_bnd, s_max, s->rope_sc_compress);
	if ( packed != 0 ) (void)D41IndexPackLaunchC(D41Grid1(rows), stream, s->idx_pack_local, s->idx_w_full, packed, lw, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	return D41Launched();
}
static uint32_t D41IndexScoreFastC(uint32_t ps, uint32_t sb, uint32_t round_bf16, D41ModelState *s, uint32_t cache, const SparkStageRunnerStep *step,
	const uint16_t *q, const uint16_t *w, const uint32_t *seqs, const uint32_t *len, const uint32_t *bnd, const uint8_t *mask, uint32_t count, uint32_t stride, uint32_t pack_k, SparkGpuStream stream, uint32_t dense_limit)
{
	const uint64_t act_b = (D41_WHOLE ? (uint64_t)D41_TP * s->base.max_rows * D41_MOE_ROW_ELEMENTS : (uint64_t)s->base.max_rows * D41_TOPK * D41_MOE_INTER) * sizeof(uint16_t);
	const uint64_t k_cb = (uint64_t)stride * 64u, k_b = (k_cb + (uint64_t)stride * 4u + 127u) & ~127ull;
	const uint64_t q_cb = (uint64_t)count * D41_INDEX_HEADS * 64u, q_b = (q_cb + (uint64_t)count * D41_INDEX_HEADS * 4u + 127u) & ~127ull;
	if ( step->sequences != 1u || step->tree != 0u || count < 8u || (stride & 7u) != 0u || !LmKvViewIsConfigured(s->index_views[cache].pages) || k_b + q_b > act_b ) return 0u;
	uint8_t *sc = (uint8_t *)(D41_WHOLE ? s->moe_send : s->expert_act);
	uint32_t *kc = (uint32_t *)sc, *ks = (uint32_t *)(sc + k_cb), *qc = (uint32_t *)(sc + k_b);
	uint8_t *qs = sc + k_b + q_cb;
	if ( pack_k != 0u ) (void)D41PackIndexKeysMxfp4LaunchC(ps, sb, D41Grid1((uint32_t)(((uint64_t)stride * 16u + 255u) / 256u)), stream, s->index_views[cache], seqs, len, stride, kc, ks);
	const uint64_t qo = (uint64_t)count * D41_INDEX_HEADS * (D41_INDEX_DIM / 8u);
	(void)D41PackIndexQueriesMxfp4LaunchC(D41Grid1((uint32_t)((qo + 255u) / 256u)), stream, q, qc, qs, qo);
	(void)D41IndexScoreMxfp4LaunchC(round_bf16, D41Grid2((stride + 255u) / 256u, (count + 7u) / 8u), stream, qc, (const uint32_t *)qs, w, kc, ks, s->index_views[cache].shard, seqs, len, bnd, mask, s->local_block_stride, count, stride, s->local_scores, dense_limit);
	return mask != 0 ? 2u : 1u;
}
static SparkStatus D41SelectC(uint32_t ps, uint32_t sb, D41ModelState *s, uint32_t index, const SparkStageRunnerStep *step, const uint32_t *bnd, const uint32_t *len, const uint16_t *packed, uint64_t r_stride, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index), lw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const uint8_t *am = s->step_blocks != 0u && index > D41_CANDIDATE_SOURCE ? s->block_mask : (const uint8_t *)0;
	(void)D41IndexUnpackLaunchC(D41Grid2(rows, D41_TP), stream, packed, r_stride, s->idx_query, s->idx_w_full, lw, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	const uint32_t fast = D41IndexScoreFastC(ps, sb, 1u, s, cache, step, s->idx_query, s->idx_w_full, step->sequence_of_row, len, bnd, am, rows, s->step_score_stride, 1u, stream, 0u);
	if ( fast == 0u && LmWeightedSparseScoreLaunchC(ps, sb, D41_INDEX_HEADS, D41_INDEX_DIM, 1u, 0u, (const uint8_t *)0, s->index_views[cache], s->idx_query, s->idx_w_full, step->sequence_of_row, len, bnd, rows, s->step_score_stride, 1.0f, s->local_scores, stream, D41ForkPositions(s, step, D41Ratio(index)), D41SlotOffsets(s, step, D41Ratio(index)), 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->step_blocks != 0u && index == D41_CANDIDATE_SOURCE ) { const SparkStatus st = D41CandidateBlocks(s, step, bnd, len, stream); if ( st != SPARK_STATUS_OK ) return st; }
	else if ( am != 0 && fast < 2u && SparkDsv41FlashLaunchShardBlockApply(stream, s->local_scores, s->step_score_stride, D41_GRAIN, s->block_mask, s->local_block_stride, rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmTopkExactLaunchC(s->local_scores, rows, s->step_score_stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries, s->local_selected, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
		LmIndexShardCandidatePackLaunchC(s->index_views[cache].shard, s->local_scores, s->step_score_stride, s->local_selected, D41_INDEX_TOPK, rows, s->candidates, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = D41Round(s, stream, ALL_GATHER, rows, D41_INDEX_TOPK * (uint32_t)(sizeof(D41U32x2) / sizeof(uint16_t)), s->candidates, s->candidates_gathered);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( LmIndexShardCandidateTopkLaunchC(D41_INDEX_TOPK, s->candidates_gathered, (uint64_t)rows * D41_INDEX_TOPK, D41_TP, D41_INDEX_TOPK, rows, s->global_score_stride, D41_INDEX_TOPK, 1u, s->selected, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41SelectWholeC(uint32_t ps, uint32_t sb, D41ModelState *s, uint32_t index, const SparkStageRunnerStep *step, const uint32_t *bnd, const uint32_t *len, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index), keep = s->local_block_keep, lw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const uint32_t stride = D41Ratio(index) == 2u ? s->step_ratio2_stride : s->step_score_stride;
	const uint32_t own = s->own_rows, begin = s->own_first, end = own != 0u && begin + own < rows ? begin + own : rows;
	const uint32_t unpacked = D41_ROWS && own != 0u ? own : rows, ufirst = D41_ROWS && own != 0u ? begin : 0u;
	if ( !D41_ROWS ) (void)D41IndexUnpackLaunchC(D41Grid2(unpacked, D41_TP), stream, s->q_gathered, (uint64_t)unpacked * D41_INDEX_PACK, s->idx_query + (uint64_t)ufirst * D41_INDEX_HEADS * D41_INDEX_DIM, s->idx_w_full + (uint64_t)ufirst * D41_INDEX_HEADS, lw, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	const uint64_t fits = (uint64_t)s->select_rows * s->local_score_stride / stride;
	const uint32_t chunk = D41Ratio(index) != 2u ? s->select_rows : fits < (uint64_t)s->base.max_rows ? (uint32_t)fits : s->base.max_rows;
	const uint32_t *forks = D41ForkPositions(s, step, D41Ratio(index)), *offsets = D41SlotOffsets(s, step, D41Ratio(index));
	const uint32_t dl = s->dump == 0 ? D41_INDEX_TOPK : 0u;
	for ( uint32_t first = begin; first < end; first += chunk )
	{
		const uint32_t count = end - first < chunk ? end - first : chunk, qoff = D41_ROWS && own != 0u ? first - begin : first;
		const uint16_t *rq = (D41_ROWS ? s->idx_pack_local : s->idx_query) + (uint64_t)qoff * D41_INDEX_HEADS * D41_INDEX_DIM, *rw = s->idx_w_full + (uint64_t)qoff * D41_INDEX_HEADS;
		const uint32_t *seqs = step->sequence_of_row + first, *bs = bnd + first;
		uint32_t *chosen = s->local_selected + (uint64_t)first * D41_INDEX_TOPK;
		uint32_t *sel = (own != 0u ? s->own_selected + (uint64_t)(first - begin) * D41_INDEX_TOPK : s->selected + (uint64_t)first * D41_INDEX_TOPK);
		D41U32x2 *cand = s->candidates + (uint64_t)first * D41_INDEX_TOPK;
		const uint8_t *am = s->step_blocks != 0u && index > D41_CANDIDATE_SOURCE ? s->block_mask + (uint64_t)first * s->local_block_stride : (const uint8_t *)0;
		if ( D41IndexScoreFastC(ps, sb, 0u, s, cache, step, rq, rw, seqs, len, bs, am, count, stride, first == begin ? 1u : 0u, stream, dl) == 0u &&
			D41IndexScoreDirectLaunchC(ps, sb, D41Grid2((stride + 255u) / 256u, count), stream, rq, rw, s->index_views[cache], seqs, len, bs, am, s->local_block_stride, count, stride, 1.0f, s->local_scores, forks != 0 ? forks + first : (const uint32_t *)0, offsets != 0 ? offsets + first : (const uint32_t *)0, dl) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( s->step_blocks != 0u && index == D41_CANDIDATE_SOURCE )
		{
			uint32_t *bc = s->block_local_selected + (uint64_t)first * keep;
			const uint32_t bd = s->dump == 0 ? D41_CANDIDATE_ROWS : 0u;
			const uint32_t *bseq = bd != 0u ? seqs : (const uint32_t *)0, *blen = bd != 0u ? len : (const uint32_t *)0, *bbnd = bd != 0u ? bs : (const uint32_t *)0;
			(void)D41WholeBlockMaxLaunchC(D41Grid2((s->local_block_stride + D41_THREADS - 1u) / D41_THREADS, count), stream, s->local_scores, stride, seqs, len, bs, s->block_scores, s->local_block_stride, D41_GRAIN, bd);
			if ( D41TopkExactLaunchC(s->block_scores, count, s->local_block_stride, keep, bc, stream, bseq, blen, bbnd, bd, D41_GRAIN, s->topk_values, s->topk_positions, s->topk_entries) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			(void)D41WholeBlockMaskLaunchC(D41Grid1(count), stream, s->block_scores, bc, keep, s->block_mask + (uint64_t)first * s->local_block_stride, s->local_block_stride, bseq, blen, bbnd, D41_GRAIN, bd);
		}
		if ( stride >= D41_INDEX_TOPK )
		{
			if ( D41TopkExactLaunchC(s->local_scores, count, stride, D41_INDEX_TOPK, sel, stream, dl != 0u ? seqs : (const uint32_t *)0, dl != 0u ? len : (const uint32_t *)0, dl != 0u ? bs : (const uint32_t *)0, dl, 1u, s->topk_values, s->topk_positions, s->topk_entries) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmTopkExactLaunchC(s->local_scores, count, stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries, chosen, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
			LmIndexShardCandidatePackLaunchC(s->index_views[cache].shard, s->local_scores, stride, chosen, D41_INDEX_TOPK, count, cand, stream) != SPARK_GPU_SUCCESS ||
			LmIndexShardCandidateTopkLaunchC(D41_INDEX_TOPK, cand, (uint64_t)count * D41_INDEX_TOPK, 1u, D41_INDEX_TOPK, count, s->global_score_stride, D41_INDEX_TOPK, 1u, sel, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !D41_ROWS && own != 0u && D41Launched() == SPARK_STATUS_OK )
		return D41Round(s, stream, ALL_GATHER, own, D41_INDEX_TOPK * (uint32_t)(sizeof(uint32_t) / sizeof(uint16_t)), s->own_selected, s->selected);
	return D41Launched();
}
static uint64_t D41DestinationStride(uint32_t rows, uint32_t h) { return (uint64_t)rows * h * D41K_RECORD; }
static uint32_t D41PairRecords(const D41ModelState *s, uint32_t rows) { return rows <= D41_PAIR_RECORD_CHOSEN_ROWS && 2u * rows <= s->base.max_rows ? 1u : 0u; }
static uint32_t D41LandingClass(uint32_t cache) { return cache < SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES ? 0u : 1u; }
static SparkStatus D41LandCacheC(uint32_t ps, uint32_t pb, uint32_t sb, D41ModelState *s, uint32_t cache, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t land = D41LandingClass(cache);
	uint8_t *send = (uint8_t *)s->q_gathered;
	(void)D41GatherPlanLaunch(stream, s->gather_plan, s->base.slots, step->sequence_of_row, land == 0u ? s->length_ratio2 : s->length_ratio1);
	if ( D41Launched() != SPARK_STATUS_OK ||
		LmKvShardGatherPackRangeLaunchC(s->latent_views[cache], s->gather_plan, s->gather_plan + s->base.slots, s->gather_plan + 2u * s->base.slots, 1u, 0u, s->landing_keys[land], s->landing_keys[land], send, ps, pb, sb, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Round(s, stream, ALL_GATHER, s->landing_rows[land], D41_HIDDEN, send, s->landing);
}
static SparkStatus D41LocalPartialsC(uint32_t ps, uint32_t pb, uint32_t sb, D41ModelState *s, uint32_t index, const SparkStageRunnerStep *step, const uint32_t *bnd, const uint32_t *len, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index), land = D41LandingClass(cache);
	const uint64_t stride = D41DestinationStride(rows, D41_LOCAL_HEADS);
	if ( LmLatentShardSplitLaunch(s->latent_views[cache].shard, s->selected, D41_INDEX_TOPK, bnd, s->split_selected, s->split_offsets, rows, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t src = 0u; src < D41_TP; ++src )
	{
		LmKvShardGatherView view; SparkKvShard shard = s->latent_views[cache].shard; shard.rank = src;
		if ( LmKvShardGatherViewInitC(&view, ps, 1u, s->latent_views[cache].pages, shard, s->landing + (uint64_t)src * s->landing_stride[land], s->gather_plan + s->base.slots, s->gather_plan + 2u * s->base.slots) != 0 ||
			LmKvShardGatherViewWindow(&view, 0u, s->landing_keys[land]) != 0 ||
			LmLatentShardAttendHeadsLaunchC(ps, pb, sb, D41_HEAD_DIM, 0u, LmKvShardGatherToAnyView(view), s->q_local, (uint64_t)rows * D41_LOCAL_HEADS * D41_HEAD_DIM, D41_LOCAL_HEADS, D41_LOCAL_HEADS, step->sequence_of_row, len, bnd, s->selected, D41_INDEX_TOPK, D41_INDEX_TOPK, 1.0f / sqrtf((float)D41_HEAD_DIM), s->records_received + (uint64_t)src * stride, stride, D41_LOCAL_HEADS, 1u, rows, stream, s->split_selected, s->split_offsets, 1u, 0, 0) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41Launched();
}
static SparkStatus D41PartialsC(uint32_t ps, uint32_t pb, uint32_t sb, D41ModelState *s, uint32_t index, const SparkStageRunnerStep *step, const uint32_t *bnd, const uint32_t *len, uint64_t q_stride, uint32_t r_heads, uint32_t r_copies, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index);
	if ( LmLatentShardAttendHeadsLaunchC(ps, pb, sb, D41_HEAD_DIM, 0u, LmKvShardToAnyView(s->latent_views[cache]), s->q_gathered, q_stride, D41_LOCAL_HEADS, D41_HEADS, step->sequence_of_row, len, bnd, s->selected, D41_INDEX_TOPK, D41_INDEX_TOPK, 1.0f / sqrtf((float)D41_HEAD_DIM), s->records_send, D41DestinationStride(rows, r_heads), r_heads, r_copies, rows, stream, (const uint32_t *)0, (const uint32_t *)0, 4u, D41ForkPositions(s, step, D41Ratio(index)), D41SlotOffsets(s, step, D41Ratio(index))) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41OwnerOutputWeights(D41ModelState *s, SparkGpuStream stream)
{
	const uint64_t sl = (uint64_t)D41_HIDDEN * D41_WO_A_ROWS, sls = (uint64_t)D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK);
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < D41_LAYERS && st == SPARK_STATUS_OK; ++i )
	{
		st = D41Round(s, stream, ALL_GATHER, D41_HIDDEN, D41_WO_A_ROWS / 2u, s->layers[i].o_b.weight, s->o_b_all + (uint64_t)i * D41_TP * sl);
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, D41_HIDDEN, D41_WO_A_ROWS / D41_FP8_BLOCK / 2u, s->layers[i].o_b.scale, s->o_b_all_scale + (uint64_t)i * D41_TP * sls);
	}
	if ( st == SPARK_STATUS_OK ) s->o_b_ready = 1u;
	return st;
}
static SparkStatus D41OutputToOwners(D41ModelState *s, uint32_t index, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t own = s->own_rows;
	const uint64_t blk = (uint64_t)own * D41_OWNER_OUTPUT_ELEMENTS * sizeof(uint16_t), cb = (uint64_t)own * D41_WO_A_ROWS;
	const uint64_t sl = (uint64_t)D41_HIDDEN * D41_WO_A_ROWS, sls = (uint64_t)D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK);
	uint8_t *send = (uint8_t *)s->moe_send;
	const uint8_t *recv = (const uint8_t *)s->moe_received;
	D41PadZeroBf16(s->wo_a_out + (uint64_t)rows * D41_WO_A_ROWS, s->own_pad, D41_WO_A_ROWS, stream);
	for ( uint32_t o = 0u; o < D41_TP; ++o )
		if ( D41MxQuantize(s->wo_a_out + (uint64_t)o * own * D41_WO_A_ROWS, send + o * blk, send + o * blk + cb, cb, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_TO_ALL, own, D41_OWNER_OUTPUT_ELEMENTS, s->moe_send, s->moe_received);
	if ( st != SPARK_STATUS_OK ) return st;
	for ( uint32_t src = 0u; src < D41_TP; ++src )
	{
		const uint64_t at = (uint64_t)index * D41_TP + src;
		if ( D41MxGemmDense(recv + src * blk, recv + src * blk + cb, s->o_b_all + at * sl, s->o_b_all_scale + at * sls, s->partial + (uint64_t)src * own * D41_HIDDEN, own, D41_WO_A_ROWS, D41_HIDDEN, 0u, 0u, sms, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	(void)D41SumGatheredLaunchC(D41Grid1(D41Blocks((uint64_t)own * D41_HIDDEN / 8u)), stream, s->partial, s->own_out, (uint64_t)own * D41_HIDDEN, D41_TP);
	s->owner_reduced = 1u;
	return D41Launched();
}
#define D41_SPREAD_HEADS (D41_HEADS / D41_TP)
#define D41_SPREAD (D41_ROWS && D41_HEADS % D41_TP == 0u && (D41_HEADS / D41_OGROUPS) % D41_SPREAD_HEADS == 0u && D41_WO_A_ROWS % D41_TP == 0u && D41_HIDDEN % D41_TP == 0u)
#define D41_SPREAD_ROWS D41_VERIFY_ROWS
D41_STATIC_ASSERT(!D41_SPREAD || (D41_SPREAD_ROWS <= D41_OWN_ROWS_MIN && D41_SPREAD_ROWS <= D41_VERIFY_ROWS && D41_SPREAD_ROWS * D41_SPREAD_HEADS <= D41_WHOLE_RECORD_ROWS * D41_LOCAL_HEADS && D41_SPREAD_HEADS * D41_HEAD_DIM <= D41_HIDDEN && D41_WO_A_ROWS / D41_TP <= D41_HIDDEN), "a spread step fits moe_gathered, records and verify buffers, and each spread slice fits one collective row");
static inline uint16_t *D41WindowDst(const D41ModelState *s, uint32_t index, const SparkStageRunnerStep *step)
{
	if ( step->commit != 0u ) return s->window_kv;
	if ( step->rows > D41_VERIFY_ROWS ) return (uint16_t *)0;
	return s->verify_window + (uint64_t)index * D41_VERIFY_ROWS * D41_HEAD_DIM;
}
static uint32_t D41SpreadRow(const D41ModelState *s, const SparkStageRunnerStep *step)
{ return D41_SPREAD && step->rows >= 1u && step->rows <= D41_SPREAD_ROWS && s->own_rows == 0u && s->dump == 0 ? 1u : 0u; }
static SparkStatus D41HcRoundEx(D41ModelState *s, SparkGpuStream stream, uint32_t op, uint32_t rows, uint32_t width, const void *send, void *recv, uint32_t ffn, uint32_t fallback_post)
{
	if ( s->dump == 0 ) SparkTpMeshArEpilogueArmHc4(stream, (uint64_t)rows * D41_HIDDEN, D41_HIDDEN, ffn != 0u ? s->post_ffn : s->post_attn, ffn != 0u ? s->comb_ffn : s->comb_attn, s->streams);
	const SparkStatus st = CudaStageRound(&s->base, stream, op, rows, width, send, recv);
	if ( SparkTpMeshArEpilogueConsumed() != 0u ) s->post_mode = 4u;
	else if ( st == SPARK_STATUS_OK && fallback_post != 0u ) s->post_mode = fallback_post;
	return st;
}

static SparkStatus D41SpreadGatherEx(D41ModelState *s, SparkGpuStream stream, uint32_t rows, uint32_t width, uint16_t *src, uint16_t *dst, uint32_t first_rank, uint32_t ranks, uint32_t op, D41Mx *mx, uint32_t qdq)
{
	const uint32_t gr = s->base.max_rows < D41_OWN_ROWS_MIN ? s->base.max_rows : D41_OWN_ROWS_MIN;
	if ( rows == 1u && mx == 0 && qdq == 0u && (ranks == D41_TP || op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) )
		return CudaStageRound(&s->base, stream, op, 1u, width, src, dst);
	if ( width % 8u != 0u || (uint64_t)D41_TP * rows * width > (uint64_t)D41_TP * gr * D41_HIDDEN ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const SparkStatus st = CudaStageRound(&s->base, stream, op, rows, width, src, s->moe_gathered);
	if ( st != SPARK_STATUS_OK ) return st;
	const uint32_t bx = D41Blocks((uint64_t)ranks * width / 8u);
	if ( mx != 0 ) (void)D41RankMajorMxLaunchC(D41Grid2(bx, rows), stream, s->moe_gathered, mx->codes, mx->scales, rows, width, ranks, first_rank);
	else if ( qdq != 0u ) (void)D41RankMajorQdqLaunchC(D41Grid2(bx, rows), stream, s->moe_gathered, dst, rows, width, ranks, first_rank);
	else if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8(bx, rows, 1u, 0u, 1u, stream, s->moe_gathered, dst, rows, width, ranks, first_rank) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static D41Fp8Linear D41RowsOf(const D41Fp8Linear *lin, uint32_t first, uint32_t in_d)
{
	D41Fp8Linear p;
	p.weight = lin->weight + (uint64_t)first * in_d;
	p.scale = lin->scale + (uint64_t)first * (in_d / D41_FP8_BLOCK);
	p.wide = lin->wide != 0 ? lin->wide + (uint64_t)first * in_d : (const uint16_t *)0;
	return p;
}
static SparkStatus D41AttentionSpread(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const uint32_t heads = D41_SPREAD_HEADS, hf = s->base.tp_rank * heads, width = heads * D41_HEAD_DIM;
	const uint32_t gh = D41_HEADS / D41_OGROUPS, group = hf / gh, o_a_r = D41_WO_A_ROWS / D41_TP, o_b_r = D41_HIDDEN / D41_TP;
	const uint32_t o_a_f = (hf % gh) / heads * o_a_r, g_ranks = gh / heads;
	const float *freq = ratio > 0u ? s->compress_frequency : s->full_frequency, qk_s = 1.0f / sqrtf((float)D41_HEAD_DIM);
	const D41Float2 *rsc = ratio > 0u ? s->rope_sc_compress : s->rope_sc_full;
	const uint32_t *bnd = ratio == 2u ? s->bound_ratio2 : s->bound_ratio1, *len = ratio == 2u ? s->length_ratio2 : s->length_ratio1;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) && !(step->tree == 0u && s->dump == 0 && s->step_reach <= ratio * D41_INDEX_TOPK) ? 1u : 0u, kv_sl = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS, kv_b = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	const uint64_t stride = D41DestinationStride(rows, heads);
	uint16_t *ring = (uint16_t *)s->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	uint16_t *gi = g_ranks == 1u ? s->attn_merged : rows == 1u ? s->group_input + (uint64_t)group * gh * D41_HEAD_DIM : s->group_input;
	const D41Fp8Linear q_p = D41RowsOf(&l->q_b, hf * D41_HEAD_DIM, D41_QLORA), oa_p = D41RowsOf(&l->o_a[group], o_a_f, D41_GROUP_WIDTH), ob_p = D41RowsOf(&l->o_b, s->base.tp_rank * o_b_r, D41_WO_A_ROWS);
	const uint32_t in_mx = s->mx_valid, q_mx = D41MxReady(&s->mx, rows, D41_QLORA, s->row_invariant), oa_mx = D41MxReady(&s->mx, rows, D41_GROUP_WIDTH, s->row_invariant), ob_mx = D41MxReady(&s->mx, rows, D41_WO_A_ROWS, s->row_invariant);
	const uint32_t g_op = g_ranks == 2u ? SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER : SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
	const uint32_t idx_skip = rows <= 64u && s->dump == 0 ? D41_INDEX_TOPK : 0u;
	s->mx_valid = 0u;
	D41_STATIC_ASSERT(!D41_SPREAD || D41_LOCAL_HEADS == D41_HEADS, "a spread row starts from every head's weights on every rank");
	uint16_t *const wkv = D41WindowDst(s, index, step);
	if ( wkv == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( D41LaunchQaKva(s, l, s->xq, rows, sms, in_mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41QKvNormRopeQdq(s->q_latent, l->q_norm, q_mx != 0u ? (uint16_t *)0 : s->qrq, q_mx != 0u ? s->mx.codes : (uint8_t *)0, q_mx != 0u ? s->mx.scales : (uint8_t *)0, s->kv, l->kv_norm, step->positions, freq, wkv, rows, stream, rsc);
	if ( D41LaunchQbIdx(s, &q_p, &l->idx_q_b, rows, width, indexed, q_mx, sms, idx_skip != 0u ? step->sequence_of_row : (const uint32_t *)0, idx_skip != 0u ? len : (const uint32_t *)0, idx_skip != 0u ? bnd : (const uint32_t *)0, idx_skip, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41Rope(s->q_local, rows, heads, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, freq, 0u, 0, stream, rsc);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK && D41KvSource(index) && s->compress_done == 0u ) st = D41Compress(s, l, index, step, stream);
	if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41IndexQuerySkip(s, l, index, step, (uint16_t *)0, stream, len, bnd, idx_skip);
	if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41SelectWholeC(kv_sl, D41_SLOT_BYTES, s, index, step, bnd, len, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( ratio > 0u )
	{
		if ( LmLatentShardAttendHeadsLaunchC(kv_sl, kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u, LmKvShardToAnyView(s->latent_views[cache]), s->q_local, (uint64_t)rows * width, heads, heads, step->sequence_of_row, len, bnd, s->selected, D41_INDEX_TOPK, D41_INDEX_TOPK, qk_s, s->records_received, stride, heads, 1u, rows, stream, (const uint32_t *)0, (const uint32_t *)0, 4u, D41ForkPositions(s, step, ratio), D41SlotOffsets(s, step, ratio)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint64_t rstr = s->recurrent_bytes / sizeof(uint16_t);
	const uint32_t *const parents = step->tree != 0u ? step->parent_rows : (const uint32_t *)0;
#if D41_SPREAD_HEADS == 4u
	if ( rows <= 8u || s->row_invariant != 0u )
		(void)D41WindowFoldSpreadClusterLaunchC(D41Grid2(D41K_WINDOW_PARTS, rows), stream, s->records_received, ratio > 0u ? 1u : 0u, s->q_local, wkv, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, rstr, D41_RING_ROWS, D41_WINDOW, qk_s, l->sink + hf, rsc, s->attn_merged, oa_mx == 0u ? 1u : 0u, rows, step->commit, parents);
	else
#endif
		(void)D41WindowFoldSpreadLaunchC(D41_SPREAD_HEADS, D41Grid2(rows, D41_SPREAD_HEADS / 2u), stream, s->records_received, ratio > 0u ? 1u : 0u, s->q_local, wkv, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, rstr, D41_RING_ROWS, D41_WINDOW, qk_s, l->sink + hf, rsc, s->attn_merged, oa_mx == 0u ? 1u : 0u, rows, step->commit, parents);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK && g_ranks > 1u ) st = D41SpreadGatherEx(s, stream, rows, width, s->attn_merged, s->group_input, group * g_ranks, g_ranks, g_op, oa_mx != 0u ? &s->mx : (D41Mx *)0, 0u);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( (oa_mx != 0u && g_ranks > 1u ? D41LinearMxEx(&oa_p, &s->mx, s->wo_a_group, rows, D41_GROUP_WIDTH, o_a_r, sms, stream, 0u, 0u, 0, 0, 0, 0u, s->row_invariant) :
		D41Linear(&oa_p, gi, s->wo_a_group, rows, D41_GROUP_WIDTH, o_a_r, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = D41Launched();
	const uint32_t ob_qdq = rows > 1u && ob_mx == 0u ? 1u : 0u;
	if ( st == SPARK_STATUS_OK ) st = D41SpreadGatherEx(s, stream, rows, o_a_r, s->wo_a_group, s->wo_a_out, 0u, D41_TP, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, ob_mx != 0u ? &s->mx : (D41Mx *)0, ob_qdq);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( (ob_mx != 0u ? D41LinearMxEx(&ob_p, &s->mx, s->wo_a_group, rows, D41_WO_A_ROWS, o_b_r, sms, stream, 0u, 0u, 0, 0, 0, 0u, s->row_invariant) :
		ob_qdq != 0u ? D41Linear(&ob_p, s->wo_a_out, s->wo_a_group, rows, D41_WO_A_ROWS, o_b_r, sms, s->row_invariant, &s->mx, stream) :
		D41QdqLinear(&ob_p, s->wo_a_out, s->wo_a_group, rows, D41_WO_A_ROWS, o_b_r, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK )
		st = s->dump == 0 ? D41HcRoundEx(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, o_b_r, s->wo_a_group, rows > 1u ? s->moe_gathered : s->partial, 0u, rows > 1u ? 1u : 0u) :
			D41SpreadGatherEx(s, stream, rows, o_b_r, s->wo_a_group, s->partial, 0u, D41_TP, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 0, 0u);
	s->owner_reduced = 1u;
	return st;
}
static uint32_t D41OutputFuses(const D41ModelState *s, uint32_t rows, uint32_t fused)
{ return fused == 0u && s->own_rows == 0u && s->dump == 0 && rows >= 1u && rows <= D41FusedOutputRows && D41MxReady(&s->mx, rows, D41_GROUP_WIDTH, s->row_invariant) == 0u ? 1u : 0u; }
static SparkStatus D41OutputFused(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, const uint16_t *wkv, uint16_t *ring, uint64_t stride, const float *freq, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	const D41FusedOutputArguments f = { s->records_received, stride, l->sink, step->positions, freq, s->group_input, wkv, ring, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->recurrent_index, s->recurrent_bytes / sizeof(uint16_t), step->commit };
	if ( D41FusedOutputLaunch(&f, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g )
		if ( D41SkinnyLinear(&l->o_a[g], s->group_input + (uint64_t)g * rows * D41_GROUP_WIDTH, s->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS, g * D41_GROUP_ROWS, s->row_invariant, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41LaunchOaGroupsMx(D41ModelState *s, const D41Layer *l, uint8_t *mc, uint32_t rows, uint32_t sms, uint32_t allow_batch, SparkGpuStream stream)
{
	const uint64_t cb = (uint64_t)rows * D41_GROUP_WIDTH;
	if ( allow_batch != 0u && D41_LOCAL_GROUPS == 2u )
	{
		D41MxBatchDesc desc; memset(&desc, 0, sizeof(desc)); uint32_t ok = 1u;
		for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g )
		{
			const D41Mx gm = { mc + g * cb, mc + D41_LOCAL_GROUPS * cb + g * (cb / D41_FP8_BLOCK), s->mx.grid };
			if ( D41MxSmallReady(&gm, &l->o_a[g], s->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS) == 0u ) ok = 0u;
			D41MxBatchSet(&desc, g, &gm, &l->o_a[g], s->wo_a_out, D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS, g * D41_GROUP_ROWS);
		}
		if ( ok != 0u )
		{
			for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g ) LmWeightPrefetchNote(stream, l->o_a[g].weight, (uint64_t)D41_GROUP_ROWS * D41_GROUP_WIDTH);
			if ( D41LaunchMxBatch(desc, D41_LOCAL_GROUPS, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
	}
	for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g )
	{
		const D41Mx gm = { mc + g * cb, mc + D41_LOCAL_GROUPS * cb + g * (cb / D41_FP8_BLOCK), s->mx.grid };
		if ( D41LinearMxEx(&l->o_a[g], &gm, s->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, sms, stream, D41_WO_A_ROWS, g * D41_GROUP_ROWS, 0, 0, 0, 0u, 0u) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus D41OutputProject(D41ModelState *s, const D41Layer *l, uint32_t index, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( s->own_rows != 0u && s->o_b_ready != 0u && D41MxReady(&s->mx, s->own_rows, D41_WO_A_ROWS, s->row_invariant) != 0u ) return D41OutputToOwners(s, index, rows, sms, stream);
	if ( D41QdqLinear(&l->o_b, s->wo_a_out, s->partial, rows, D41_WO_A_ROWS, D41_HIDDEN, sms, s->row_invariant, &s->mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->owner_reduced = D41_ROWS ? 1u : 0u;
	return D41Launched();
}
static SparkStatus D41AttentionWhole(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const float *freq = ratio > 0u ? s->compress_frequency : s->full_frequency, qk_s = 1.0f / sqrtf((float)D41_HEAD_DIM);
	const D41Float2 *rsc = ratio > 0u ? s->rope_sc_compress : s->rope_sc_full;
	const uint32_t *bnd = ratio == 2u ? s->bound_ratio2 : s->bound_ratio1, *len = ratio == 2u ? s->length_ratio2 : s->length_ratio1;
	const uint32_t lw = D41_LOCAL_HEADS * D41_HEAD_DIM, own = s->own_rows, proj = own != 0u ? own : rows;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) && !(step->tree == 0u && s->dump == 0 && s->step_reach <= ratio * D41_INDEX_TOPK) ? 1u : 0u;
	const uint64_t stride = D41DestinationStride(rows, D41_LOCAL_HEADS), q_stride = (uint64_t)rows * lw, rstr = s->recurrent_bytes / sizeof(uint16_t);
	uint16_t *ring = (uint16_t *)s->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM, *packed = s->q_local + q_stride, *oqrq = s->own_q, *okv = s->own_q + (uint64_t)own * D41_QLORA;
	const uint32_t q_cod = own != 0u && D41MxReady(&s->mx, rows, D41_QLORA, s->row_invariant) != 0u ? 1u : 0u, q_mx = own == 0u && D41MxReady(&s->mx, rows, D41_QLORA, s->row_invariant) != 0u ? 1u : 0u;
	const uint32_t in_mx = s->mx_valid, kv_sl = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS, kv_b = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	s->mx_valid = 0u;
	uint16_t *const wkv = D41WindowDst(s, index, step);
	if ( wkv == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkStatus st;
	if ( D41LaunchQaKva(s, l, own != 0u ? s->own_out : s->xq, proj, sms, in_mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( q_cod != 0u ) { uint8_t *b = (uint8_t *)s->moe_send; D41QKvNormRopeQdq(s->q_latent, l->q_norm, (uint16_t *)0, b, b + (uint64_t)own * D41_QLORA, s->kv, l->kv_norm, step->positions + s->own_first, freq, okv, own, stream, rsc + (uint64_t)s->own_first * D41K_ROPE_PAIRS); }
	else D41QKvNormRopeQdq(s->q_latent, l->q_norm, q_mx != 0u ? (uint16_t *)0 : (own != 0u ? oqrq : s->qrq), q_mx != 0u ? s->mx.codes : (uint8_t *)0, q_mx != 0u ? s->mx.scales : (uint8_t *)0, s->kv, l->kv_norm, step->positions + s->own_first, freq, q_mx != 0u ? wkv : (own != 0u ? okv : wkv), q_mx != 0u ? rows : proj, stream, rsc + (uint64_t)s->own_first * D41K_ROPE_PAIRS);
	if ( own != 0u )
	{
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = q_cod != 0u ? D41Round(s, stream, ALL_GATHER, own, D41_Q_CODE_ELEMENTS, s->moe_send, s->moe_received) : D41Round(s, stream, ALL_GATHER, own, D41_QLORA, oqrq, s->qrq);
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, own, D41_HEAD_DIM, okv, wkv);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	const uint32_t idx_skip = own == 0u && s->dump == 0 && rows <= 64u ? D41_INDEX_TOPK : 0u;
	if ( q_cod != 0u )
	{
		(void)D41UnpackQCodesLaunchC(D41_QLORA, D41Grid2(1u, rows), stream, (const uint8_t *)s->moe_received, s->mx.codes, s->mx.scales, own, (uint64_t)own * D41_Q_CODE_ELEMENTS * sizeof(uint16_t));
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ||
			(indexed != 0u ? D41LinearPairMx(&l->q_b, &l->idx_q_b, &s->mx, s->q_local, s->idx_pack_local, rows, D41_QLORA, lw, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, stream) :
			D41LinearMx(&l->q_b, &s->mx, s->q_local, rows, D41_QLORA, lw, sms, stream)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( D41LaunchQbIdx(s, &l->q_b, &l->idx_q_b, rows, lw, indexed, q_mx, sms, idx_skip != 0u ? step->sequence_of_row : (const uint32_t *)0, idx_skip != 0u ? len : (const uint32_t *)0, idx_skip != 0u ? bnd : (const uint32_t *)0, idx_skip, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( indexed != 0u && !D41_ROWS )
	{
		st = D41IndexQuerySkip(s, l, index, step, packed, stream, idx_skip != 0u ? len : (const uint32_t *)0, idx_skip != 0u ? bnd : (const uint32_t *)0, idx_skip);
		if ( st == SPARK_STATUS_OK ) st = s->base.services->round(s->base.services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_BEGIN, rows, D41_INDEX_PACK, packed, s->q_gathered);
		if ( st != SPARK_STATUS_OK ) return st;
		D41Rope(s->q_local, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, freq, 0u, 0, stream, rsc);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK && D41KvSource(index) && s->compress_done == 0u ) st = D41Compress(s, l, index, step, stream);
		const SparkStatus fin = s->base.services->round(s->base.services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH, rows, D41_INDEX_PACK, packed, s->q_gathered);
		if ( st == SPARK_STATUS_OK ) st = fin;
		if ( st == SPARK_STATUS_OK ) st = D41SelectWholeC(kv_sl, D41_SLOT_BYTES, s, index, step, bnd, len, stream);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	else
	{
		D41Rope(s->q_local, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, freq, 0u, 0, stream, rsc);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK && D41KvSource(index) && s->compress_done == 0u ) st = D41Compress(s, l, index, step, stream);
		if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41IndexQuerySkip(s, l, index, step, (uint16_t *)0, stream, idx_skip != 0u ? len : (const uint32_t *)0, idx_skip != 0u ? bnd : (const uint32_t *)0, idx_skip);
		if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41SelectWholeC(kv_sl, D41_SLOT_BYTES, s, index, step, bnd, len, stream);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	const uint32_t fused = (rows > SPARK_STAGE_RUNNER_GRAPH_ROWS || (s->row_invariant == 0u && rows >= 4u && step->tree == 0u)) && D41_LOCAL_HEADS <= D41A_QUERIES ? 1u : 0u;
	if ( fused == 0u && rows > D41_RECORDED_ROWS(s) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t *forks = D41ForkPositions(s, step, ratio), *offsets = D41SlotOffsets(s, step, ratio), *parents = step->tree != 0u ? step->parent_rows : (const uint32_t *)0;
	const uint32_t smax = D41_RECORDED_ROWS(s) / 8u < D41FusedOutputRows ? D41_RECORDED_ROWS(s) / 8u : (uint32_t)D41FusedOutputRows, sp_s = s->row_invariant != 0u || rows <= 8u ? 8u : 4u;
	const uint32_t sp_ok = D41_LOCAL_HEADS == D41A_QUERIES && s->own_rows == 0u && s->dump == 0 && s->mix_counters != 0 && ((s->row_invariant != 0u && smax >= 1u) || (step->tree == 0u && rows >= 1u && rows <= 8u && rows * sp_s <= D41_RECORDED_ROWS(s))) ? 1u : 0u;
	const uint32_t coded = (fused != 0u || sp_ok != 0u) && D41MxReady(&s->mx, rows, D41_GROUP_WIDTH, s->row_invariant) != 0u ? 1u : 0u;
	uint16_t *const merged = coded != 0u ? (uint16_t *)0 : s->attn_merged;
	uint8_t *const mc = coded != 0u ? (uint8_t *)s->attn_merged : (uint8_t *)0;
	if ( sp_ok != 0u )
	{
		const uint32_t step_rows = s->row_invariant != 0u ? smax : rows;
		for ( uint32_t r0 = 0u; r0 < rows; r0 += step_rows )
		{
			const uint32_t ch = rows - r0 < step_rows ? rows - r0 : step_rows;
			if ( D41AttendSplitDecodeLaunchC(kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, coded, s->latent_views[cache], ratio > 0u ? 1u : 0u, s->q_local, step->sequence_of_row, len, bnd, s->selected, D41_INDEX_TOPK, wkv, ring, rstr, D41_RING_ROWS, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, l->sink, qk_s, rsc, D41_GROUP_WIDTH / D41_HEAD_DIM, coded == 0u ? s->group_input : (uint16_t *)0, coded != 0u ? mc : (uint8_t *)0, s->records_received, s->mix_counters, ch, sp_s, rows == 1u ? step->commit : 0u, stream, r0, forks, offsets, parents, coded != 0u ? rows : 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( coded == 0u )
				for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g )
					if ( D41SkinnyLinear(&l->o_a[g], s->group_input + (uint64_t)g * ch * D41_GROUP_WIDTH, s->wo_a_out + (uint64_t)r0 * D41_WO_A_ROWS, ch, D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS, g * D41_GROUP_ROWS, s->row_invariant, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( rows > 1u && step->commit != 0u ) D41RingStore(s, step, wkv, ring, 1u, 0u, step->commit, 0, 0, stream);
		if ( coded != 0u ) { st = D41LaunchOaGroupsMx(s, l, mc, rows, sms, 1u, stream); if ( st != SPARK_STATUS_OK ) return st; }
		return D41OutputProject(s, l, index, rows, sms, stream);
	}
	if ( fused != 0u )
	{
		if ( D41AttendLaunchC(kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, 1u, 1u, s->latent_views[cache], ratio > 0u ? 1u : 0u, s->q_local, step->sequence_of_row, len, bnd, s->selected, D41_INDEX_TOPK, wkv, ring, rstr, D41_RING_ROWS, step->positions, s->row_lane, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, l->sink, qk_s, merged, freq, D41_HEAD_DIM - D41_ROPE, D41_GROUP_WIDTH / D41_HEAD_DIM, mc, rows, rows, 0u, stream, 0u, 0u, 0u, forks, offsets, parents, rsc, 1u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( ratio > 0u )
	{
		if ( LmLatentShardAttendHeadsLaunchC(kv_sl, kv_b, D41_SLOT_BYTES, D41_HEAD_DIM, 0u, LmKvShardToAnyView(s->latent_views[cache]), s->q_local, q_stride, D41_LOCAL_HEADS, D41_LOCAL_HEADS, step->sequence_of_row, len, bnd, s->selected, D41_INDEX_TOPK, D41_INDEX_TOPK, qk_s, s->records_received, stride, D41_LOCAL_HEADS, 1u, rows, stream, (const uint32_t *)0, (const uint32_t *)0, 4u, forks, offsets) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( D41InitRecords(s->records_received, stride, rows, D41_LOCAL_HEADS, 1u, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( fused == 0u && rows == 1u )
		(void)D41WindowFoldClusterLaunchC(D41Grid3(D41K_WINDOW_PARTS, D41_LOCAL_HEADS, rows), stream, s->records_received, D41_LOCAL_HEADS, s->q_local, wkv, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, rstr, D41_WINDOW, qk_s, parents);
	else if ( fused == 0u && rows >= 16u && D41_LOCAL_HEADS % 4u == 0u )
		(void)D41WindowFoldWholeTiled4LaunchC(D41Grid2(rows, D41_LOCAL_HEADS / 4u), stream, s->records_received, D41_LOCAL_HEADS, s->q_local, wkv, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, rstr, D41_WINDOW, qk_s, parents);
	else if ( fused == 0u )
		(void)D41WindowFoldWholeLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, s->records_received, D41_LOCAL_HEADS, s->q_local, wkv, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, rstr, D41_WINDOW, qk_s, parents);
	st = D41Launched();
	if ( st != SPARK_STATUS_OK ) return st;
	if ( D41OutputFuses(s, rows, fused) != 0u ) { st = D41OutputFused(s, l, step, wkv, ring, stride, freq, stream); return st != SPARK_STATUS_OK ? st : D41OutputProject(s, l, index, rows, sms, stream); }
	D41RingStore(s, step, wkv, ring, 1u, 0u, step->commit, 0, 0, stream);
	if ( fused == 0u ) (void)D41MergeSinkLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, s->records_received, stride, 1u, D41_LOCAL_HEADS, l->sink, s->attn_merged);
	if ( coded == 0u ) D41Rope(s->attn_merged, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, freq, 1u, 0, stream, rsc);
	st = D41Launched();
	if ( st != SPARK_STATUS_OK ) return st;
	if ( coded != 0u ) { st = D41LaunchOaGroupsMx(s, l, mc, rows, sms, rows <= 16u ? 1u : 0u, stream); return st != SPARK_STATUS_OK ? st : D41OutputProject(s, l, index, rows, sms, stream); }
	for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g )
	{
		if ( D41MxReady(&s->mx, rows, D41_GROUP_WIDTH, s->row_invariant) != 0u )
		{
			if ( D41MxQuantizeRows(s->attn_merged + (uint64_t)g * D41_GROUP_WIDTH, lw, s->mx.codes, s->mx.scales, rows, D41_GROUP_WIDTH, stream) != LM_LAUNCH_OK ||
				D41LinearMxEx(&l->o_a[g], &s->mx, s->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, sms, stream, D41_WO_A_ROWS, g * D41_GROUP_ROWS, 0, 0, 0, 0u, 0u) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			continue;
		}
		if ( NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_WIDTH / 8u), rows, 1u, 0u, 1u, stream, s->attn_merged, s->group_input, lw, g * D41_GROUP_WIDTH, D41_GROUP_WIDTH, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( D41QdqLinear(&l->o_a[g], s->group_input, s->wo_a_group, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, sms, s->row_invariant, &s->mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_ROWS / 8u), rows, 1u, 0u, 1u, stream, s->wo_a_group, s->wo_a_out + (uint64_t)g * D41_GROUP_ROWS, D41_GROUP_ROWS, 0u, D41_GROUP_ROWS, D41_WO_A_ROWS) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41OutputProject(s, l, index, rows, sms, stream);
}
static SparkStatus D41AttentionRows(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const uint32_t own = s->own_rows, first = s->own_first, parts = D41_HEADS / D41A_QUERIES, eneed = (D41_WINDOW + s->own_pad + 7u) / 8u * 8u;
	const uint32_t live = first < rows ? (rows - first < own ? rows - first : own) : 0u, edge = own < eneed ? own : eneed;
	const uint32_t pw = D41A_QUERIES * D41_HEAD_DIM, iw = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const float *freq = ratio > 0u ? s->compress_frequency : s->full_frequency, qk_s = 1.0f / sqrtf((float)D41_HEAD_DIM);
	const D41Float2 *rsc = ratio > 0u ? s->rope_sc_compress : s->rope_sc_full;
	const uint32_t *bnd = ratio == 2u ? s->bound_ratio2 : s->bound_ratio1, *len = ratio == 2u ? s->length_ratio2 : s->length_ratio1;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) ? 1u : 0u, attended = ratio > 0u ? 1u : 0u, kv_sl = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	const uint64_t rstr = s->recurrent_bytes / sizeof(uint16_t), pc = 2u * (uint64_t)own * D41_GROUP_WIDTH, pb = pc + pc / D41_FP8_BLOCK;
	uint16_t *ring = (uint16_t *)s->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM, *okv = s->own_q + (uint64_t)own * D41_QLORA;
	uint8_t *qc = (uint8_t *)s->moe_send, *qs = qc + (uint64_t)own * D41_QLORA, *codes = (uint8_t *)s->attn_merged;
	const uint32_t in_mx = s->mx_valid; s->mx_valid = 0u;
	D41_STATIC_ASSERT(D41_HEADS % D41A_QUERIES == 0u && D41A_QUERIES == 2u * (D41_GROUP_WIDTH / D41_HEAD_DIM), "a part of the heads covers two output groups");
	if ( (in_mx != 0u ? D41LinearPairMx(&l->q_a, &l->kv_a, &s->mx, s->q_latent, s->kv, own, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, stream) :
		D41LinearPair(&l->q_a, &l->kv_a, s->own_out, s->q_latent, s->kv, own, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41QKvNormRopeQdq(s->q_latent, l->q_norm, (uint16_t *)0, qc, qs, s->kv, l->kv_norm, step->positions + first, freq, okv, own, stream, rsc + (uint64_t)first * D41K_ROPE_PAIRS);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, edge, D41_HEAD_DIM, okv + (uint64_t)(own - edge) * D41_HEAD_DIM, s->window_edges);
	if ( st != SPARK_STATUS_OK ) return st;
	(void)D41WindowAssembleLaunchC(D41Grid1(own + D41_TP * edge), stream, okv, s->window_edges, s->window_kv, own, edge, first);
	for ( uint32_t p = 0u; p < parts; ++p )
	{
		uint16_t *q = s->q_local + (uint64_t)p * own * pw;
		if ( D41MxGemmDense(qc, qs, l->q_b.weight + (uint64_t)p * pw * D41_QLORA, l->q_b.scale + (uint64_t)p * pw * (D41_QLORA / D41_FP8_BLOCK), q, own, D41_QLORA, pw, 0u, 0u, sms, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		D41Rope(q, own, D41A_QUERIES, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions + first, 0, freq, 0u, 0, stream, rsc + (uint64_t)first * D41K_ROPE_PAIRS);
	}
	st = D41Launched();
	if ( st == SPARK_STATUS_OK && D41KvSource(index) && s->compress_done == 0u ) st = D41Compress(s, l, index, step, stream);
	if ( st == SPARK_STATUS_OK && indexed != 0u )
	{
		if ( D41MxGemmDense(qc, qs, l->idx_q_b.weight, l->idx_q_b.scale, s->idx_pack_local, own, D41_QLORA, iw, 0u, 0u, sms, stream) != LM_LAUNCH_OK ||
			D41Project(l->idx_wp, s->x_complete != 0u ? s->x + (uint64_t)first * D41_HIDDEN : s->own_x, s->idx_w_full, 0, own, D41_HIDDEN, D41_LOCAL_INDEX_HEADS, sms, s->row_invariant, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		D41Rope(s->idx_pack_local, own, D41_LOCAL_INDEX_HEADS, D41_INDEX_DIM, D41_INDEX_DIM - D41_ROPE, step->positions + first, 0, s->compress_frequency, 0u, 0, stream, s->rope_sc_compress + (uint64_t)first * D41K_ROPE_PAIRS);
		if ( SparkDsv41FlashLaunchFp4Pow2Qdq(stream, s->idx_pack_local, (uint64_t)own * (iw / 32u), 32u) != SPARK_GPU_SUCCESS ||
			NormSkl2_lm_scale_elements_bf16_pdl(D41Blocks(((uint64_t)own * D41_LOCAL_INDEX_HEADS + 7u) >> 3u), 1u, 1u, 0u, 1u, stream, s->idx_w_full, (uint64_t)own * D41_LOCAL_INDEX_HEADS, (float)(1.0 / sqrt((double)D41_INDEX_DIM) / sqrt((double)D41_INDEX_HEADS))) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( !D41_ROWS ) (void)D41IndexPackLaunchC(D41Grid1(own), stream, s->idx_pack_local, s->idx_w_full, s->q_gathered, iw, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = D41SelectWholeC(kv_sl, D41_SLOT_BYTES, s, index, step, bnd, len, stream);
	}
	if ( st != SPARK_STATUS_OK ) return st;
	D41_STATIC_ASSERT(D41_HEADS % (D41_ATTEND_TILES * D41A_QUERIES) == 0u, "the heads split into whole passes of query tiles");
	const uint32_t at = (live <= 12u && parts > 1u) ? 1u : D41_ATTEND_TILES, ap = (live <= 12u && parts > 1u) ? parts : (parts == D41_ATTEND_TILES * 2u ? 2u : 1u);
	for ( uint32_t p = 0u; p < parts; p += at * ap )
		if ( D41AttendLaunchC(kv_sl, D41_SLOT_BYTES, D41_HEAD_DIM, at, 1u, s->latent_views[cache], attended, s->q_local + (uint64_t)p * own * pw, step->sequence_of_row + first, len, bnd + first, s->own_selected, D41_INDEX_TOPK, s->window_kv, ring, rstr, D41_RING_ROWS, step->positions, s->row_lane + first, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, l->sink + p * D41A_QUERIES, qk_s, (uint16_t *)0, freq, D41_HEAD_DIM - D41_ROPE, D41_GROUP_WIDTH / D41_HEAD_DIM, codes + (uint64_t)p * pb, own, live, first, stream, (uint64_t)own * pw, 0u, pb, 0, 0, 0, rsc, ap) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41RingStore(s, step, s->window_kv, ring, 1u, 0u, step->commit, 0, 0, stream);
	const uint8_t *gc[D41_LOCAL_GROUPS], *gs[D41_LOCAL_GROUPS], *gw[D41_LOCAL_GROUPS], *gws[D41_LOCAL_GROUPS];
	uint32_t gcol[D41_LOCAL_GROUPS];
	D41_STATIC_ASSERT(D41_LOCAL_GROUPS <= D41_MX_MAX_GROUPS, "one launch multiplies every output group");
	for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g )
	{
		const uint8_t *po = codes + (uint64_t)(g / 2u) * pb; const uint64_t sub = g % 2u;
		gc[g] = po + sub * own * D41_GROUP_WIDTH; gs[g] = po + pc + sub * own * (D41_GROUP_WIDTH / D41_FP8_BLOCK);
		gw[g] = l->o_a[g].weight; gws[g] = l->o_a[g].scale; gcol[g] = g * D41_GROUP_ROWS;
	}
	if ( D41MxGemmGrouped(gc, gs, gw, gws, gcol, D41_LOCAL_GROUPS, s->wo_a_out, own, D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS, sms, stream) != LM_LAUNCH_OK ||
		D41MxQuantize(s->wo_a_out, s->mx.codes, s->mx.scales, (uint64_t)own * D41_WO_A_ROWS, stream) != LM_LAUNCH_OK ||
		D41MxGemmDense(s->mx.codes, s->mx.scales, l->o_b.weight, l->o_b.scale, s->own_out, own, D41_WO_A_ROWS, D41_HIDDEN, 0u, 0u, sms, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->owner_reduced = 1u;
	return D41Launched();
}
static SparkStatus D41AttentionSplit(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, uint32_t own, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, first = s->base.tp_rank * own, live = first < rows ? (rows - first < own ? rows - first : own) : 0u;
	const uint64_t lb = (uint64_t)live * D41_HIDDEN * sizeof(uint16_t);
	if ( live != 0u && SparkGpuMemcpyAsync(s->own_out, s->xq + (uint64_t)first * D41_HIDDEN, lb, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->own_rows = own; s->own_first = first; s->own_pad = own * D41_TP - rows;
	SparkStatus st = D41AttentionRows(s, l, index, step, stream);
	if ( st == SPARK_STATUS_OK ) st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, s->own_out, s->partial);
	s->own_rows = 0u; s->own_first = 0u; s->own_pad = 0u; s->owner_reduced = 1u;
	return st;
}
static SparkStatus D41Attention(D41ModelState *s, const D41Layer *l, uint32_t index, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( D41_WHOLE )
	{
		const uint32_t split = D41AttentionSplitOwn(s, step);
		if ( split != 0u ) return D41AttentionSplit(s, l, index, step, split, stream);
		if ( D41SpreadRow(s, step) != 0u ) return D41AttentionSpread(s, l, index, step, stream);
		return D41RowsAttention(s) != 0u ? D41AttentionRows(s, l, index, step, stream) : D41AttentionWhole(s, l, index, step, stream);
	}
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const float *freq = ratio > 0u ? s->compress_frequency : s->full_frequency, qk_s = 1.0f / sqrtf((float)D41_HEAD_DIM);
	const D41Float2 *rsc = ratio > 0u ? s->rope_sc_compress : s->rope_sc_full;
	const uint32_t pair = D41PairRecords(s, rows), local = (index < D41_CANDIDATE_SOURCE ? s->local_attention : s->local_upper) != 0u ? 1u : 0u;
	const uint32_t rh = pair != 0u ? 2u * D41_LOCAL_HEADS : D41_LOCAL_HEADS, rc = pair != 0u ? 2u : 1u, lw = D41_LOCAL_HEADS * D41_HEAD_DIM;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) && !(step->tree == 0u && s->dump == 0 && s->step_reach <= ratio * D41_INDEX_TOPK) ? 1u : 0u, gw = lw + (indexed != 0u ? D41_INDEX_PACK : 0u);
	const uint32_t *bnd = ratio == 2u ? s->bound_ratio2 : s->bound_ratio1, *len = ratio == 2u ? s->length_ratio2 : s->length_ratio1;
	const uint32_t kv_sl = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS, kv_b = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	const uint64_t d_stride = D41DestinationStride(rows, rh), q_stride = (uint64_t)rows * gw;
	uint16_t *ring = (uint16_t *)s->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	const uint32_t in_mx = s->mx_valid, q_mx = D41MxReady(&s->mx, rows, D41_QLORA, s->row_invariant);
	s->mx_valid = 0u;
	uint16_t *const wkv = D41WindowDst(s, index, step);
	if ( wkv == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( (in_mx != 0u ? D41LinearPairMxEx(&l->q_a, &l->kv_a, &s->mx, s->q_latent, s->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, stream, 0, 0, 0, 0u, s->row_invariant) :
		D41LinearPair(&l->q_a, &l->kv_a, s->xq, s->q_latent, s->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41QKvNormRopeQdq(s->q_latent, l->q_norm, q_mx != 0u ? (uint16_t *)0 : s->qrq, q_mx != 0u ? s->mx.codes : (uint8_t *)0, q_mx != 0u ? s->mx.scales : (uint8_t *)0, s->kv, l->kv_norm, step->positions, freq, wkv, rows, stream, rsc);
	if ( D41LaunchQbIdx(s, &l->q_b, &l->idx_q_b, rows, lw, indexed, q_mx, sms, 0, 0, 0, 0u, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41Rope(s->q_local, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, freq, 0u, 0, stream, rsc);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK && D41KvSource(index) && s->compress_done == 0u ) st = D41Compress(s, l, index, step, stream);
	if ( st == SPARK_STATUS_OK && local != 0u && D41KvSource(index) ) st = D41LandCacheC(kv_sl, kv_b, D41_SLOT_BYTES, s, cache, step, stream);
	if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41IndexQuerySkip(s, l, index, step, s->q_local + (uint64_t)rows * lw, stream, 0, 0, 0u);
	if ( st == SPARK_STATUS_OK && local == 0u ) st = D41Round(s, stream, ALL_GATHER, rows, gw, s->q_local, s->q_gathered);
	else if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41Round(s, stream, ALL_GATHER, rows, D41_INDEX_PACK, s->q_local + (uint64_t)rows * lw, s->q_gathered);
	if ( st == SPARK_STATUS_OK ) st = D41Launched();
	if ( st == SPARK_STATUS_OK && indexed != 0u ) st = D41SelectC(kv_sl, D41_SLOT_BYTES, s, index, step, bnd, len, local != 0u ? s->q_gathered : s->q_gathered + (uint64_t)rows * lw, local != 0u ? (uint64_t)rows * D41_INDEX_PACK : q_stride, stream);
	if ( st == SPARK_STATUS_OK && ratio > 0u ) st = local != 0u ? D41LocalPartialsC(kv_sl, kv_b, D41_SLOT_BYTES, s, index, step, bnd, len, stream) : D41PartialsC(kv_sl, kv_b, D41_SLOT_BYTES, s, index, step, bnd, len, q_stride, rh, rc, stream);
	else if ( st == SPARK_STATUS_OK ) st = D41InitRecords(local != 0u ? s->records_received : s->records_send, d_stride, rows, rh, D41_TP, stream) != SPARK_GPU_SUCCESS ? SPARK_STATUS_INTERNAL_ERROR : D41Launched();
	if ( st != SPARK_STATUS_OK ) return st;
	if ( local != 0u )
		for ( uint32_t src = 0u; src < D41_TP; ++src )
			(void)D41WindowFoldLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, s->records_received + (uint64_t)src * d_stride, d_stride, D41_LOCAL_HEADS, s->q_local, (uint64_t)rows * lw, wkv, s->ring_landing + (uint64_t)src * D41_RING_LANDING_ROWS * D41_HIDDEN + (uint64_t)index * D41_RING_ELEMENTS, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, 0u, D41_RING_ROWS, D41_WINDOW, D41_TP, src, qk_s, D41_LOCAL_HEADS, 1u, (const uint32_t *)0);
	else
		(void)D41WindowFoldLaunchC(D41Grid2(rows, D41_HEADS), stream, s->records_send, d_stride, D41_LOCAL_HEADS, s->q_gathered, q_stride, wkv, ring, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, s->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, D41_TP, s->base.tp_rank, qk_s, rh, rc, step->tree != 0u ? step->parent_rows : (const uint32_t *)0);
	st = D41Launched();
	if ( st != SPARK_STATUS_OK ) return st;
	D41RingStore(s, step, wkv, ring, D41_TP, s->base.tp_rank, step->commit, 0, 0, stream);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK && local == 0u ) st = D41Round(s, stream, ALL_TO_ALL, rc * rows, D41_RECORD_ROW_ELEMENTS, s->records_send, s->records_received);
	if ( st != SPARK_STATUS_OK ) return st;
	uint16_t *merged = pair != 0u ? s->group_input : s->attn_merged;
	(void)D41MergeSinkLaunchC(D41Grid2(rows, rh), stream, s->records_received, d_stride, D41_TP, rh, pair != 0u ? l->group_sink : l->sink, merged);
	D41Rope(merged, rows, rh, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, freq, 1u, 0, stream, rsc);
	st = D41Launched();
	const uint32_t oa_mx = pair == 0u && D41MxReady(&s->mx, rows, 2u * lw, s->row_invariant) != 0u ? 1u : 0u;
	if ( st == SPARK_STATUS_OK && pair == 0u )
	{
		st = D41Round(s, stream, PAIR_GATHER, rows, lw, s->attn_merged, s->attn_gathered);
		if ( st == SPARK_STATUS_OK )
		{
			const uint32_t bx = D41Blocks((2u * lw) / 8u), r0 = (s->base.tp_rank / 2u) * 2u;
			if ( oa_mx != 0u ) (void)D41RankMajorMxLaunchC(D41Grid2(bx, rows), stream, s->attn_gathered, s->mx.codes, s->mx.scales, rows, lw, 2u, r0);
			else if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8(bx, rows, 1u, 0u, 1u, stream, s->attn_gathered, s->group_input, rows, lw, 2u, r0) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			st = D41Launched();
		}
	}
	if ( st != SPARK_STATUS_OK ) return st;
	if ( (oa_mx != 0u ? D41LinearMxEx(&l->o_a[0], &s->mx, s->wo_a_out, rows, 2u * lw, D41_WO_A_ROWS, sms, stream, 0u, 0u, 0, 0, 0, 0u, s->row_invariant) :
		D41QdqLinear(&l->o_a[0], s->group_input, s->wo_a_out, rows, 2u * lw, D41_WO_A_ROWS, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK ||
		D41QdqLinear(&l->o_b, s->wo_a_out, s->partial, rows, D41_WO_A_ROWS, D41_HIDDEN, sms, s->row_invariant, &s->mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41DumpRows(D41ModelState *s, uint32_t layer, uint32_t kind, const uint16_t *rows_bf16, uint32_t rows, uint32_t width, SparkGpuStream stream);

static int32_t D41ExpertsSplit(const uint8_t *cells, const uint16_t *act, uint16_t *out, const D41ModelState *s, uint32_t rows, uint32_t routes, uint32_t packed, uint32_t in_d, uint32_t out_d, uint32_t groups, SparkGpuStream stream, const uint8_t *backup, uint32_t primary_groups)
{
	const uint32_t *src = packed != 0u ? (const uint32_t *)0 : s->route_source_token;
	if ( rows <= D41_SKINNY_EXPERT_ROWS || s->row_invariant != 0u )
		return LmSkinnyCellExpertsSplit(cells, backup, backup != 0 ? primary_groups : groups, act, out, s->group_row_offset, src, groups, routes, rows, packed, in_d, out_d, LM_SKINNY_CELL_TILE_K, stream);
	if ( backup != 0 ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmCellMmaExperts(cells, act, out, s->group_row_offset, src, groups, routes, packed, in_d, out_d, LM_SKINNY_CELL_TILE_K, stream);
}
static void D41SharedSlice(uint32_t rank, uint32_t *first, uint32_t *width)
{ D41SharedPart(D41_ROWS ? 0u : rank, D41_ROWS ? 1u : D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, first, width); }
static uint32_t D41SharedSplitStep(const D41ModelState *s, uint32_t rows)
{
	const uint32_t room = s->base.max_rows < D41_OWN_ROWS_MIN ? s->base.max_rows : D41_OWN_ROWS_MIN, cap = D41_TP >= 8u && s->dump == 0 ? s->base.max_rows : room;
	const uint32_t fit = s->row_invariant != 0u || (rows <= D41_SHARED_SPLIT_ROWS && (rows <= LM_SKINNY_ROWS_WIDE || (s->dump == 0 && D41MxReady(&s->mx, rows, D41_HIDDEN, s->row_invariant) != 0u))) ? 1u : 0u;
	return D41_ROWS && s->own_rows == 0u && fit != 0u && 2u * rows <= cap ? 1u : 0u;
}
static SparkStatus D41SharedPartials(D41ModelState *s, const D41Layer *l, uint32_t rows, uint64_t stride, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t count = D41_SHARED_ROUTED != 0u ? D41_TP : 0u;
	uint32_t any_deq = 0u, first, width;
	for ( uint32_t src = 0u; src < count; ++src ) { D41SharedSlice(src, &first, &width); if ( D41MxReady(&s->mx, rows, width, s->row_invariant) == 0u ) any_deq = 1u; }
	if ( any_deq != 0u && s->dump == 0 && count == 4u && D41_HIDDEN_SLICE % 16u == 0u )
	{
		D41SharedPartialsDesc desc; memset(&desc, 0, sizeof(desc)); uint32_t ok = 1u;
		for ( uint32_t src = 0u; src < 4u; ++src )
		{
			D41SharedSlice(src, &first, &width);
			if ( width > D41_SHARED_SLICE_MAX || (width & 31u) != 0u || ((uintptr_t)l->sh_w2_part[src].weight & 15u) != 0u ) ok = 0u;
			desc.w[src] = l->sh_w2_part[src].weight; desc.ws[src] = l->sh_w2_part[src].scale;
			desc.out[src] = s->shared_out + (uint64_t)src * rows * D41_HIDDEN_SLICE; desc.width[src] = width;
		}
		if ( ok != 0u )
		{
			for ( uint32_t src = 0u; src < 4u; ++src ) LmWeightPrefetchNote(stream, desc.w[src], (uint64_t)D41_HIDDEN_SLICE * desc.width[src]);
			const uint32_t blks = 4u * (D41_HIDDEN_SLICE / 16u);
			if ( rows == 1u ) (void)D41SharedPartialsFusedLaunchC(1u, D41_HIDDEN_SLICE, D41Grid1(blks), stream, &desc, s->moe_received, stride, rows);
			else (void)D41SharedPartialsFusedLaunchC(8u, D41_HIDDEN_SLICE, D41Grid2(blks, (rows + 7u) / 8u), stream, &desc, s->moe_received, stride, rows);
			return D41Launched();
		}
	}
	if ( any_deq != 0u ) (void)D41SharedDequantAllLaunchC(D41Grid3(D41Blocks(D41_SHARED_SLICE_MAX / 8u), rows, count), stream, s->moe_received, s->shared_act, rows, stride, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE);
	if ( any_deq == 0u && count == 4u && (rows <= 16u || s->row_invariant != 0u) )
	{
		D41MxBatchDesc desc; memset(&desc, 0, sizeof(desc)); uint32_t ok = 1u;
		for ( uint32_t src = 0u; src < count; ++src )
		{
			const uint8_t *c = (const uint8_t *)(s->moe_received + (uint64_t)src * stride);
			uint16_t *part = s->shared_out + (uint64_t)src * rows * D41_HIDDEN_SLICE;
			D41SharedSlice(src, &first, &width);
			const D41Mx sm = { (uint8_t *)c, (uint8_t *)c + (uint64_t)rows * width, s->mx.grid };
			if ( D41MxSmallReady(&sm, &l->sh_w2_part[src], part, rows, width, D41_HIDDEN_SLICE) == 0u ) ok = 0u;
			D41MxBatchSet(&desc, src, &sm, &l->sh_w2_part[src], part, width, D41_HIDDEN_SLICE, D41_HIDDEN_SLICE, 0u);
		}
		if ( ok != 0u )
		{
			for ( uint32_t src = 0u; src < count; ++src ) LmWeightPrefetchNote(stream, l->sh_w2_part[src].weight, (uint64_t)D41_HIDDEN_SLICE * desc.in_dim[src]);
			if ( D41LaunchMxBatch(desc, count, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return D41Launched();
		}
	}
	for ( uint32_t src = 0u; src < count; ++src )
	{
		const uint8_t *c = (const uint8_t *)(s->moe_received + (uint64_t)src * stride);
		uint16_t *part = s->shared_out + (uint64_t)src * rows * D41_HIDDEN_SLICE;
		D41SharedSlice(src, &first, &width);
		int32_t ok;
		if ( D41MxReady(&s->mx, rows, width, s->row_invariant) != 0u )
		{
			const D41Mx sm = { (uint8_t *)c, (uint8_t *)c + (uint64_t)rows * width, s->mx.grid };
			ok = D41LinearMx(&l->sh_w2_part[src], &sm, part, rows, width, D41_HIDDEN_SLICE, sms, stream);
		}
		else ok = D41Linear(&l->sh_w2_part[src], s->shared_act + (uint64_t)first * rows, part, rows, width, D41_HIDDEN_SLICE, sms, s->row_invariant, (const D41Mx *)0, stream);
		if ( ok != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41Launched();
}
static uint32_t D41Exchanges(const D41ModelState *s)
{ return D41_ROWS && s->own_rows >= 64u && s->dump == 0 && s->row_invariant == 0u && s->exchange_totals_host != 0 && s->counts_ready != 0 && s->owner_host != 0 ? 1u : 0u; }
static int32_t D41SharedUp(D41ModelState *s, const D41Layer *l, uint32_t rows, uint32_t sms, uint32_t use_mx, SparkGpuStream stream)
{
	if ( use_mx != 0u )
		return D41LinearPairMxEx(&l->sh_w1, &l->sh_w3, &s->mx, s->shared_gate, s->shared_up, rows, D41_HIDDEN, s->shared_width, s->shared_width, sms, stream, 0, 0, 0, 0u, s->row_invariant);
	const uint32_t own = s->own_rows;
	if ( own != 0u && D41MxReady(&s->mx, rows, D41_HIDDEN, s->row_invariant) != 0u )
	{
		const uint64_t seg = (uint64_t)own * D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t);
		for ( uint32_t src = 0u; src < D41_TP; ++src )
		{
			const uint8_t *c = (const uint8_t *)s->moe_received + src * seg;
			const uint64_t f = (uint64_t)src * own * s->shared_width;
			if ( D41MxGemmDense(c, c + (uint64_t)own * D41_HIDDEN, l->sh_w1.weight, l->sh_w1.scale, s->shared_gate + f, own, D41_HIDDEN, s->shared_width, 0u, 0u, sms, stream) != LM_LAUNCH_OK ||
				D41MxGemmDense(c, c + (uint64_t)own * D41_HIDDEN, l->sh_w3.weight, l->sh_w3.scale, s->shared_up + f, own, D41_HIDDEN, s->shared_width, 0u, 0u, sms, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		return LM_LAUNCH_OK;
	}
	return D41LinearPair(&l->sh_w1, &l->sh_w3, s->xq, s->shared_gate, s->shared_up, rows, D41_HIDDEN, s->shared_width, s->shared_width, sms, s->row_invariant, &s->mx, stream);
}
static SparkStatus D41ExchangeReturn(D41ModelState *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t own = s->own_rows, first = s->own_first, live = first < step->rows ? (step->rows - first < own ? step->rows - first : own) : 0u;
	SparkStatus st = D41Round(s, stream, ALL_TO_ALL, s->exchange_rows, D41_HIDDEN, s->moe_final, s->partial);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->exchange_direct != 0u )
	{
		if ( SparkGpuStreamWaitEvent(stream, s->shared_join, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41DirectFinishLaunchC(D41_TP, D41Grid2(D41Blocks(D41_HIDDEN / 8u), own), stream, s->partial, s->exchange_slot, s->shared_out, live, D41_HIDDEN, s->own_out);
		return D41Launched();
	}
	if ( s->moe_rows != 0u ) (void)D41ShuffleSumLaunchC(D41_TP, D41Grid2(D41Blocks(D41_HIDDEN / 8u), s->moe_rows), stream, s->partial, s->exchange_slot, s->shuffle_received.first, s->shuffle_rows, D41_HIDDEN, s->moe_send);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_TO_ALL, s->shuffle_rows, D41_HIDDEN, s->moe_send, s->moe_received);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( SparkGpuStreamWaitEvent(stream, s->shared_join, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ShuffleFinishLaunchC(D41Grid2(D41Blocks(D41_HIDDEN / 8u), own), stream, s->moe_received, s->shared_out, live, first, D41_TP, s->shuffle_rows, D41_HIDDEN, s->own_out);
	return D41Launched();
}
static SparkStatus D41MoeExchanged(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t index = (uint32_t)(l - s->layers), held = D41HasBackupLayer(index) != 0u && s->backup_cells != 0 ? 1u : 0u;
	const uint32_t copies = held != 0u ? D41BackupCopies(index) : 0u, groups = D41_LOCAL_EXPERTS + copies * D41_LOCAL_EXPERTS;
	const uint32_t rows = s->exchange_live, routes = rows * D41_TOPK;
	uint16_t *gu = s->expert_slice; uint8_t *codes = (uint8_t *)s->expert_act;
	if ( rows == 0u ) return D41ExchangeReturn(s, step, stream);
	(void)D41RouteLocalLaunchC(D41Grid1((routes + 255u) / 256u), stream, s->route_expert, s->route_weight, s->route_global, routes, s->expert_group + (uint64_t)index * D41_EXPERTS, D41_LOCAL_EXPERTS, groups, D41_EXPERTS);
	if ( LmRouteBuildC(held != 0u ? D41_HELD_EXPERTS + 1u : D41_LOCAL_EXPERTS + 1u, s->route_expert, rows, routes, D41_TOPK, s->group_row_offset, s->route_packed_row, s->route_source_token, 2u * D41_MOE_INTER, D41_HIDDEN, D41_GEMM_TILE_N, D41_GEMM_TILE_N, s->tile_prefix_up, s->tile_prefix_down, stream) != LM_LAUNCH_OK ||
		LmPackedRouteWeightLaunch(s->route_packed_row, s->route_weight, s->packed_weight, routes, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41FinalizeMapLaunchC(D41_TP, D41Grid1((rows + 255u) / 256u), stream, s->route_expert, s->route_packed_row, s->exchange_received.first, s->exchange_rows, D41_TOPK, groups, rows, D41_CELL_MX_MAPPED, s->route_output_row);
	(void)D41RecordPlaceLaunchC(D41_TP, D41Grid1((routes + 255u) / 256u), stream, s->route_source_token, routes, s->exchange_received.first, s->exchange_rows);
	D41CellMxCodes recv = D41CellMxPacked((const uint8_t *)s->moe_received, (const uint8_t *)s->moe_received + D41_HIDDEN, D41_HIDDEN);
	recv.code_stride = recv.scale_stride = (uint64_t)D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t);
	D41CellMxCodes down = D41CellMxPacked(codes, codes + (uint64_t)routes * D41_MOE_INTER, D41_MOE_INTER);
	down.output_rows = s->route_output_row; down.mapped_output = s->moe_final;
	if ( D41Launched() != SPARK_STATUS_OK ||
		D41CellMxExpertsSplitC(l->e_w13_cells, held != 0u ? l->e_w13_backup : (const uint8_t *)0, held != 0u ? D41_LOCAL_EXPERTS : 0u, &recv, gu, s->group_row_offset, s->route_source_token, groups, routes, 0u, D41_HIDDEN, 2u * D41_MOE_INTER, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExpertActLaunchC(D41Grid2(D41Blocks(D41_MOE_INTER / 8u), routes < D41_ACT_BLOCKS ? routes : D41_ACT_BLOCKS), stream, gu, s->packed_weight, s->group_row_offset, groups, codes, (uint16_t *)0, routes, D41_MOE_INTER, D41_SWIGLU_LIMIT);
	if ( D41Launched() != SPARK_STATUS_OK ||
		D41CellMxExpertsSplitC(l->e_w2_cells, held != 0u ? l->e_w2_backup : (const uint8_t *)0, held != 0u ? D41_LOCAL_EXPERTS : 0u, &down, s->expert_slice, s->group_row_offset, (const uint32_t *)0, groups, routes, 1u, D41_MOE_INTER, D41_HIDDEN, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExchangeFinalizeLaunchC(D41_TP, D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), stream, s->expert_slice, s->route_packed_row, s->route_expert, s->exchange_received.first, s->exchange_rows, D41_TOPK, groups, D41_HIDDEN, 1u, s->moe_final);
	const SparkStatus st = D41Launched();
	return st != SPARK_STATUS_OK ? st : D41ExchangeReturn(s, step, stream);
}
static uint32_t D41RoutesFuse(const D41ModelState *s, uint32_t rows) { return s->own_rows == 0u && s->dump == 0 && rows >= 1u && rows <= D41FusedRouteRows ? 1u : 0u; }
static int32_t D41FusedRoutes(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, uint32_t rows, SparkGpuStream stream)
{
	const D41FusedRouteArguments f = { s->router_logits, l->router_bias, s->expert_group + (uint64_t)(l - s->layers) * D41_EXPERTS, s->route_expert, s->route_weight, s->route_global, s->group_row_offset, s->route_packed_row, s->route_source_token, s->tile_prefix_up, s->tile_prefix_down, s->packed_weight, step->route_fault, s->route_counters, 0u, (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N };
	return D41FusedRouteLaunch(&f, rows, stream);
}
#if D41_HELD_EXPERTS + 1u <= 96u
static SparkStatus D41LaunchFusedRouterBalance(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, uint32_t index, uint32_t copies, uint32_t rows, uint32_t bal_ri, uint32_t act_groups, SparkGpuStream stream)
{
	const uint32_t mr = rows == 1u ? 1u : rows <= 4u ? 4u : rows <= 8u ? 8u : 12u;
	LmWeightPrefetchNote(stream, l->router, (uint64_t)D41_EXPERTS * D41_HIDDEN * sizeof(uint16_t));
	(void)D41FusedRouterBalanceLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, mr, D41Grid1(D41_EXPERTS), stream, l->router, s->x, s->router_logits, l->router_bias, D41_ROUTE_SCALE, step->route_fault, s->route_expert, s->route_weight, s->route_global, rows, s->base.tp_rank, copies, bal_ri, s->expert_owner + (uint64_t)index * D41_EXPERTS, s->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS, s->expert_group + (uint64_t)index * D41_EXPERTS, s->group_row_offset, s->route_packed_row, s->route_source_token, (uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_HELD_EXPERTS + 1u), (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up, act_groups != 0u ? act_groups : (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, act_groups != 0u ? (uint32_t *)0 : s->tile_prefix_down, s->packed_weight, s->route_counters, (const uint32_t *)0);
	return D41Launched();
}
#endif
static int32_t D41MoeWholeSplitW13(D41ModelState *s, const D41Layer *l, uint16_t *gu, uint32_t bal, uint32_t groups, uint32_t routes, uint32_t fast_dir, SparkGpuStream stream)
{
#if D41_ROWS
	if ( fast_dir != 0u )
	{
		const uint32_t ma = routes < groups ? routes : groups;
		if ( fast_dir == 1u ) (void)D41CompactActiveExpertsLaunchC(D41_HELD_EXPERTS, D41Grid1(1u), stream, s->group_row_offset, s->tile_prefix_up, groups);
		return D41CellMxSplitW13DirectLaunchC(1u, D41_HELD_EXPERTS, D41_HIDDEN, 2u * D41_MOE_INTER, D41Grid1(ma * ((2u * D41_MOE_INTER) / 64u)), stream, l->e_w13_cells, bal != 0u ? l->e_w13_backup : (const uint8_t *)0, bal != 0u ? D41_LOCAL_EXPERTS : 0u, s->mx.codes, s->mx.scales, gu, s->group_row_offset, s->route_source_token, s->tile_prefix_up, routes) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	(void)fast_dir;
	const D41CellMxCodes mx = D41CellMxPacked(s->mx.codes, s->mx.scales, D41_HIDDEN);
	return D41CellMxExpertsSplitC(l->e_w13_cells, bal != 0u ? l->e_w13_backup : (const uint8_t *)0, bal != 0u ? D41_LOCAL_EXPERTS : 0u, &mx, gu, s->group_row_offset, s->route_source_token, groups, (routes + D41_TP - 1u) / D41_TP, 0u, D41_HIDDEN, 2u * D41_MOE_INTER, stream);
}
static int32_t D41MoeWholeSplitW2(D41ModelState *s, const D41Layer *l, const uint8_t *codes, uint32_t bal, uint32_t groups, uint32_t routes, uint32_t fast_dir, SparkGpuStream stream)
{
#if D41_ROWS
	if ( fast_dir != 0u )
	{
		const uint32_t ma = routes < groups ? routes : groups;
		return D41CellMxSplitW2DirectLaunchC(D41_HELD_EXPERTS, D41_MOE_INTER, D41_HIDDEN, D41Grid1(ma * (D41_HIDDEN / 64u)), stream, l->e_w2_cells, bal != 0u ? l->e_w2_backup : (const uint8_t *)0, bal != 0u ? D41_LOCAL_EXPERTS : 0u, codes, codes + (uint64_t)routes * D41_MOE_INTER, s->expert_slice, s->group_row_offset, s->tile_prefix_up, routes) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	(void)fast_dir;
	const D41CellMxCodes mx = D41CellMxPacked(codes, codes + (uint64_t)routes * D41_MOE_INTER, D41_MOE_INTER);
	return D41CellMxExpertsSplitC(l->e_w2_cells, bal != 0u ? l->e_w2_backup : (const uint8_t *)0, bal != 0u ? D41_LOCAL_EXPERTS : 0u, &mx, s->expert_slice, s->group_row_offset, (const uint32_t *)0, groups, (routes + D41_TP - 1u) / D41_TP, 1u, D41_MOE_INTER, D41_HIDDEN, stream);
}
static SparkStatus D41LaunchFusedRouterPacked(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, uint32_t rows, uint32_t *active_out, SparkGpuStream stream)
{
	const uint32_t mr = rows == 1u ? 1u : rows <= 4u ? 4u : 8u;
	LmWeightPrefetchNote(stream, l->router, (uint64_t)D41_EXPERTS * D41_HIDDEN * sizeof(uint16_t));
	(void)D41FusedRouterPackedLaunchC(mr, D41Grid1(D41_EXPERTS), stream, l->router, s->x, s->router_logits, l->router_bias, D41_ROUTE_SCALE, step->route_fault, s->route_expert, s->route_weight, s->group_row_offset, s->route_packed_row, s->route_source_token, (uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_EXPERTS), (2u * D41_EXPERT_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up, (D41_HIDDEN_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_down, s->packed_weight, rows, s->route_counters, (const uint32_t *)0, active_out);
	return D41Launched();
}
static SparkStatus D41FillBackups(D41ModelState *s, const D41Layer *l, SparkGpuStream stream);
static SparkStatus D41MoeWhole(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( D41Exchanges(s) != 0u ) return D41MoeExchanged(s, l, step, stream);
	const uint32_t rows = step->rows, sms = step->multiprocessors, routes = rows * D41_TOPK, index = (uint32_t)(l - s->layers);
	if ( D41_ROWS && s->own_rows == 0u && s->dump == 0 && D41HasBackupLayer(index) != 0u && s->backup_cells != 0 && ((s->backup_filled >> index) & 1u) == 0u )
	{
		const uint64_t rb = (uint64_t)D41_HIDDEN * sizeof(uint16_t), pb = (uint64_t)D41_BACKUP_PAIR * ((s->backup_group13 + s->backup_group2 + rb - 1u) / rb) * rb;
		SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
		if ( pb <= (uint64_t)s->base.max_rows * D41_MOE_ROW_ELEMENTS * sizeof(uint16_t) && SparkGpuStreamIsCapturing(stream, &cap) == SPARK_GPU_SUCCESS && cap == SPARK_GPU_CAPTURE_STATUS_NONE )
		{
			const SparkStatus filled = D41FillBackups(s, l, stream);
			if ( filled != SPARK_STATUS_OK ) return filled;
		}
	}
	const uint32_t in_mx = s->mx_valid, mx_down = s->dump == 0 && rows > D41_SKINNY_EXPERT_ROWS ? 1u : 0u, split = D41SharedSplitStep(s, rows);
	const uint32_t sb = D41_ROWS ? (rows + D41_TP - 1u) / D41_TP : rows, sf = D41_ROWS ? s->base.tp_rank * sb : 0u;
	const uint32_t sh_rows = split == 0u && sf < rows ? (rows - sf < sb ? rows - sf : sb) : 0u;
	const uint32_t bal = D41_ROWS && s->own_rows == 0u && s->dump == 0 && D41HasBackupLayer(index) != 0u && ((s->backup_filled >> index) & 1u) != 0u && (rows <= D41_SKINNY_EXPERT_ROWS || s->row_invariant != 0u || (in_mx != 0u && mx_down != 0u)) ? 1u : 0u;
	const uint32_t copies = bal != 0u ? D41BackupCopies(index) : 0u, groups = D41_LOCAL_EXPERTS + copies * D41_LOCAL_EXPERTS;
	uint32_t sp_first = 0u, sp_width = 0u; uint16_t *gu = s->expert_slice; uint8_t *codes = (uint8_t *)s->expert_act;
	s->mx_valid = 0u;
	if ( split != 0u ) D41SharedPart(s->base.tp_rank, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, &sp_first, &sp_width);
	if ( D41_ROWS && split == 0u && sh_rows != 0u && sh_rows < rows ) { const uint64_t zb = (uint64_t)rows * D41_HIDDEN * sizeof(uint16_t); if ( SparkGpuMemsetAsync(s->shared_out, 0, zb, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	const uint32_t routed = bal == 0u ? D41RoutesFuse(s, rows) : 0u, bal_ri = s->row_invariant != 0u || rows <= D41_VERIFY_INVARIANT_SEQS ? 1u : 0u;
	const uint32_t fbal = bal != 0u && s->own_rows == 0u && s->dump == 0 && rows <= 256u && D41_HELD_EXPERTS + 1u <= 96u ? 1u : 0u;
	const uint32_t frbal = fbal != 0u && rows <= 12u && (((uintptr_t)l->router | (uintptr_t)s->x) & 15u) == 0u ? 1u : 0u;
	const uint32_t fbal_topk = fbal != 0u && rows <= 8u ? 1u : 0u, fast_r16 = D41_ROWS && s->dump == 0 && (rows <= 16u || s->row_invariant != 0u) ? 1u : 0u;
	const uint32_t act_bal = fbal != 0u && fast_r16 != 0u && in_mx != 0u && mx_down != 0u ? 1u : 0u;
	if ( frbal != 0u )
	{
#if D41_HELD_EXPERTS + 1u <= 96u
		if ( D41LaunchFusedRouterBalance(s, l, step, index, copies, rows, bal_ri, act_bal != 0u ? groups : 0u, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
#endif
	}
	else if ( s->own_rows == 0u && (D41Project(l->router, s->x, 0, s->router_logits, rows, D41_HIDDEN, D41_EXPERTS, sms, s->row_invariant, stream) != LM_LAUNCH_OK ||
		(fbal_topk != 0u ? 0 : routed != 0u ? D41FusedRoutes(s, l, step, rows, stream) != LM_LAUNCH_OK :
		LmTopkRouteLaunchC(rows, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, s->router_logits, D41_EXPERTS, s->route_expert, s->route_weight, l->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS)) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s->dump != 0 )
	{
		const size_t rb = (size_t)routes * sizeof(uint32_t), wb = (size_t)routes * sizeof(float);
		if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(s->dump_routes, s->route_expert, rb, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(s->dump_weights, s->route_weight, wb, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( frbal == 0u )
	{
		if ( fbal != 0u )
		{
#if D41_HELD_EXPERTS + 1u <= 96u
			(void)D41TopkBalanceRouteLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, fbal_topk, D41Grid1(1u), stream, s->router_logits, l->router_bias, D41_ROUTE_SCALE, step->route_fault, s->route_expert, s->route_weight, s->route_global, rows, s->base.tp_rank, copies, bal_ri, s->expert_owner + (uint64_t)index * D41_EXPERTS, s->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS, s->expert_group + (uint64_t)index * D41_EXPERTS, s->group_row_offset, s->route_packed_row, s->route_source_token, (uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_HELD_EXPERTS + 1u), (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up, act_bal != 0u ? groups : (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, act_bal != 0u ? (uint32_t *)0 : s->tile_prefix_down, s->packed_weight);
#endif
		}
		else if ( bal != 0u )
			(void)D41BalanceRouteLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, D41Grid1(1u), stream, s->route_expert, s->route_weight, s->route_global, rows, D41_TOPK, s->base.tp_rank, copies, bal_ri, s->expert_owner + (uint64_t)index * D41_EXPERTS, s->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS, s->expert_group + (uint64_t)index * D41_EXPERTS, s->group_row_offset, s->route_packed_row, s->route_source_token, (uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_HELD_EXPERTS + 1u), (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up, (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_down, s->packed_weight);
		else if ( routed == 0u )
		{
			(void)D41RouteLocalLaunchC(D41Grid1((routes + 255u) / 256u), stream, s->route_expert, s->route_weight, s->route_global, routes, s->expert_group + (uint64_t)index * D41_EXPERTS, D41_LOCAL_EXPERTS, D41_LOCAL_EXPERTS, D41_EXPERTS);
			if ( LmRouteBuildC(D41_LOCAL_EXPERTS + 1u, s->route_expert, rows, routes, D41_TOPK, s->group_row_offset, s->route_packed_row, s->route_source_token, 2u * D41_MOE_INTER, D41_HIDDEN, D41_GEMM_TILE_N, D41_GEMM_TILE_N, s->tile_prefix_up, s->tile_prefix_down, stream) != LM_LAUNCH_OK ||
				LmPackedRouteWeightLaunch(s->route_packed_row, s->route_weight, s->packed_weight, routes, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	const uint32_t sp_mx = split != 0u && in_mx != 0u && D41MxReady(&s->mx, rows, sp_width, s->row_invariant) != 0u ? 1u : 0u;
	const uint32_t sh_mx = sh_rows != 0u && D41MxReady(&s->mx, sh_rows, s->shared_width, s->row_invariant) != 0u ? 1u : 0u;
	D41Mx sh_in = { s->mx.codes + (uint64_t)sf * D41_HIDDEN, s->mx.scales + (uint64_t)sf * (D41_HIDDEN / D41_FP8_BLOCK), s->mx.grid };
	if ( (in_mx != 0u && mx_down != 0u ? D41MoeWholeSplitW13(s, l, gu, bal, groups, routes, fast_r16 + act_bal, stream) :
			D41ExpertsSplit(l->e_w13_cells, s->xq, gu, s, rows, routes, 0u, D41_HIDDEN, 2u * D41_MOE_INTER, groups, stream, bal != 0u ? l->e_w13_backup : (const uint8_t *)0, D41_LOCAL_EXPERTS)) != LM_LAUNCH_OK ||
		(split != 0u ? (sp_mx != 0u ? D41LinearPairMxEx(&l->sh_w1_split, &l->sh_w3_split, &s->mx, s->shared_gate, s->shared_up, rows, D41_HIDDEN, sp_width, sp_width, sms, stream, 0, 0, 0, 0u, s->row_invariant) :
			D41LinearPair(&l->sh_w1_split, &l->sh_w3_split, s->xq, s->shared_gate, s->shared_up, rows, D41_HIDDEN, sp_width, sp_width, sms, s->row_invariant, (const D41Mx *)0, stream)) != LM_LAUNCH_OK :
		D41_ROWS ? sh_rows != 0u && (in_mx != 0u ? D41LinearPairMxEx(&l->sh_w1, &l->sh_w3, &sh_in, s->shared_gate, s->shared_up, sh_rows, D41_HIDDEN, s->shared_width, s->shared_width, sms, stream, 0, 0, 0, 0u, s->row_invariant) :
			D41LinearPair(&l->sh_w1, &l->sh_w3, s->xq + (uint64_t)sf * D41_HIDDEN, s->shared_gate, s->shared_up, sh_rows, D41_HIDDEN, s->shared_width, s->shared_width, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK :
			D41SharedUp(s, l, rows, sms, in_mx, stream) != LM_LAUNCH_OK) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExpertActLaunchC(D41Grid2(D41Blocks(D41_MOE_INTER / 8u), routes < D41_ACT_BLOCKS ? routes : D41_ACT_BLOCKS), stream, gu, s->packed_weight, s->group_row_offset, groups, codes, mx_down != 0u ? (uint16_t *)0 : s->expert_act, routes, D41_MOE_INTER, D41_SWIGLU_LIMIT);
	if ( sp_mx != 0u ) (void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(sp_width / 8u), rows), stream, s->shared_gate, s->shared_up, s->mx.codes, s->mx.scales, sp_width, D41_SWIGLU_LIMIT);
	else if ( split != 0u ) (void)D41SwigluQdqRowsLaunchC(D41Grid2(D41Blocks(sp_width / 8u), rows), stream, s->shared_gate, s->shared_up, s->shared_act, sp_width, D41_SWIGLU_LIMIT);
	else if ( sh_rows != 0u && sh_mx != 0u ) (void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(s->shared_width / 8u), sh_rows), stream, s->shared_gate, s->shared_up, s->mx.codes, s->mx.scales, s->shared_width, D41_SWIGLU_LIMIT);
	else if ( sh_rows != 0u ) (void)D41SwigluRowsLaunchC(D41Grid2(D41Blocks(s->shared_width), sh_rows), stream, s->shared_gate, s->shared_up, s->shared_act, s->shared_width, D41_SWIGLU_LIMIT);
	SparkStatus st = D41Launched();
	if ( st != SPARK_STATUS_OK ) return st;
	if ( split != 0u && (sp_mx != 0u ? D41LinearMxF32(&l->sh_w2_split, &s->mx, (float *)s->shared_out, rows, sp_width, D41_HIDDEN, stream, s->row_invariant) :
		D41LinearF32(&l->sh_w2_split, s->shared_act, (float *)s->shared_out, rows, sp_width, D41_HIDDEN, s->row_invariant, stream)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (sh_rows != 0u && (sh_mx != 0u ? D41LinearMxEx(&l->sh_w2, &s->mx, s->shared_out + (uint64_t)sf * D41_HIDDEN, sh_rows, s->shared_width, D41_HIDDEN, sms, stream, 0u, 0u, 0, 0, 0, 0u, s->row_invariant) :
		D41QdqLinear(&l->sh_w2, s->shared_act, s->shared_out + (uint64_t)sf * D41_HIDDEN, sh_rows, s->shared_width, D41_HIDDEN, sms, s->row_invariant, &s->mx, stream)) != LM_LAUNCH_OK) ||
		(mx_down != 0u ? D41MoeWholeSplitW2(s, l, codes, bal, groups, routes, in_mx != 0u ? fast_r16 : 0u, stream) :
		D41ExpertsSplit(l->e_w2_cells, s->expert_act, s->expert_slice, s, rows, routes, 1u, D41_MOE_INTER, D41_HIDDEN, groups, stream, bal != 0u ? l->e_w2_backup : (const uint8_t *)0, D41_LOCAL_EXPERTS)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( split != 0u )
	{
		if ( D41_TP >= 8u && s->dump == 0 )
		{
			(void)D41MoeFinalizeF32ToBf16LaunchC(D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), stream, s->expert_slice, s->route_packed_row, s->route_expert, (const float *)s->shared_out, s->moe_final, D41_TOPK, groups, D41_HIDDEN);
			st = D41Launched();
			return st != SPARK_STATUS_OK ? st : D41HcRoundEx(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, s->moe_final, s->partial, 1u, 0u);
		}
		float *part = (float *)s->moe_final;
		(void)D41MoeFinalizeF32LaunchC(D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), stream, s->expert_slice, s->route_packed_row, s->route_expert, (const float *)s->shared_out, part, D41_TOPK, groups, D41_HIDDEN);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, 2u * rows, D41_HIDDEN, part, s->moe_gathered);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( s->dump == 0 ) { s->post_mode = 2u; return SPARK_STATUS_OK; }
		(void)D41SumSourcesF32LaunchC(D41Grid1(D41Blocks((uint64_t)rows * D41_HIDDEN / 8u)), stream, (const float *)s->moe_gathered, s->partial, (uint64_t)rows * D41_HIDDEN, D41_TP);
		return D41Launched();
	}
	if ( LmMoeLocalFinalizeLaunch(s->expert_slice, s->route_packed_row, s->route_expert, sh_rows != 0u ? s->shared_out : (const uint16_t *)0, s->moe_final, rows, D41_TOPK, groups, D41_HIDDEN, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = D41Launched();
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->own_rows != 0u )
	{
		D41PadZeroBf16(s->moe_final + (uint64_t)rows * D41_HIDDEN, s->own_pad, D41_HIDDEN, stream);
		return D41Round(s, stream, REDUCE_SCATTER_SUM_BF16, s->own_rows * D41_TP, 0u, s->moe_final, s->own_out);
	}
	if ( rows > D41_OWN_ROWS_MIN || (D41_TP >= 8u && rows > D41_VERIFY_INVARIANT_SEQS) )
		return D41HcRoundEx(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, s->moe_final, s->partial, 1u, 0u);
	st = D41Round(s, stream, ALL_GATHER, rows, D41_HIDDEN, s->moe_final, s->moe_gathered);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->dump == 0 ) { s->post_mode = 3u; return SPARK_STATUS_OK; }
	(void)D41SumGatheredLaunchC(D41Grid1(D41Blocks((uint64_t)rows * D41_HIDDEN / 8u)), stream, s->moe_gathered, s->partial, (uint64_t)rows * D41_HIDDEN, D41_TP);
	return D41Launched();
}
static SparkStatus D41Moe(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( s->moe_whole != 0u ) return D41MoeWhole(s, l, step, stream);
	const uint32_t rows = step->rows, sms = step->multiprocessors, routes = rows * D41_TOPK;
	const uint64_t stride = (uint64_t)rows * D41_MOE_ROW_ELEMENTS, sh_off = (uint64_t)routes * D41_MOE_ROUTE_ELEMENTS, rbase = (uint64_t)rows * D41_MOE_SHARED_ELEMENTS;
	const uint32_t dir_ok = s->dump == 0 && rows >= (D41_MOE_CODES != 0u ? 1u : 2u) && (rows <= (D41_MOE_CODES != 0u ? 12u : 16u) || s->row_invariant != 0u) ? 1u : 0u;
	const uint32_t wc13 = D41_MOE_CODES != 0u && (2u * D41_EXPERT_SLICE) % 128u == 0u ? 3u : 1u, bw13 = wc13 == 3u ? 128u : 64u;
	const uint32_t ftp4_w13 = dir_ok != 0u && (2u * D41_EXPERT_SLICE) % 16u == 0u && D41_HIDDEN % 128u == 0u && (D41_MOE_CODES == 0u || (D41_TP == 4u && D41_SHARED_ROUTED != 0u && wc13 == 3u)) ? 1u : 0u;
	const uint32_t ftp4_w2 = dir_ok != 0u && D41_MOE_INTER % 128u == 0u && (D41_MOE_CODES != 0u ? (D41_TP == 4u && D41_SHARED_ROUTED != 0u && D41_HIDDEN_SLICE % 128u == 0u) : (D41_HIDDEN_SLICE % 16u == 0u)) ? 1u : 0u, need_act = ftp4_w13 | ftp4_w2;
	const uint32_t f_route = s->own_rows == 0u && s->dump == 0 && rows <= 16u && D41_EXPERTS <= 512u ? 1u : 0u;
	const uint32_t f_router = f_route != 0u && rows <= 8u && (((uintptr_t)l->router | (uintptr_t)s->x) & 15u) == 0u ? 1u : 0u;
	if ( f_router != 0u )
	{
		if ( D41LaunchFusedRouterPacked(s, l, step, rows, need_act != 0u ? s->tile_prefix_up : (uint32_t *)0, stream) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( s->own_rows == 0u && D41Project(l->router, s->x, 0, s->router_logits, rows, D41_HIDDEN, D41_EXPERTS, sms, s->row_invariant, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( f_route != 0u )
		{
			(void)D41TopkRoutePackedLaunchC(D41Grid1(1u), stream, s->router_logits, l->router_bias, D41_ROUTE_SCALE, step->route_fault, s->route_expert, s->route_weight, s->group_row_offset, s->route_packed_row, s->route_source_token, (uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_EXPERTS), (2u * D41_EXPERT_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up, (D41_HIDDEN_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_down, s->packed_weight, rows, (const uint32_t *)0, need_act != 0u ? s->tile_prefix_up : (uint32_t *)0);
			if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( s->own_rows == 0u && LmTopkRouteLaunchC(rows, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, s->router_logits, D41_EXPERTS, s->route_expert, s->route_weight, l->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( s->dump != 0 )
			{
				const size_t rb = (size_t)routes * sizeof(uint32_t), wb = (size_t)routes * sizeof(float);
				if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
					SparkGpuMemcpy(s->dump_routes, s->route_expert, rb, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
					SparkGpuMemcpy(s->dump_weights, s->route_weight, wb, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
			if ( LmRouteBuildC(D41_EXPERTS, s->route_expert, rows, routes, D41_TOPK, s->group_row_offset, s->route_packed_row, s->route_source_token, 2u * D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_GEMM_TILE_N, D41_GEMM_TILE_N, s->tile_prefix_up, s->tile_prefix_down, stream) != LM_LAUNCH_OK ||
				LmPackedRouteWeightLaunch(s->route_packed_row, s->route_weight, s->packed_weight, routes, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	const uint32_t in_mx = s->mx_valid, mx_up = in_mx != 0u && s->dump == 0 && rows > D41_SKINNY_EXPERT_ROWS ? 1u : 0u;
	s->mx_valid = 0u;
	if ( need_act != 0u && f_route == 0u ) (void)D41CompactActiveExpertsLaunchC(D41_EXPERTS, D41Grid1(1u), stream, s->group_row_offset, s->tile_prefix_up, D41_EXPERTS);
	if ( ftp4_w13 != 0u && mx_up != 0u )
	{
		const uint32_t ma = routes < D41_EXPERTS ? routes : D41_EXPERTS;
		if ( D41CellMxW13DirectLaunchC(wc13, D41_EXPERTS, D41_HIDDEN, 2u * D41_EXPERT_SLICE, D41Grid1(ma * ((2u * D41_EXPERT_SLICE + bw13 - 1u) / bw13)), stream, l->e_w13_cells, s->mx.codes, s->mx.scales, s->expert_gate_up, s->group_row_offset, s->route_source_token, s->tile_prefix_up, routes) != SPARK_GPU_SUCCESS ||
			D41SharedUp(s, l, rows, sms, in_mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( (mx_up != 0u ? D41CellMxExperts(l->e_w13_cells, s->mx.codes, s->mx.scales, s->expert_gate_up, s->group_row_offset, s->route_source_token, D41_EXPERTS, routes, 0u, D41_HIDDEN, 2u * D41_EXPERT_SLICE, stream) :
			D41ExpertsSplit(l->e_w13_cells, s->xq, s->expert_gate_up, s, rows, routes, 0u, D41_HIDDEN, 2u * D41_EXPERT_SLICE, D41_EXPERTS, stream, 0, 0u)) != LM_LAUNCH_OK ||
		D41SharedUp(s, l, rows, sms, in_mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( D41_SHARED_ROUTED != 0u ) (void)D41SharedSendLaunchC(D41Grid2(D41Blocks(s->shared_width / 8u), rows), stream, s->shared_gate, s->shared_up, s->moe_send, rows, s->shared_width, D41_TP, stride, D41_SWIGLU_LIMIT);
	else if ( D41MxReady(&s->mx, rows, s->shared_width, s->row_invariant) != 0u )
	{
		(void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(s->shared_width / 8u), rows), stream, s->shared_gate, s->shared_up, s->mx.codes, s->mx.scales, s->shared_width, D41_SWIGLU_LIMIT);
		if ( D41LinearMxEx(&l->sh_w2, &s->mx, s->shared_out, rows, s->shared_width, D41_HIDDEN, sms, stream, 0u, 0u, 0, 0, 0, 0u, s->row_invariant) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		(void)D41SwigluRowsLaunchC(D41Grid2(D41Blocks(s->shared_width), rows), stream, s->shared_gate, s->shared_up, s->shared_act, s->shared_width, D41_SWIGLU_LIMIT);
		if ( D41QdqLinear(&l->sh_w2, s->shared_act, s->shared_out, rows, s->shared_width, D41_HIDDEN, sms, s->row_invariant, &s->mx, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( D41_SHARED_ROUTED != 0u || routes >= 48u )
		(void)D41MoeSendVecLaunchC(D41ItemGridC(D41Blocks((D41_SHARED_ROUTED != 0u ? D41_EXPERT_SLICE : D41_HIDDEN) / 8u), routes + (D41_SHARED_ROUTED != 0u ? 0u : rows)), stream, s->expert_gate_up, s->packed_weight, s->shared_out, s->moe_send + rbase, routes, D41_SHARED_ROUTED != 0u ? 0u : rows, D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_TP, stride, D41_SWIGLU_LIMIT, D41_MOE_ROUTE_ELEMENTS, D41_MOE_CODES);
	else
		(void)D41MoeSendLaunchC(D41ItemGridC(D41Blocks(D41_SHARED_ROUTED != 0u ? D41_EXPERT_SLICE : D41_HIDDEN), routes + (D41_SHARED_ROUTED != 0u ? 0u : rows)), stream, s->expert_gate_up, s->packed_weight, s->shared_out, s->moe_send + rbase, routes, D41_SHARED_ROUTED != 0u ? 0u : rows, D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_TP, stride, D41_SWIGLU_LIMIT, D41_MOE_ROUTE_ELEMENTS, D41_MOE_CODES);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_TO_ALL, rows, D41_MOE_ROW_ELEMENTS, s->moe_send, s->moe_received);
	if ( st != SPARK_STATUS_OK ) return st;
	const uint32_t mx_down = s->dump == 0 && rows > D41_SKINNY_EXPERT_ROWS ? 1u : 0u;
	const uint8_t *dc = (const uint8_t *)s->expert_act;
	if ( D41_MOE_CODES != 0u && D41_SHARED_ROUTED != 0u && ftp4_w2 != 0u )
	{
		const uint32_t ma = routes < D41_EXPERTS ? routes : D41_EXPERTS;
		if ( D41CellMxW2DirectLaunchC(3u, D41_EXPERTS, D41_EXPERT_SLICE, D41_MOE_INTER, D41_HIDDEN_SLICE, D41Grid1(ma * (D41_HIDDEN_SLICE / 128u)), stream, l->e_w2_cells, s->moe_received + rbase, s->expert_slice, s->group_row_offset, s->tile_prefix_up, routes, stride) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t ma = routes < D41_EXPERTS ? routes : D41_EXPERTS;
		if ( mx_down != 0u && D41_MOE_CODES != 0u ) (void)D41ActAssembleCodesLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 16u + D41_MOE_INTER / (2u * D41_FP8_BLOCK)), routes), stream, s->moe_received + rbase, (uint8_t *)s->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes);
		else if ( mx_down != 0u ) (void)D41ActAssembleMxLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 8u), routes), stream, s->moe_received + rbase, (uint8_t *)s->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes);
		else if ( routes >= 48u ) (void)D41ActAssembleQdqVecLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 8u), routes), stream, s->moe_received + rbase, s->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes, D41_MOE_CODES);
		else (void)D41ActAssembleQdqLaunchC(D41ItemGridC(D41_MOE_INTER / D41_THREADS, routes), stream, s->moe_received + rbase, s->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes, D41_MOE_CODES);
		if ( (mx_down != 0u && ftp4_w2 != 0u && D41_MOE_CODES == 0u ? (D41CellMxSplitW2DirectLaunchC(D41_EXPERTS, D41_MOE_INTER, D41_HIDDEN_SLICE, D41Grid1(ma * ((D41_HIDDEN_SLICE + 63u) / 64u)), stream, l->e_w2_cells, (const uint8_t *)0, 0u, dc, dc + (uint64_t)routes * D41_MOE_INTER, s->expert_slice, s->group_row_offset, s->tile_prefix_up, routes) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH) :
			mx_down != 0u ? D41CellMxExperts(l->e_w2_cells, dc, dc + (uint64_t)routes * D41_MOE_INTER, s->expert_slice, s->group_row_offset, (const uint32_t *)0, D41_EXPERTS, routes, 1u, D41_MOE_INTER, D41_HIDDEN_SLICE, stream) :
			D41ExpertsSplit(l->e_w2_cells, s->expert_act, s->expert_slice, s, rows, routes, 1u, D41_MOE_INTER, D41_HIDDEN_SLICE, D41_EXPERTS, stream, 0, 0u)) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( D41_SHARED_ROUTED != 0u ) { st = D41SharedPartials(s, l, rows, stride, sms, stream); if ( st != SPARK_STATUS_OK ) return st; }
	(void)D41FinalizeSliceLaunchC(D41Grid2(D41Blocks(D41_HIDDEN_SLICE / 8u), rows), stream, s->expert_slice, s->moe_received, s->route_expert, s->route_packed_row, s->moe_final, D41_TOPK, D41_LOCAL_EXPERTS, D41_TP, D41_HIDDEN_SLICE, stride, sh_off, D41_SHARED_ROUTED != 0u ? s->shared_out : (const uint16_t *)0);
	st = D41Launched();
	if ( s->dump != 0 && step->rows < 64u && st == SPARK_STATUS_OK )
	{
		const struct { uint32_t kind, r, w; const uint16_t *p; } ds[6] = {
			{ 8u, routes, 2u * D41_EXPERT_SLICE, s->expert_gate_up }, { 10u, routes, D41_MOE_INTER, s->expert_act },
			{ 6u, routes, D41_HIDDEN_SLICE, s->expert_slice }, { 11u, 1u, 2u * routes, (const uint16_t *)s->route_packed_row },
			{ 12u, 1u, 2u * routes, (const uint16_t *)s->route_expert }, { 13u, 1u, 2u * routes, (const uint16_t *)s->packed_weight }
		};
		for ( uint32_t i = 0u; i < 6u && st == SPARK_STATUS_OK; ++i ) st = D41DumpRows(s, 99u, ds[i].kind, ds[i].p, ds[i].r, ds[i].w, stream);
	}
	if ( st == SPARK_STATUS_OK && s->own_rows != 0u )
	{
		D41PadZeroBf16(s->moe_final + (uint64_t)rows * D41_HIDDEN_SLICE, s->own_pad, D41_HIDDEN_SLICE, stream);
		st = D41Round(s, stream, ALL_TO_ALL, s->own_rows, D41_HIDDEN_SLICE, s->moe_final, s->moe_gathered);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( s->dump == 0 ) { s->post_mode = 1u; return SPARK_STATUS_OK; }
		if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_HIDDEN / 8u), s->own_rows, 1u, 0u, 1u, stream, s->moe_gathered, s->own_out, s->own_rows, D41_HIDDEN_SLICE, D41_TP, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return D41Launched();
	}
	if ( st == SPARK_STATUS_OK ) st = D41HcRoundEx(s, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, D41_HIDDEN_SLICE, s->moe_final, rows == 1u ? s->partial : s->moe_gathered, 1u, s->dump == 0 && rows > 1u ? 1u : 0u);
	if ( st != SPARK_STATUS_OK || rows == 1u || s->post_mode == 1u || s->post_mode == 4u ) return st;
	if ( NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_HIDDEN / 8u), rows, 1u, 0u, 1u, stream, s->moe_gathered, s->partial, rows, D41_HIDDEN_SLICE, D41_TP, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41FfnGather(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, uint32_t pre_coded, SparkGpuStream stream)
{
	const uint32_t own = s->own_rows, rows = step->rows, first = s->own_first, routed = first + own <= rows ? own : rows > first ? rows - first : 0u;
	const uint32_t to_mx = s->dump == 0 && s->row_invariant == 0u && rows > D41_SKINNY_EXPERT_ROWS && D41MxReady(&s->mx, rows, D41_HIDDEN, s->row_invariant) != 0u ? 1u : 0u;
	uint8_t *blk = (uint8_t *)s->moe_send;
	if ( routed != 0u && (D41Project(l->router, s->own_x, 0, s->router_logits, routed, D41_HIDDEN, D41_EXPERTS, step->multiprocessors, s->row_invariant, stream) != LM_LAUNCH_OK ||
		LmTopkRouteLaunchC(routed, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, s->router_logits, D41_EXPERTS, s->route_expert + (uint64_t)first * D41_TOPK, s->route_weight + (uint64_t)first * D41_TOPK, l->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( pre_coded == 0u && D41MxQuantize(s->own_x, blk, blk + (uint64_t)own * D41_HIDDEN, (uint64_t)own * D41_HIDDEN, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routed != 0u ) (void)D41FfnPackLaunchC(D41Grid1((routed * D41_TOPK + D41_THREADS - 1u) / D41_THREADS), stream, s->route_expert + (uint64_t)first * D41_TOPK, s->route_weight + (uint64_t)first * D41_TOPK, blk, own, routed, D41_HIDDEN, D41_TOPK);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, own, D41_FFN_GATHER_ELEMENTS, s->moe_send, s->moe_received);
	if ( st != SPARK_STATUS_OK ) return st;
	(void)D41FfnUnpackLaunchC(D41Grid2(D41Blocks(to_mx != 0u ? D41_HIDDEN / 16u : D41_HIDDEN / 8u), rows), stream, (const uint8_t *)s->moe_received, to_mx != 0u ? (uint16_t *)0 : s->xq, to_mx != 0u ? s->mx.codes : (uint8_t *)0, to_mx != 0u ? s->mx.scales : (uint8_t *)0, s->route_expert, s->route_weight, own, D41_HIDDEN, D41_TOPK, (uint64_t)own * D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t));
	s->mx_valid = to_mx;
	return D41Launched();
}
static SparkStatus D41FillBackupPass(D41ModelState *s, const D41Layer *l, uint32_t copy, uint32_t first_slot, uint32_t end_slot, SparkGpuStream stream)
{
	const uint32_t index = (uint32_t)(l - s->layers), me = s->base.tp_rank, low = D41_LOCAL_EXPERTS + copy * D41_LOCAL_EXPERTS, high = low + D41_LOCAL_EXPERTS;
	const uint64_t g13 = s->backup_group13, g2 = s->backup_group2, rb = (uint64_t)D41_HIDDEN * sizeof(uint16_t);
	const uint32_t erows = (uint32_t)((g13 + g2 + rb - 1u) / rb), prows = D41_BACKUP_PAIR * erows;
	const uint64_t ebytes = (uint64_t)erows * rb, pbytes = (uint64_t)prows * rb;
	const uint8_t *owner = s->owner_host + (uint64_t)index * D41_EXPERTS, *backup = s->backup_host + ((uint64_t)index * D41_BACKUP_COPIES + copy) * D41_EXPERTS, *grp = s->group_host + (uint64_t)index * D41_EXPERTS;
	const uint16_t *at = s->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
	uint8_t *send = (uint8_t *)s->moe_send, *recv = (uint8_t *)s->moe_received;
	uint32_t sent[D41_TP] = {0}, got[D41_TP] = {0};
	if ( (uint64_t)D41_TP * pbytes > (uint64_t)D41_TP * s->base.max_rows * D41_MOE_ROW_ELEMENTS * sizeof(uint16_t) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t sl = first_slot; sl < end_slot; ++sl )
	{
		const uint32_t ex = at[me * D41_LOCAL_EXPERTS + sl], tgt = backup[ex];
		uint8_t *rec = send + tgt * pbytes + (uint64_t)sent[tgt] * ebytes;
		if ( tgt >= D41_TP || ++sent[tgt] > D41_BACKUP_PAIR ||
			SparkGpuMemcpyAsync(rec, l->e_w13_cells + sl * g13, g13, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(rec + g13, l->e_w2_cells + sl * g2, g2, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const SparkStatus st = D41Round(s, stream, ALL_TO_ALL, prows, D41_HIDDEN, s->moe_send, s->moe_received);
	if ( st != SPARK_STATUS_OK ) return st;
	for ( uint32_t home = 0u; home < D41_TP; ++home )
		for ( uint32_t sl = first_slot; sl < end_slot; ++sl )
		{
			const uint32_t ex = at[home * D41_LOCAL_EXPERTS + sl];
			if ( owner[ex] != home || backup[ex] != me ) continue;
			const uint8_t *rec = recv + home * pbytes + (uint64_t)got[home]++ * ebytes;
			const uint64_t pl = (uint64_t)grp[ex] - D41_LOCAL_EXPERTS;
			if ( grp[ex] < low || grp[ex] >= high ||
				SparkGpuMemcpyAsync((uint8_t *)l->e_w13_backup + pl * g13, rec, g13, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync((uint8_t *)l->e_w2_backup + pl * g2, rec + g13, g2, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	return D41Launched();
}
static SparkStatus D41FillBackups(D41ModelState *s, const D41Layer *l, SparkGpuStream stream)
{
	const uint32_t index = (uint32_t)(l - s->layers), copies = D41BackupCopies(index);
	for ( uint32_t c = 0u; c < copies; ++c )
		for ( uint32_t f = 0u; f < D41_LOCAL_EXPERTS; f += D41_BACKUP_PASS )
		{
			const SparkStatus st = D41FillBackupPass(s, l, c, f, f + D41_BACKUP_PASS < D41_LOCAL_EXPERTS ? f + D41_BACKUP_PASS : D41_LOCAL_EXPERTS, stream);
			if ( st != SPARK_STATUS_OK ) return st;
		}
	s->backup_filled |= 1ull << index;
	return SPARK_STATUS_OK;
}
static SparkStatus D41FfnExchange(D41ModelState *s, const D41Layer *l, const SparkStageRunnerStep *step, uint32_t pre_coded, SparkGpuStream stream)
{
	const uint32_t own = s->own_rows, rows = step->rows, first = s->own_first, sms = step->multiprocessors;
	const uint32_t routed = first + own <= rows ? own : rows > first ? rows - first : 0u, shuffle = (own + D41_TP - 1u) / D41_TP;
	const uint32_t index = (uint32_t)(l - s->layers), max_cap = s->base.max_rows / D41_TP;
	const uint32_t held = D41HasBackupLayer(index) != 0u && s->backup_cells != 0 && shuffle <= UINT8_MAX ? 1u : 0u;
	const uint64_t rbytes = (uint64_t)D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t), cb = held != 0u ? sizeof(D41Counts) : offsetof(D41Counts, routes), tb = held != 0u ? sizeof(D41Totals) : offsetof(D41Totals, routes);
	const uint8_t *owner = s->expert_owner + (uint64_t)index * D41_EXPERTS;
	uint8_t *codes = (uint8_t *)s->attn_merged, *scales = codes + (uint64_t)own * D41_HIDDEN, *mc = codes, *ms = codes + (uint64_t)D41_TP * shuffle * D41_HIDDEN;
	uint32_t pair[D41_TP * D41_TP], dpair[D41_TP * D41_TP], cap = 0u, dcap = 0u, scap = 0u, off = 0u, doff = 0u;
	uint16_t dquota[D41_BACKUP_COPIES * D41_TP * D41_EXPERTS];
	D41Mx side = s->mx; side.grid = UINT32_MAX;
	SparkStatus st = held != 0u && ((s->backup_filled >> index) & 1u) == 0u ? D41FillBackups(s, l, stream) : SPARK_STATUS_OK;
	if ( st != SPARK_STATUS_OK ) return st;
	if ( routed != 0u && (D41Project(l->router, s->own_x, 0, s->router_logits, routed, D41_HIDDEN, D41_EXPERTS, sms, s->row_invariant, stream) != LM_LAUNCH_OK ||
		LmTopkRouteLaunchC(routed, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, s->router_logits, D41_EXPERTS, s->route_expert, s->route_weight, l->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (pre_coded == 0u && D41MxQuantize(s->own_x, codes, scales, (uint64_t)own * D41_HIDDEN, stream) != LM_LAUNCH_OK) ||
		SparkGpuEventRecord(s->shared_fork, stream) != SPARK_GPU_SUCCESS || SparkGpuStreamWaitEvent(s->shared_stream, s->shared_fork, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routed != 0u && D41LinearPair(&l->sh_w1, &l->sh_w3, s->own_x, s->shared_gate, s->shared_up, routed, D41_HIDDEN, s->shared_width, s->shared_width, sms, s->row_invariant, &side, s->shared_stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t sh_mx = routed != 0u && D41MxReady(&side, routed, s->shared_width, s->row_invariant) != 0u ? 1u : 0u;
	if ( routed != 0u && sh_mx != 0u ) (void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(s->shared_width / 8u), routed), s->shared_stream, s->shared_gate, s->shared_up, side.codes, side.scales, s->shared_width, D41_SWIGLU_LIMIT);
	else if ( routed != 0u ) (void)D41SwigluRowsLaunchC(D41Grid2(D41Blocks(s->shared_width), routed), s->shared_stream, s->shared_gate, s->shared_up, s->shared_act, s->shared_width, D41_SWIGLU_LIMIT);
	if ( (routed != 0u && (sh_mx != 0u ? D41LinearMx(&l->sh_w2, &side, s->shared_out, routed, s->shared_width, D41_HIDDEN, sms, s->shared_stream) :
		D41QdqLinear(&l->sh_w2, s->shared_act, s->shared_out, routed, s->shared_width, D41_HIDDEN, sms, s->row_invariant, &side, s->shared_stream)) != LM_LAUNCH_OK) ||
		SparkGpuEventRecord(s->shared_join, s->shared_stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExchangeCountsLaunchC(D41_TP, D41Grid1(1u), stream, s->route_expert, routed, first, D41_TOPK, owner, held, s->exchange_count);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, 1u, (uint32_t)(cb / sizeof(uint16_t)), s->exchange_count, s->exchange_counts);
	if ( st != SPARK_STATUS_OK ) return st;
	(void)D41ExchangeTotalsLaunchC(D41_TP, D41Grid1(held != 0u ? 7u : 1u), stream, (const uint8_t *)s->exchange_counts, cb, held, s->exchange_totals);
	if ( D41Launched() != SPARK_STATUS_OK || SparkGpuMemcpyAsync(s->exchange_totals_host, s->exchange_totals, tb, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuEventRecord(s->counts_ready, stream) != SPARK_GPU_SUCCESS || SparkGpuEventSynchronize(s->counts_ready) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( held != 0u )
	{
		const uint8_t *oh = s->owner_host + (uint64_t)index * D41_EXPERTS, *bh = s->backup_host + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS;
		const uint16_t *ah = s->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
		off = D41BackupPlanForC(D41_TP, D41_EXPERTS, D41_LOCAL_EXPERTS, D41_BACKUP_COPIES, s->exchange_totals_host->pair, s->exchange_totals_host->routes, s->exchange_totals_host->sole, oh, bh, ah, D41_TP * shuffle, s->exchange_quota_host, pair);
		doff = D41BackupPlanForC(D41_TP, D41_EXPERTS, D41_LOCAL_EXPERTS, D41_BACKUP_COPIES, s->exchange_totals_host->direct_pair, s->exchange_totals_host->routes, s->exchange_totals_host->direct_sole, oh, bh, ah, max_cap, dquota, dpair);
	}
	else { memcpy(pair, s->exchange_totals_host->pair, sizeof(pair)); memcpy(dpair, s->exchange_totals_host->direct_pair, sizeof(dpair)); }
	for ( uint32_t i = 0u; i < D41_TP * D41_TP; ++i ) { if ( pair[i] > scap ) scap = pair[i]; if ( dpair[i] > dcap ) dcap = dpair[i]; }
	scap = scap != 0u ? (scap + 7u) / 8u * 8u : 8u; dcap = dcap != 0u ? (dcap + 7u) / 8u * 8u : 8u;
	const uint32_t direct = dcap <= scap + shuffle && dcap <= max_cap ? 1u : 0u;
	s->exchange_direct = direct;
	if ( direct != 0u ) { memcpy(pair, dpair, sizeof(pair)); if ( doff != 0u ) memcpy(s->exchange_quota_host, dquota, sizeof(dquota)); off = doff; cap = dcap; }
	else cap = scap;
	if ( cap > (direct != 0u ? max_cap : D41_TP * shuffle) ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->shuffle_rows = shuffle; s->shuffle_received.first[0] = 0u; s->exchange_received.first[0] = 0u;
	for ( uint32_t src = 0u; src < D41_TP; ++src )
	{
		s->shuffle_received.first[src + 1u] = s->shuffle_received.first[src] + D41ShuffleCount(src, s->base.tp_rank, rows, own, D41_TP);
		s->exchange_received.first[src + 1u] = s->exchange_received.first[src] + pair[src * D41_TP + s->base.tp_rank];
	}
	s->exchange_rows = cap; s->moe_rows = direct != 0u ? routed : s->shuffle_received.first[D41_TP]; s->exchange_live = s->exchange_received.first[D41_TP];
	if ( direct == 0u )
	{
		if ( routed != 0u ) (void)D41ShufflePackLaunchC(D41Grid1(routed), stream, codes, scales, s->route_expert, s->route_weight, first, D41_TP, shuffle, D41_HIDDEN, D41_TOPK, rbytes, (uint8_t *)s->moe_send);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_TO_ALL, shuffle, D41_FFN_GATHER_ELEMENTS, s->moe_send, s->moe_received);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( s->moe_rows != 0u ) (void)D41ShuffleUnpackLaunchC(D41_TP, D41Grid2(2u, s->moe_rows), stream, (const uint8_t *)s->moe_received, s->shuffle_received.first, shuffle, D41_HIDDEN, D41_TOPK, rbytes, mc, ms, s->route_expert, s->route_weight);
	}
	if ( off != 0u )
	{
		const size_t qr = D41_EXPERTS * sizeof(uint16_t), qp = (size_t)D41_TP * qr;
		if ( SparkGpuMemcpy2DAsync(s->exchange_quota, qr, s->exchange_quota_host + (uint64_t)s->base.tp_rank * D41_EXPERTS, qp, qr, D41_BACKUP_COPIES, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)D41ExchangeSlotsLaunchC(D41_TP, D41_BACKUP_COPIES, D41Grid1(1u), stream, s->route_expert, s->moe_rows, owner, s->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS, off != 0u ? s->exchange_quota : (const uint16_t *)0, cap, s->exchange_slot, s->exchange_slot_count);
	if ( s->moe_rows != 0u ) (void)D41ExchangePackLaunchC(D41Grid2(s->moe_rows, D41_TP), stream, direct != 0u ? codes : mc, direct != 0u ? scales : ms, s->route_expert, s->route_weight, s->exchange_slot, owner, D41_TP, cap, D41_HIDDEN, D41_TOPK, D41_EXPERTS, rbytes, (uint8_t *)s->moe_send);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_TO_ALL, cap, D41_FFN_GATHER_ELEMENTS, s->moe_send, s->moe_received);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->exchange_live != 0u ) (void)D41ExchangeUnpackLaunchC(D41_TP, D41Grid2(1u, s->exchange_live), stream, (const uint8_t *)s->moe_received, s->exchange_received.first, cap, D41_HIDDEN, D41_TOPK, rbytes, (uint8_t *)0, (uint8_t *)0, s->route_expert, s->route_weight);
	return D41Launched();
}
static SparkStatus D41DumpRows(D41ModelState *s, uint32_t layer, uint32_t kind, const uint16_t *rows_bf16, uint32_t rows, uint32_t width, SparkGpuStream stream)
{
	const uint32_t h[5] = { 0x58344c44u, layer, rows, kind, width };
	const size_t cb = (size_t)rows * width * sizeof(uint16_t);
	if ( s->dump == 0 ) return SPARK_STATUS_OK;
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS || SparkGpuMemcpy(s->dump_streams, rows_bf16, cb, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	fwrite(h, sizeof(h), 1u, s->dump); fwrite(s->dump_streams, sizeof(uint16_t), (size_t)rows * width, s->dump); fflush(s->dump);
	return SPARK_STATUS_OK;
}
static SparkStatus D41DumpStep(D41ModelState *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t h[3] = { 0x53344c44u, step->rows, step->sequences };
	const uint64_t words = 3u * (uint64_t)step->rows + step->sequences + 1u + step->sequences;
	const size_t rb = (size_t)step->rows * sizeof(uint32_t), bb = (size_t)(step->sequences + 1u) * sizeof(uint32_t), sb = (size_t)step->sequences * sizeof(uint32_t);
	uint32_t *host = (uint32_t *)malloc((size_t)words * sizeof(uint32_t)), *cur = host;
	SparkGpuError e = host == 0 ? SPARK_GPU_ERROR_MEMORY_ALLOCATION : SparkGpuStreamSynchronize(stream);
	if ( e == SPARK_GPU_SUCCESS ) e = SparkGpuMemcpy(cur, step->positions, rb, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cur += step->rows;
	if ( e == SPARK_GPU_SUCCESS ) e = SparkGpuMemcpy(cur, step->sequence_of_row, rb, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cur += step->rows;
	if ( e == SPARK_GPU_SUCCESS ) e = SparkGpuMemcpy(cur, step->sequence_row_indices, rb, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cur += step->rows;
	if ( e == SPARK_GPU_SUCCESS ) e = SparkGpuMemcpy(cur, step->sequence_row_begin, bb, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cur += step->sequences + 1u;
	if ( e == SPARK_GPU_SUCCESS ) e = SparkGpuMemcpy(cur, step->recurrent_index, sb, SPARK_GPU_COPY_DEVICE_TO_HOST);
	if ( e == SPARK_GPU_SUCCESS ) { fwrite(h, sizeof(h), 1u, s->dump); fwrite(host, sizeof(uint32_t), (size_t)words, s->dump); fflush(s->dump); }
	free(host);
	return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}
static uint32_t D41PlanLanding(D41ModelState *s, uint32_t land, uint32_t ratio, uint32_t caches, uint64_t lrows, uint32_t reach)
{
	const uint64_t keys = SPARK_DSV41_FLASH_STAGE_LANDING_KEYS(reach, ratio), l_rows = SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(reach, ratio);
	const uint64_t rb = (uint64_t)D41_HIDDEN * sizeof(uint16_t), peers = D41_TP - 1u;
	const uint64_t sb = (uint64_t)D41_TP * s->base.max_rows * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) * sizeof(uint16_t);
	if ( l_rows > SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(SPARK_DSV41_FLASH_STAGE_MAX_POSITIONS, 1u) || l_rows > SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(s->max_positions, 1u) || keys * D41_SLOT_BYTES > sb ||
		peers * rb * (caches * l_rows + D41_RING_LANDING_ROWS) >= peers * lrows * ((uint64_t)D41_RECORD_ROW_ELEMENTS + D41_LOCAL_HEADS * D41_HEAD_DIM) * sizeof(uint16_t) ) return 0u;
	s->landing_keys[land] = (uint32_t)keys; s->landing_rows[land] = (uint32_t)l_rows; s->landing_stride[land] = l_rows * rb;
	return 1u;
}
static uint32_t D41TailFirstRow(const D41ModelState *s, uint32_t index, uint32_t rows);
static void D41PlanLocalAttention(D41ModelState *s, uint32_t rows, uint32_t reach)
{
	uint64_t upper = 0u;
	for ( uint32_t i = D41_CANDIDATE_SOURCE; i < D41_LAYERS; ++i ) upper += rows - D41TailFirstRow(s, i, rows);
	s->local_attention = D41PlanLanding(s, 0u, 2u, SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES, (uint64_t)rows * D41_CANDIDATE_SOURCE, reach);
	s->local_upper = upper != 0u ? D41PlanLanding(s, 1u, 1u, SPARK_DSV41_FLASH_STAGE_RATIO1_CACHES, upper, reach) : 0u;
}
static SparkStatus D41StepReach(D41ModelState *s, const SparkStageRunnerStep *step)
{
	const uint32_t unc = step->commit != 0u && step->rows > step->sequences && step->host_positions != 0 ? 1u : 0u;
	uint32_t reach = step->tree == 0u && step->context != 0u && step->context < s->max_positions ? step->context : s->max_positions, row, contig = 1u;
	s->tail_target = s->local_attention = s->local_upper = 0u;
	if ( unc != 0u ) for ( row = 0u, reach = 0u; row < step->rows; ++row ) { if ( step->host_positions[row] + 1u > reach ) reach = step->host_positions[row] + 1u; contig &= step->host_positions[row] == step->host_positions[0] + row ? 1u : 0u; }
	if ( reach > s->max_positions ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->step_reach = reach;
	s->step_score_stride = ((SparkKvShardGatherKeys(s->shard, reach) + 63u) / 64u) * 64u;
	if ( s->step_score_stride > s->local_score_stride ) s->step_score_stride = s->local_score_stride;
	s->step_ratio2_stride = ((SparkKvShardGatherKeys(s->shard, reach / 2u) + 63u) / 64u) * 64u;
	if ( s->step_ratio2_stride < D41_INDEX_TOPK ) s->step_ratio2_stride = D41_INDEX_TOPK;
	if ( s->step_ratio2_stride > s->step_score_stride ) s->step_ratio2_stride = s->step_score_stride;
	s->step_blocks = s->candidate_blocks != 0u && reach > D41_CANDIDATE_ROWS ? 1u : 0u;
	if ( unc != 0u && contig != 0u && step->sequences == 1u && step->rows > D41_TAIL_MIN_ROWS && step->last_rows_only != 0u && step->every_row_hidden == 0u && step->host_state_target != 0 && step->host_state_target[0] >= reach )
	{ s->tail_target = step->host_state_target[0]; s->tail_first_position = step->host_positions[0]; }
	if ( step->tree == 0u && !D41_WHOLE && step->host_positions != 0 && step->sequences == 1u && step->rows > SPARK_STAGE_RUNNER_GRAPH_ROWS && step->rows > D41_PAIR_RECORD_ROWS )
	{
		uint32_t lr = 0u;
		for ( row = 0u; row < step->rows; ++row ) if ( step->host_positions[row] + 1u > lr ) lr = step->host_positions[row] + 1u;
		if ( lr <= s->max_positions ) D41PlanLocalAttention(s, step->rows, lr);
	}
	return SPARK_STATUS_OK;
}
static uint32_t D41TailReach(uint32_t i) { return i >= D41_LAYERS ? 1u : D41_WINDOW + (D41_LAYERS - 1u - i) * (D41_WINDOW - 1u); }
static uint32_t D41TailFirstRow(const D41ModelState *s, uint32_t i, uint32_t rows)
{
	const uint32_t r = D41TailReach(i), f = s->tail_target > r ? s->tail_target - r : 0u;
	if ( s->tail_target == 0u || i < D41_CANDIDATE_SOURCE || f <= s->tail_first_position ) return 0u;
	const uint32_t sk = f - s->tail_first_position < rows ? f - s->tail_first_position : rows;
	return sk == rows || rows - sk > D41_TAIL_MIN_ROWS ? sk : rows - D41_TAIL_MIN_ROWS - 1u;
}
static void D41TailRebase(D41ModelState *s, uint32_t rows)
{
	s->streams += (uint64_t)rows * D41K_HC * D41_HIDDEN; s->pre_head += (uint64_t)rows * D41K_HC;
	s->selected += (uint64_t)rows * D41_INDEX_TOPK; s->rope_sc_full += (uint64_t)rows * D41K_ROPE_PAIRS; s->rope_sc_compress += (uint64_t)rows * D41K_ROPE_PAIRS;
	if ( s->block_mask != 0 ) s->block_mask += (uint64_t)rows * s->local_block_stride;
}
static SparkStatus D41TailStep(D41ModelState *s, const SparkStageRunnerStep *step, uint32_t first, SparkStageRunnerStep *tail, SparkGpuStream stream)
{
	*tail = *step; tail->rows = step->rows - first; tail->hidden_bf16 = step->hidden_bf16 + (uint64_t)first * D41_HIDDEN;
	tail->positions = step->positions + first; tail->sequence_of_row = step->sequence_of_row + first; tail->sequence_row_begin = s->tail_row_begin;
	tail->token_ids = step->token_ids + first; tail->host_positions = step->host_positions + first;
	tail->host_sequence_of_row = step->host_sequence_of_row != 0 ? step->host_sequence_of_row + first : 0;
	if ( tail->rows == 0u ) return SPARK_STATUS_OK;
	if ( LmDenseRowOffsetsLaunch(s->tail_row_begin, tail->rows, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((tail->rows + 255u) / 256u), stream, tail->positions, s->bound_ratio2, tail->rows, 2u);
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((tail->rows + 255u) / 256u), stream, tail->positions, s->bound_ratio1, tail->rows, 1u);
	(void)D41RowLanesLaunchC(D41Grid1(1u), stream, tail->sequence_row_begin, tail->sequence_row_indices, s->row_lane, s->row_ordinal);
	return D41Launched();
}
static uint32_t D41TailOwn(uint32_t tr) { return (tr + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP); }
static uint32_t D41TailOwnable(const D41ModelState *s, const SparkStageRunnerStep *step, uint32_t i, uint32_t first)
{
	const uint32_t to = first < step->rows ? D41TailOwn(step->rows - first) : 0u;
	return D41_ROWS && i == D41_CANDIDATE_SOURCE && s->tail_target != 0u && s->own_rows != 0u && first != 0u && first < step->rows && to > LM_SKINNY_ROWS_WIDE &&
		to * D41_TP <= s->base.max_rows && D41Exchanges(s) != 0u && (uint64_t)D41_TP * to * (D41K_HC * D41_HIDDEN + 8u) <= (uint64_t)D41_TP * s->base.max_rows * D41_MOE_ROW_ELEMENTS ? 1u : 0u;
}
static SparkStatus D41TailCompress(D41ModelState *s, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const D41Layer *l = &s->layers[D41_CANDIDATE_SOURCE];
	if ( LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), step->rows, stream, s->streams, s->pre_head, s->x, D41_HIDDEN) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( D41RmsNorm(s->x, l->attn_norm, s->x, step->rows, D41_HIDDEN, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Compress(s, l, D41_CANDIDATE_SOURCE, step, stream);
}

typedef struct D41Frame
{
	const SparkStageRunnerStep *root, *step, *current;
	SparkGpuStream stream;
	SparkStageRunnerStep wave_step, tail;
	uint32_t shifted, wave_split, wave_next, wave_first, wave_seq, wave_active;
	uint16_t *streams; float *pre_head; uint32_t *selected; uint8_t *block_mask; D41Float2 *rope_sc_full, *rope_sc_compress;
} D41Frame;

static SparkStatus D41StageCollapseNorm(void *model, void *frame_void, uint32_t index, D41Part part);
static uint32_t D41StageAccepts(const SparkStageRunnerConfiguration *c) { return c->kv_pages_per_sequence != 0u && c->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u; }
static uint32_t D41StageRecurrentParts(const void *m, CudaStageRecurrent *p) { const D41ModelState *s = (const D41ModelState *)m; p[0].pool = s->recurrent; p[0].width = s->recurrent_bytes; p[0].layers = 1u; return 1u; }
static uint32_t D41StageReportFields(const void *m, CudaStageReportField *f)
{
	const D41ModelState *s = (const D41ModelState *)m;
	const CudaStageReportField r[] = { { "arena_bytes", s->base.arena_bytes }, { "fp8_side_bytes", s->fp8_side_bytes }, { "slots", s->base.slots }, { "rows", s->base.max_rows }, { "positions", s->max_positions }, { "recurrent_bytes", s->recurrent_bytes } };
	return CUDA_STAGE_REPORT_OUT(f, r);
}
static SparkStatus D41StageCheckErrors(void *m)
{
	const D41ModelState *s = (const D41ModelState *)m;
	if ( s->engram_failed != 0u ) { fprintf(stderr, "sparkpipe_dsv41_flash: a row of the engram tables could not be read from %s\n", s->engram_path); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	return SparkGpuStageCheckErrors(m);
}
static uint32_t D41ContiguousPrefillWaves(const SparkStageRunnerStep *step)
{
	uint32_t runs = 1u;
	if ( step->commit == 0u || step->tree != 0u || step->sequences <= 1u || step->rows <= step->sequences || step->host_sequence_of_row == 0 ) return 0u;
	for ( uint32_t r = 1u; r < step->rows; ++r ) if ( step->host_sequence_of_row[r] != step->host_sequence_of_row[r - 1u] ) runs++;
	return runs == step->sequences ? 1u : 0u;
}
static SparkStatus D41StageBegin(void *m, const SparkStageRunnerStep *step, void *stream_v, void *frame_v)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)frame_v;
	if ( step->rows == 0u || step->rows > s->base.max_rows || step->sequences > s->base.slots || s->base.kv_attached == 0u || step->token_ids == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( step->tree != 0u && (step->commit != 0u || step->sequences != 1u || step->slots == 0 || step->fork_positions == 0 || step->slot_offsets == 0 || step->parent_rows == 0) ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	f->root = f->step = step; f->stream = (SparkGpuStream)stream_v; f->wave_split = D41ContiguousPrefillWaves(step);
	f->wave_next = f->wave_first = f->wave_seq = f->wave_active = 0u;
	return SPARK_STATUS_OK;
}
static SparkStatus D41StageBeginWave(D41ModelState *s, const SparkStageRunnerStep *step, D41Frame *f)
{
	SparkGpuStream stream = f->stream; const uint32_t rows = step->rows; SparkStatus st = SPARK_STATUS_OK;
	if ( s->dump != 0 )
	{
		SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
		if ( SparkGpuStreamIsCapturing(stream, &cap) != SPARK_GPU_SUCCESS || cap != SPARK_GPU_CAPTURE_STATUS_NONE ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		st = D41DumpStep(s, step, stream);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	s->row_invariant = step->commit == 0u && step->sequences < D41_VERIFY_INVARIANT_SEQS ? 1u : 0u;
	st = D41StepReach(s, step);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( f->wave_split == 0u && s->tap_first_row != 0 && s->tail_target != 0u && s->tap_reach < s->tail_target )
	{
		const uint32_t first = s->tail_target - s->tap_reach;
		*s->tap_first_row = first <= s->tail_first_position ? 0u : first - s->tail_first_position < rows ? first - s->tail_first_position : rows;
	}
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((rows + 255u) / 256u), stream, step->positions, s->bound_ratio2, rows, 2u);
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((rows + 255u) / 256u), stream, step->positions, s->bound_ratio1, rows, 1u);
	(void)D41RopeTableLaunchC(D41Grid1(rows), stream, step->positions, s->full_frequency, s->rope_sc_full, s->rope_sc_compress, rows);
	if ( step->tree != 0u ) (void)D41CompressedTreeMapLaunchC(D41Grid1((rows + 255u) / 256u), stream, step->fork_positions, step->slot_offsets, s->fork_ratio2, s->offset_ratio2, rows, 2u);
	(void)D41RowLanesLaunchC(D41Grid1(step->sequences), stream, step->sequence_row_begin, step->sequence_row_indices, s->row_lane, s->row_ordinal);
	st = D41EngramAheadBegin(s, step, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	(void)D41CompressedLengthLaunchC(D41Grid1((s->context_slots + 255u) / 256u), stream, step->context_length, s->length_ratio2, s->context_slots, 2u);
	(void)D41CompressedLengthLaunchC(D41Grid1((s->context_slots + 255u) / 256u), stream, step->context_length, s->length_ratio1, s->context_slots, 1u);
	if ( D41Skl2_hc_expand_streams_256(((D41_HIDDEN >> 3u) + D41_THREADS - 1u) / D41_THREADS, rows, 1u, 0u, 1u, stream, step->hidden_bf16, s->streams, (uint32_t)D41K_HC, (uint32_t)D41_HIDDEN, rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s->own_rows = (rows + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	if ( step->commit == 0u || rows < D41_OWN_ROWS_MIN || s->own_rows * D41_TP > s->base.max_rows || s->dump != 0 ) s->own_rows = 0u;
	s->own_first = s->base.tp_rank * s->own_rows; s->own_pad = s->own_rows != 0u ? s->own_rows * D41_TP - rows : 0u;
	s->tail_owned = s->mx_valid = s->post_mode = 0u;
	if ( s->own_rows != 0u && s->o_b_ready == 0u && !D41_ROWS ) { st = D41OwnerOutputWeights(s, stream); if ( st != SPARK_STATUS_OK ) return st; }
	D41PadZeroBf16(s->streams + (uint64_t)rows * D41K_HC * D41_HIDDEN, s->own_pad, D41K_HC * D41_HIDDEN, stream);
	if ( s->local_attention != 0u || s->local_upper != 0u )
	{
		(void)D41RingPackLaunchC(D41Grid1(D41_LAYERS), stream, (const uint16_t *)s->recurrent, step->recurrent_index, s->recurrent_bytes / sizeof(uint16_t), D41_RING_ELEMENTS, s->ring_send);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, D41_RING_LANDING_ROWS, D41_HIDDEN, s->ring_send, s->ring_landing);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	f->step = f->current = step; f->streams = s->streams; f->pre_head = s->pre_head; f->selected = s->selected; f->block_mask = s->block_mask;
	f->rope_sc_full = s->rope_sc_full; f->rope_sc_compress = s->rope_sc_compress; f->tail = *step; f->shifted = 0u;
	return SPARK_STATUS_OK;
}
static SparkStatus D41StageWave(void *m, void *fv, uint32_t *more)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv;
	if ( f->wave_split == 0u )
	{
		if ( f->wave_seq != 0u ) { *more = 0u; return SPARK_STATUS_OK; }
		f->wave_seq = 1u; f->wave_first = 0u; f->wave_step = *f->root;
	}
	else
	{
		if ( f->wave_next >= f->root->rows ) { *more = 0u; return SPARK_STATUS_OK; }
		const uint32_t first = f->wave_next; uint32_t end = first + 1u;
		while ( end < f->root->rows && f->root->host_sequence_of_row[end] == f->root->host_sequence_of_row[first] ) ++end;
		const uint32_t count = end - first;
		f->wave_step = *f->root; f->wave_step.rows = count; f->wave_step.sequences = 1u;
		f->wave_step.hidden_bf16 = f->root->hidden_bf16 + (uint64_t)first * D41_HIDDEN;
		f->wave_step.positions = f->root->positions + first; f->wave_step.sequence_of_row = f->root->sequence_of_row + first;
		f->wave_step.sequence_row_begin = s->tail_row_begin; f->wave_step.sequence_row_indices = s->wave_row_indices;
		f->wave_step.recurrent_index = f->root->sequence_of_row + first; f->wave_step.token_ids = f->root->token_ids + first;
		f->wave_step.host_positions = f->root->host_positions != 0 ? f->root->host_positions + first : 0;
		f->wave_step.host_sequence_of_row = f->root->host_sequence_of_row + first; f->wave_step.host_state_target = 0;
		f->wave_step.slots = f->wave_step.positions; f->wave_step.host_slots = f->wave_step.host_positions;
		f->wave_step.dispatch_row_offset = f->root->dispatch_row_offset + first;
		if ( LmDenseRowOffsetsLaunch(s->tail_row_begin, count, f->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( D41WaveRowIndicesLaunchC(D41Grid1((count + 255u) / 256u), f->stream, s->wave_row_indices, count) != SPARK_GPU_SUCCESS ) { SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
		f->wave_first = first; f->wave_next = end; f->wave_seq++;
	}
	*more = 1u;
	const SparkStatus st = D41StageBeginWave(s, &f->wave_step, f);
	if ( st == SPARK_STATUS_OK ) f->wave_active = 1u;
	return st;
}
static SparkStatus D41StageWholeRows(D41ModelState *s, SparkGpuStream stream)
{
	const uint32_t rows = s->own_rows;
	if ( rows == 0u ) return SPARK_STATUS_OK;
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, rows * D41K_HC, D41_HIDDEN, s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN, s->streams_whole);
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, stream, ALL_GATHER, rows, D41K_HC * 2u, s->pre_head + (uint64_t)s->own_first * D41K_HC, s->pre_whole);
	if ( st != SPARK_STATUS_OK ) return st;
	s->streams = s->streams_whole; s->pre_head = s->pre_whole; s->own_rows = s->own_first = s->own_pad = 0u;
	return SPARK_STATUS_OK;
}
static SparkStatus D41StageTransferTail(D41ModelState *s, D41Frame *f, uint32_t first, uint32_t index, uint32_t reown)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t rows = step->rows, own = s->own_rows, sf = reown != 0u ? f->shifted : 0u, tr = rows - first, to = D41TailOwn(tr), w = D41K_HC * D41_HIDDEN, pad = to * D41_TP - tr;
	uint32_t cap = 0u, low; SparkStatus st;
	for ( uint32_t a = 0u; a < D41_TP; ++a ) for ( uint32_t b = 0u; b < D41_TP; ++b ) { const uint32_t c = D41TailSpan(a, b, rows, sf, own, first, to, &low); if ( c > cap ) cap = c; }
	if ( cap == 0u ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( reown == 0u )
	{
		st = D41StageCollapseNorm(s, f, index, D41_ATTENTION_PART);
		if ( st == SPARK_STATUS_OK ) st = D41Compress(s, &s->layers[index], index, step, f->stream);
		s->mx_valid = 0u; s->compress_done = 1u;
		if ( st != SPARK_STATUS_OK ) return st;
	}
	uint16_t *sp = s->moe_send + (uint64_t)D41_TP * cap * w, *rp = s->moe_received + (uint64_t)D41_TP * cap * w;
	(void)D41TailPackLaunchC(D41Grid3(8u, cap, D41_TP), f->stream, s->streams, s->pre_head, s->base.tp_rank, rows, sf, own, first, to, cap, w, (D41U32x4 *)s->moe_send, (D41U32x4 *)sp);
	st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, f->stream, ALL_TO_ALL, cap * D41K_HC, D41_HIDDEN, s->moe_send, s->moe_received);
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, f->stream, ALL_TO_ALL, cap, 8u, sp, rp);
	if ( st != SPARK_STATUS_OK ) return st;
	(void)D41TailUnpackLaunchC(D41Grid3(8u, cap, D41_TP), f->stream, (const D41U32x4 *)s->moe_received, (const D41U32x4 *)rp, s->base.tp_rank, rows, sf, own, first, to, cap, w, s->streams_whole, s->pre_whole);
	if ( pad != 0u )
	{
		const uint64_t spb = (uint64_t)pad * w * sizeof(uint16_t), ppb = (uint64_t)pad * D41K_HC * sizeof(float);
		if ( SparkGpuMemsetAsync(s->streams_whole + (uint64_t)tr * w, 0, spb, f->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemsetAsync(s->pre_whole + (uint64_t)tr * D41K_HC, 0, ppb, f->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( reown != 0u && s->step_blocks != 0u && s->block_mask != 0 )
	{
		const uint32_t pb = D41_HIDDEN * (uint32_t)sizeof(uint16_t), parts = (s->local_block_stride + pb - 1u) / pb, mv = s->local_block_stride / 16u, rv = parts * pb / 16u;
		D41U32x4 *mr = (D41U32x4 *)(s->block_mask - (uint64_t)sf * s->local_block_stride);
		(void)D41TailRowsPackLaunchC(D41Grid3(1u, cap, D41_TP), f->stream, mr, mv, rv, s->base.tp_rank, rows, sf, own, first, to, cap, (D41U32x4 *)s->moe_send);
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = D41Round(s, f->stream, ALL_TO_ALL, cap * parts, D41_HIDDEN, s->moe_send, s->moe_received);
		if ( st != SPARK_STATUS_OK ) return st;
		(void)D41TailRowsUnpackLaunchC(D41Grid3(1u, cap, D41_TP), f->stream, (const D41U32x4 *)s->moe_received, mv, rv, s->base.tp_rank, rows, sf, own, first, to, cap, mr);
	}
	if ( reown == 0u ) { s->streams = s->streams_whole; s->pre_head = s->pre_whole; s->tail_owned = 1u; }
	const uint64_t d = first - sf;
	s->selected += d * D41_INDEX_TOPK; s->rope_sc_full += d * D41K_ROPE_PAIRS; s->rope_sc_compress += d * D41K_ROPE_PAIRS;
	if ( s->block_mask != 0 ) s->block_mask += d * s->local_block_stride;
	s->own_rows = to; s->own_first = s->base.tp_rank * to; s->own_pad = pad; f->shifted = first;
	st = D41TailStep(s, step, first, &f->tail, f->stream); f->current = &f->tail;
	return st;
}
static SparkStatus D41StageLayerRows(void *m, void *fv, uint32_t index)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv;
	const uint32_t first = D41TailFirstRow(s, index, f->step->rows);
	if ( s->tail_owned != 0u ) return D41IndexSource(index) && index > D41_CANDIDATE_SOURCE && first > f->shifted && D41TailOwn(f->step->rows - first) < s->own_rows ? D41StageTransferTail(s, f, first, index, 1u) : SPARK_STATUS_OK;
	if ( D41TailOwnable(s, f->step, index, first) != 0u ) return D41StageTransferTail(s, f, first, index, 0u);
	const uint32_t handoff = s->tail_target != 0u && index == D41_CANDIDATE_SOURCE && first == f->step->rows && s->own_rows != 0u ? 1u : 0u;
	SparkStatus st = s->tail_target != 0u && index >= D41_CANDIDATE_SOURCE && handoff == 0u ? D41StageWholeRows(s, f->stream) : SPARK_STATUS_OK;
	if ( st != SPARK_STATUS_OK ) return st;
	if ( handoff != 0u )
	{
		st = D41StageCollapseNorm(s, f, index, D41_ATTENTION_PART);
		if ( st == SPARK_STATUS_OK ) st = D41Compress(s, &s->layers[index], index, f->step, f->stream);
		s->mx_valid = 0u; s->compress_done = 1u; s->own_rows = s->own_first = s->own_pad = 0u;
	}
	else if ( index == D41_CANDIDATE_SOURCE && first != 0u ) { st = D41TailCompress(s, f->step, f->stream); s->compress_done = 1u; }
	if ( st == SPARK_STATUS_OK && first != f->shifted ) { D41TailRebase(s, first - f->shifted); f->shifted = first; st = D41TailStep(s, f->step, first, &f->tail, f->stream); f->current = &f->tail; }
	return st;
}
static uint32_t D41StageHasRows(const void *fv) { return ((const D41Frame *)fv)->current->rows != 0u ? 1u : 0u; }
static void D41StageLayerEnd(void *m, void *fv, uint32_t index, SparkStatus st)
{
	D41ModelState *s = (D41ModelState *)m; const D41Frame *f = (const D41Frame *)fv; s->compress_done = 0u;
	if ( st != SPARK_STATUS_OK ) fprintf(stderr, "sparkpipe_dsv41_flash: layer %u failed status=%d rows=%u sequences=%u tail_rows=%u\n", index, (int)st, f->step->rows, f->step->sequences, f->current->rows);
	else if ( s->base.services->layer_done != 0 ) s->base.services->layer_done(s->base.services->context, index);
}
static SparkStatus D41StageEndWave(D41ModelState *s, D41Frame *f, SparkStatus st)
{
	const SparkStageRunnerStep *step = f->step; SparkGpuStream stream = f->stream; const uint32_t own = s->own_rows;
	if ( st == SPARK_STATUS_OK && own != 0u )
	{
		const uint64_t cb = (uint64_t)f->current->rows * D41_HIDDEN * sizeof(uint16_t);
		if ( LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), own, stream, s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN, s->pre_head + (uint64_t)s->own_first * D41K_HC, s->own_x, D41_HIDDEN) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
		st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, s->own_x, s->x);
		if ( st == SPARK_STATUS_OK && SparkGpuMemcpyAsync(f->current->hidden_bf16, s->x, cb, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
	}
	else if ( st == SPARK_STATUS_OK && f->current->rows != 0u && LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), f->current->rows, stream, s->streams, s->pre_head, f->current->hidden_bf16, D41_HIDDEN) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
	s->own_rows = s->own_first = s->own_pad = s->tail_owned = 0u;
	s->streams = f->streams; s->pre_head = f->pre_head; s->selected = f->selected; s->block_mask = f->block_mask; s->rope_sc_full = f->rope_sc_full; s->rope_sc_compress = f->rope_sc_compress;
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	if ( D41_ENGRAM_DISK ) D41NgramHistory(s, step, stream);
	return D41Launched();
}
static SparkStatus D41StageWaveEnd(void *m, void *fv) { D41Frame *f = (D41Frame *)fv; f->wave_active = 0u; return D41StageEndWave((D41ModelState *)m, f, SPARK_STATUS_OK); }
static SparkStatus D41StageEnd(void *m, void *fv, SparkStatus st) { D41Frame *f = (D41Frame *)fv; if ( f->wave_active != 0u ) { f->wave_active = 0u; return D41StageEndWave((D41ModelState *)m, f, st); } return st; }
static SparkStatus D41StageEngram(void *m, void *fv, uint32_t w) { D41Frame *f = (D41Frame *)fv; return D41EngramApply((D41ModelState *)m, w, f->current, f->stream); }
static uint32_t D41CollapseUsesMx(const D41ModelState *s, const SparkStageRunnerStep *step, D41Part p)
{
	const uint32_t rows = step->rows, own = s->own_rows, n = own != 0u ? own : rows, ffn = p == D41_FFN_PART ? 1u : 0u;
	if ( s->dump != 0 || (ffn != 0u && own != 0u) ) return 0u;
	return (ffn != 0u ? (rows > D41_SKINNY_EXPERT_ROWS) : (own != 0u || D41AttentionSplitOwn(s, step) == 0u)) && D41MxReady(&s->mx, n, D41_HIDDEN, s->row_invariant) != 0u ? 1u : 0u;
}
static SparkStatus D41StageHyperMix(void *m, void *fv, uint32_t index, D41Part part)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv; const D41Layer *l = &s->layers[index];
	const uint64_t first = s->own_first; const uint32_t own = s->own_rows, rows = own != 0u ? own : f->current->rows, ffn = part == D41_FFN_PART ? 1u : 0u;
	const uint16_t *streams = s->streams + first * D41K_HC * D41_HIDDEN;
	const float *fn = ffn != 0u ? l->hc_ffn_fn : l->hc_attn_fn, *sc = ffn != 0u ? l->hc_ffn_scale : l->hc_attn_scale, *bs = ffn != 0u ? l->hc_ffn_base : l->hc_attn_base;
	float *pre_o = (ffn != 0u ? s->pre_head : s->pre_attn) + first * D41K_HC, *post_o = (ffn != 0u ? s->post_ffn : s->post_attn) + first * D41K_HC, *comb_o = (ffn != 0u ? s->comb_ffn : s->comb_attn) + first * D41K_HC * D41K_HC;
	if ( s->dump != 0 || rows == 0u || rows > 256u ) return D41HcMixes(s, streams, fn, bs, sc, pre_o, post_o, comb_o, rows, f->stream);
	const float *cpre = D41CollapsePre(s, index, part) + first * D41K_HC;
	const uint16_t *nw = ffn != 0u ? l->ffn_norm : l->attn_norm;
	uint16_t *xo = own != 0u ? s->own_x : s->x, *xqo = 0; uint8_t *mc = 0, *ms = 0;
	if ( ffn != 0u && own != 0u ) { mc = D41Exchanges(s) != 0u ? (uint8_t *)s->attn_merged : (uint8_t *)s->moe_send; ms = mc + (uint64_t)own * D41_HIDDEN; s->mix_collapsed = 2u; s->mx_valid = 0u; }
	else if ( D41CollapseUsesMx(s, f->current, part) != 0u ) { mc = s->mx.codes; ms = s->mx.scales; s->mix_collapsed = 1u; s->mx_valid = 1u; }
	else { xqo = own != 0u ? s->own_out : s->xq; s->mix_collapsed = 1u; s->mx_valid = 0u; }
	LmWeightPrefetchNote(f->stream, fn, (uint64_t)LM_HC_SINKHORN_MIX(D41K_HC) * D41K_HC * D41_HIDDEN * sizeof(float));
	if ( rows <= 64u )
	{
		const uint32_t mr = rows == 1u ? 1u : rows <= 4u ? 4u : rows <= 8u ? 8u : 16u;
		const uint32_t gx = (mr == 16u ? ((rows + 15u) / 16u) : 1u) * 40u + rows;
		(void)D41HcMixNormKSplitLaunchC(mr, D41Grid1(gx), f->stream, streams, fn, sc, bs, s->mixes, pre_o, post_o, comb_o, s->mix_counters, cpre, nw, xo, xqo, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 40u);
	}
	else (void)D41HcMixNormStagedLaunchC(16u, D41Grid1(((rows + 15u) / 16u) * 8u + rows), f->stream, streams, fn, sc, bs, s->mixes, pre_o, post_o, comb_o, s->mix_counters, cpre, nw, xo, xqo, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS);
	return D41Launched();
}
static SparkStatus D41StageCollapseNorm(void *m, void *fv, uint32_t index, D41Part part)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv; const D41Layer *l = &s->layers[index];
	const uint32_t rows = f->current->rows, own = s->own_rows, n = own != 0u ? own : rows, ffn = part == D41_FFN_PART ? 1u : 0u;
	const uint64_t first = s->own_first; const float *pre = D41CollapsePre(s, index, part);
	uint32_t pre_coded = 0u;
	if ( s->mix_collapsed != 0u ) { pre_coded = s->mix_collapsed == 2u ? 1u : 0u; s->mix_collapsed = 0u; }
	else
	{
		s->mx_valid = 0u; uint8_t *mc = 0, *ms = 0;
		if ( s->dump == 0 )
		{
			if ( ffn != 0u && own != 0u ) { mc = D41Exchanges(s) != 0u ? (uint8_t *)s->attn_merged : (uint8_t *)s->moe_send; ms = mc + (uint64_t)own * D41_HIDDEN; pre_coded = 1u; }
			else if ( D41CollapseUsesMx(s, f->current, part) != 0u ) { mc = s->mx.codes; ms = s->mx.scales; s->mx_valid = 1u; }
		}
		D41CollapseNormQdq(s->streams + first * D41K_HC * D41_HIDDEN, pre + first * D41K_HC, ffn != 0u ? l->ffn_norm : l->attn_norm, own != 0u ? s->own_x : s->x, mc != 0 ? (uint16_t *)0 : (own != 0u ? s->own_out : s->xq), n, f->stream, mc, ms);
	}
	const uint32_t gx = own != 0u && ffn == 0u && D41RowsAttention(s) == 0u && ((D41KvSource(index) && s->compress_done == 0u) || (D41Ratio(index) > 0u && D41IndexSource(index))) ? 1u : 0u;
	if ( ffn == 0u ) s->x_complete = own == 0u || gx != 0u ? 1u : 0u;
	if ( own != 0u && (ffn != 0u || gx != 0u) )
	{
		SparkStatus st = D41Launched();
		if ( st == SPARK_STATUS_OK ) st = ffn != 0u ? (D41Exchanges(s) != 0u ? D41FfnExchange(s, l, f->current, pre_coded, f->stream) : D41FfnGather(s, l, f->current, pre_coded, f->stream)) : CudaStageRound(&s->base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, s->own_x, s->x);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	return index < 2u ? D41DumpRows(s, index, ffn != 0u ? 4u : 3u, ffn != 0u && own != 0u ? s->xq : s->x, rows, D41_HIDDEN, f->stream) : SPARK_STATUS_OK;
}
static SparkStatus D41StageAttention(void *m, void *fv, uint32_t i) { D41Frame *f = (D41Frame *)fv; return D41Attention((D41ModelState *)m, &((D41ModelState *)m)->layers[i], i, f->current, f->stream); }
static SparkStatus D41StageAttentionReduce(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv; const uint32_t rows = f->current->rows;
	if ( s->owner_reduced != 0u ) { s->owner_reduced = 0u; return SPARK_STATUS_OK; }
	D41PadZeroBf16(s->partial + (uint64_t)rows * D41_HIDDEN, s->own_pad, D41_HIDDEN, f->stream);
	SparkStatus st = s->own_rows != 0u ? D41Round(s, f->stream, REDUCE_SCATTER_SUM_BF16, s->own_rows * D41_TP, 0u, s->partial, s->own_out) :
		D41HcRoundEx(s, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, s->partial, s->partial, 0u, 0u);
	return st == SPARK_STATUS_OK && i < 2u ? D41DumpRows(s, i, 1u, s->partial, rows, D41_HIDDEN, f->stream) : st;
}
static SparkStatus D41StageHyperPost(void *m, void *fv, D41Part part)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv;
	const uint32_t ffn = part == D41_FFN_PART ? 1u : 0u, own = s->own_rows, rows = own != 0u ? own : f->current->rows, mode = s->post_mode;
	const uint64_t first = s->own_first;
	const float *pp = (ffn != 0u ? s->post_ffn : s->post_attn) + first * D41K_HC, *cp = (ffn != 0u ? s->comb_ffn : s->comb_attn) + first * D41K_HC * D41K_HC;
	uint16_t *st = s->streams + first * D41K_HC * D41_HIDDEN;
	s->post_mode = 0u;
	if ( mode == 4u ) return SPARK_STATUS_OK;
	if ( mode >= 1u && mode <= 3u ) { if ( D41HcPostFusedLaunchC(mode, D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), f->stream, s->moe_gathered, pp, cp, st, rows, D41_HIDDEN, D41_TP, mode == 1u ? D41_HIDDEN / D41_TP : 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); return D41Launched(); }
	if ( LmHcPostF32SourceMajor4C(1u, rows, f->stream, own != 0u ? s->own_out : s->partial, pp, cp, st, D41_HIDDEN) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}
static SparkStatus D41StageMoe(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv; const uint32_t rows = f->current->rows;
	SparkStatus st = D41Moe(s, &s->layers[i], f->current, f->stream);
	if ( D41_SHARED_ROUTED == 0u && st == SPARK_STATUS_OK && i < 2u ) st = D41DumpRows(s, i, 5u, s->shared_out, rows, D41_HIDDEN, f->stream);
	if ( st == SPARK_STATUS_OK && i < 2u ) st = D41DumpRows(s, i, 2u, s->partial, rows, D41_HIDDEN, f->stream);
	return st;
}
static SparkStatus D41StageTap(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv;
	if ( s->taps == 0u || s->tap_output[i] < 0 ) return SPARK_STATUS_OK;
	const uint32_t rows = f->current->rows, own = s->own_rows, gx = (D41_HIDDEN + D41_THREADS - 1u) / D41_THREADS, gy = own != 0u ? own : rows;
	const uint64_t off = (uint64_t)(f->wave_first + f->shifted) * s->tap_stride + (uint64_t)s->tap_output[i] * D41_HIDDEN;
	if ( own == 0u )
	{
		if ( s->tap_slab != 0 && NormSkl2_lm_stream_mean_rows_pdl(gx, gy, 1u, 0u, 1u, f->stream, s->streams, s->tap_slab + off, rows, D41K_HC, D41_HIDDEN, s->tap_stride) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return D41Launched();
	}
	if ( NormSkl2_lm_stream_mean_rows_pdl(gx, gy, 1u, 0u, 1u, f->stream, s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN, s->moe_send, own, D41K_HC, D41_HIDDEN, D41_HIDDEN) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = D41Launched();
	if ( st == SPARK_STATUS_OK ) st = D41Round(s, f->stream, ALL_GATHER, own, D41_HIDDEN, s->moe_send, s->moe_received);
	if ( st == SPARK_STATUS_OK && s->tap_slab != 0 )
	{
		const size_t dp = (size_t)s->tap_stride * sizeof(uint16_t), rb = (size_t)D41_HIDDEN * sizeof(uint16_t);
		if ( SparkGpuMemcpy2DAsync(s->tap_slab + off, dp, s->moe_received, rb, rb, rows, SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return st;
}
static SparkStatus D41StageFinish(void *m, void *fv, uint32_t i)
{
	D41ModelState *s = (D41ModelState *)m; D41Frame *f = (D41Frame *)fv; const uint32_t rows = f->current->rows;
	const uint64_t sb = (uint64_t)rows * D41K_HC * D41_HIDDEN * sizeof(uint16_t);
	if ( s->dump != 0 )
	{
		const uint32_t h[4] = { 0x44344c44u, i, rows, D41_TOPK };
		if ( SparkGpuStreamSynchronize(f->stream) != SPARK_GPU_SUCCESS || SparkGpuMemcpy(s->dump_streams, s->streams, sb, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fwrite(h, sizeof(h), 1u, s->dump); fwrite(s->dump_streams, 1u, (size_t)sb, s->dump);
		fwrite(s->dump_routes, sizeof(uint32_t), (size_t)rows * D41_TOPK, s->dump); fwrite(s->dump_weights, sizeof(float), (size_t)rows * D41_TOPK, s->dump); fflush(s->dump);
	}
	return D41Launched();
}
static const D41ScheduleOps kD41ScheduleOps = { 1u, D41StageBegin, D41StageWave, D41StageWaveEnd, D41StageLayerRows, D41StageHasRows, D41StageEngram, D41StageHyperMix, D41StageCollapseNorm, D41StageAttention, D41StageAttentionReduce, D41StageHyperPost, D41StageMoe, D41StageTap, D41StageFinish, D41StageLayerEnd, D41StageEnd };

static SparkStatus D41StageKeepRows(void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *sp)
{
	D41ModelState *s = (D41ModelState *)m; SparkGpuStream stream = (SparkGpuStream)sp;
	const uint32_t rows = step->rows, ss = (uint32_t)(s->recurrent_bytes / sizeof(float));
	const uint32_t *pr = step->tree != 0u ? step->sequence_row_indices : (const uint32_t *)0;
	if ( s == 0 || kept == 0 || rows > D41_VERIFY_ROWS || (step->tree != 0u && (step->sequences != 1u || step->slots == 0 || step->sequence_of_row == 0 || step->sequence_row_indices == 0)) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < D41_LAYERS; ++i ) D41RingStore(s, step, s->verify_window + (uint64_t)i * D41_VERIFY_ROWS * D41_HEAD_DIM, (uint16_t *)s->recurrent + (uint64_t)i * D41_RING_ROWS * D41_HEAD_DIM, D41_KV_TP, D41_KV_RANK(s), 1u, kept, pr, stream);
	for ( uint32_t c = 0u; c < D41_PAIR_CACHES; ++c )
		(void)D41CompressorSaveLaunchC(D41Grid1(rows), stream, s->verify_c_kv + (uint64_t)c * D41_VERIFY_ROWS * D41_HEAD_DIM, s->verify_c_score + (uint64_t)c * D41_VERIFY_ROWS * D41_HEAD_DIM, (float *)(s->recurrent + s->ring_bytes) + (uint64_t)c * 2u * D41_HEAD_DIM, step->positions, s->row_lane, s->row_ordinal, step->sequence_row_begin, step->recurrent_index, rows, 2u, ss, D41_HEAD_DIM, 1u, kept, pr);
	(void)D41NgramHistoryLaunchC(D41Grid1((step->sequences + 63u) / 64u), stream, step->token_ids, s->token_map, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, (int32_t *)(s->recurrent + s->ring_bytes + s->compressor_bytes), (uint32_t)(s->recurrent_bytes / sizeof(int32_t)), step->sequences, D41_ENGRAM_ORDERS, 1u, kept);
	if ( step->tree != 0u )
	{
		for ( uint32_t c = 0u; c < D41_PAIR_CACHES; ++c ) (void)D41CompressedPathMoveLaunchC(D41_RATIO2_PAGE_SLOTS, D41_SLOT_BYTES, D41Grid1(rows), stream, s->latent_views[c], step->sequence_of_row, step->positions, step->sequence_row_indices, kept, step->slots, 2u, D41_SLOT_BYTES / 2u);
		(void)D41CompressedPathMoveLaunchC(D41_RATIO1_PAGE_SLOTS, D41_SLOT_BYTES, D41Grid1(rows), stream, s->latent_views[3], step->sequence_of_row, step->positions, step->sequence_row_indices, kept, step->slots, 1u, D41_SLOT_BYTES / 2u);
	}
	return D41Launched();
}
static SparkStatus D41Frequencies(float *t) { if ( D41LaunchFrequencies(t, D41_ROPE_THETA, D41_COMPRESS_THETA, D41_YARN_FACTOR, D41_YARN_ORIGINAL, D41_BETA_FAST, D41_BETA_SLOW) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); return SPARK_STATUS_OK; }
static const D41PackEntry *D41Find(const D41ModelState *s, uint32_t k, uint32_t l) { for ( uint32_t i = 0u; i < s->header.tensor_count; ++i ) if ( s->entries[i].tensor_kind == k && s->entries[i].layer_index == l ) return &s->entries[i]; return 0; }
static SparkStatus D41PackDirectoryCheck(const D41ModelState *s, const char *path)
{
	static const char *const reasons[] = { "", "has a kind or shape this stage does not read", "holds bytes or offsets that do not match its shape", "is a global tensor with a layer or a duplicate", "is not a tensor of its layer, or a duplicate", "overlaps another tensor", "overlaps its own scales" };
	uint32_t at = 0u; const int32_t chk = SparkDsv41FlashStagePackDirectoryCheck(&s->header, s->entries, &at);
	if ( chk == 0 ) return SPARK_STATUS_OK;
	if ( chk == SPARK_DSV41_FLASH_STAGEPACK_CHECK_GLOBALS ) fprintf(stderr, "sparkpipe_dsv41_flash: %s lacks the embedding, final norm or head, or holds another global tensor\n", path);
	else if ( chk == SPARK_DSV41_FLASH_STAGEPACK_CHECK_LAYER_SET ) fprintf(stderr, "sparkpipe_dsv41_flash: %s layer %u does not hold exactly the tensor kinds the stage reads\n", path, at);
	else { const D41PackEntry *e = &s->entries[at]; fprintf(stderr, "sparkpipe_dsv41_flash: %s entry %u (kind %u layer %u, %u x %u x %u, %llu + %llu bytes) %s\n", path, at, e->tensor_kind, e->layer_index, e->group_count, e->rows, e->columns, (unsigned long long)e->payload_bytes, (unsigned long long)e->scale_bytes, -chk < (int32_t)(sizeof(reasons) / sizeof(reasons[0])) ? reasons[-chk] : "fails the pack contract"); }
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}
static uint64_t D41StagePlan(void *m, uint8_t *base, uint32_t lane)
{
	D41ModelState *s = (D41ModelState *)m; (void)lane;
	const uint64_t r = s->base.max_rows, sl = s->base.slots, routes = r * D41_TOPK, scored = s->select_rows;
	const uint64_t dest = D41DestinationStride(D41_RECORDED_ROWS(s), D41_LOCAL_HEADS) * sizeof(float), exch = D41_WHOLE ? 0u : D41_TP, sp_only = D41_WHOLE ? 0u : 1u;
	const uint64_t erows = (r * D41_ENGRAM_EMBED + D41_HIDDEN - 1u) / D41_HIDDEN, frows = r < D41FusedOutputRows ? r : (uint64_t)D41FusedOutputRows;
	const uint64_t wga = r * D41_GROUP_WIDTH, wgb = frows * D41_LOCAL_HEADS * D41_HEAD_DIM;
	const uint64_t gi_b = (D41_WHOLE ? (wga > wgb ? wga : wgb) : r * 2u * D41_LOCAL_HEADS * D41_HEAD_DIM) * 2u;
	const uint64_t qg_b = (D41_ROWS ? r * D41_INDEX_PACK : D41_WHOLE ? D41_TP * r * D41_INDEX_PACK : D41_TP * r * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK)) * 2u;
	const uint64_t sparse = D41_ROWS && !D41_ENGRAM_DISK && D41_OWN_ROWS_MIN <= r ? 1u : 0u;
	const uint64_t omax = (r + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	const uint64_t arows = D41_ROWS && s->dump == 0 && (r % D41_OWN_ROWS_STEP) == 0u && D41_OWN_ROWS_MIN < r ? (omax > D41_OWN_ROWS_MIN ? omax : (uint64_t)D41_OWN_ROWS_MIN) : r;
	const uint64_t own_ok = D41_OWN_ROWS_MIN <= r ? 1u : 0u, ro_ok = D41_ROWS && own_ok ? 1u : 0u, nro_ok = !D41_ROWS && own_ok ? 1u : 0u;
	const CudaStageSlice persistent[] = {
		{ (void **)&s->streams, r * D41K_HC * D41_HIDDEN * 2u }, { (void **)&s->streams_whole, own_ok * r * D41K_HC * D41_HIDDEN * 2u }, { (void **)&s->pre_whole, own_ok * r * D41K_HC * 4u },
		{ (void **)&s->own_x, own_ok * (r / D41_TP) * D41_HIDDEN * 2u }, { (void **)&s->own_out, own_ok * (r / D41_TP) * D41_HIDDEN * 2u }, { (void **)&s->own_q, own_ok * (r / D41_TP) * (D41_QLORA + D41_HEAD_DIM) * 2u },
		{ (void **)&s->window_edges, ro_ok * D41_TP * D41_WINDOW_EDGE_ROWS * D41_HEAD_DIM * 2u }, { (void **)&s->own_c, ro_ok * (r / D41_TP) * D41_HEAD_DIM * 8u }, { (void **)&s->own_selected, own_ok * (r / D41_TP) * D41_INDEX_TOPK * 4u },
		{ (void **)&s->exchange_slot, ro_ok * r * 4u }, { (void **)&s->exchange_slot_count, (D41_ROWS ? 1u : 0u) * D41_TP * 4u }, { (void **)&s->route_output_row, ro_ok * routes * 4u },
		{ (void **)&s->exchange_count, (D41_ROWS ? 1u : 0u) * sizeof(D41Counts) }, { (void **)&s->exchange_counts, (D41_ROWS ? 1u : 0u) * D41_TP * sizeof(D41Counts) },
		{ (void **)&s->exchange_totals, (D41_ROWS ? 1u : 0u) * sizeof(D41Totals) }, { (void **)&s->exchange_quota, (D41_ROWS ? 1u : 0u) * D41_BACKUP_COPIES * D41_EXPERTS * sizeof(uint16_t) },
		{ (void **)&s->o_b_all, nro_ok * D41_LAYERS * D41_TP * D41_HIDDEN * D41_WO_A_ROWS }, { (void **)&s->o_b_all_scale, nro_ok * D41_LAYERS * D41_TP * D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK) },
		{ (void **)&s->mx.codes, D41_MX_MIN_ROWS <= r ? r * D41_MX_WIDTH : 0u }, { (void **)&s->mx.scales, D41_MX_MIN_ROWS <= r ? r * D41_MX_WIDTH / D41_FP8_BLOCK : 0u },
		{ (void **)&s->x, r * D41_HIDDEN * 2u }, { (void **)&s->xq, r * D41_HIDDEN * 2u }, { (void **)&s->kv, r * D41_HEAD_DIM * 2u }, { (void **)&s->window_kv, r * D41_HEAD_DIM * 2u },
		{ (void **)&s->mixes, (r < 64u ? 5u * r : (5u * 64u > r ? 5u * 64u : r)) * LM_HC_SINKHORN_PARTIALS(D41K_HC) * 4u }, { (void **)&s->mix_counters, r * 4u }, { (void **)&s->route_counters, 4u },
		{ (void **)&s->pre_attn, r * D41K_HC * 4u }, { (void **)&s->post_attn, r * D41K_HC * 4u }, { (void **)&s->comb_attn, r * 16u * 4u }, { (void **)&s->post_ffn, r * D41K_HC * 4u }, { (void **)&s->comb_ffn, r * 16u * 4u },
		{ (void **)&s->pre_head, r * D41K_HC * 4u }, { (void **)&s->pre_init, r * D41K_HC * 4u }, { (void **)&s->c_kv, r * D41_HEAD_DIM * 4u }, { (void **)&s->c_score, r * D41_HEAD_DIM * 4u },
		{ (void **)&s->c_latent, r * D41_HEAD_DIM * 2u }, { (void **)&s->c_latent_store, r * D41_HEAD_DIM * 2u }, { (void **)&s->emit_row, r * 4u }, { (void **)&s->bound_ratio2, r * 4u }, { (void **)&s->bound_ratio1, r * 4u },
		{ (void **)&s->rope_sc_full, r * D41K_ROPE_PAIRS * sizeof(D41Float2) }, { (void **)&s->rope_sc_compress, r * D41K_ROPE_PAIRS * sizeof(D41Float2) }, { (void **)&s->length_ratio2, sl * 4u }, { (void **)&s->length_ratio1, sl * 4u },
		{ (void **)&s->fork_ratio2, r * 4u }, { (void **)&s->offset_ratio2, r * 4u }, { (void **)&s->row_lane, r * 4u }, { (void **)&s->row_ordinal, r * 4u }, { (void **)&s->tail_row_begin, 8u }, { (void **)&s->wave_row_indices, r * 4u },
		{ (void **)&s->selected, r * D41_INDEX_TOPK * 4u }, { (void **)&s->block_mask, r * s->local_block_stride }, { (void **)&s->verify_window, (uint64_t)D41_LAYERS * D41_VERIFY_ROWS * D41_HEAD_DIM * 2u },
		{ (void **)&s->verify_c_kv, (uint64_t)D41_PAIR_CACHES * D41_VERIFY_ROWS * D41_HEAD_DIM * 4u }, { (void **)&s->verify_c_score, (uint64_t)D41_PAIR_CACHES * D41_VERIFY_ROWS * D41_HEAD_DIM * 4u },
		{ (void **)&s->landing, exch * SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(s->max_positions, 1u) * D41_HIDDEN * 2u }, { (void **)&s->ring_send, sp_only * (uint64_t)D41_RING_LANDING_ROWS * D41_HIDDEN * 2u },
		{ (void **)&s->ring_landing, exch * D41_RING_LANDING_ROWS * D41_HIDDEN * 2u }, { (void **)&s->gather_plan, (3u * sl + 1u) * 4u }, { (void **)&s->split_selected, sp_only * r * D41_INDEX_TOPK * 4u },
		{ (void **)&s->split_offsets, sp_only * r * (D41_TP + 1u) * 4u }, { (void **)&s->attn_merged, arows * D41_LOCAL_HEADS * D41_HEAD_DIM * 2u }, { (void **)&s->attn_gathered, exch * r * D41_LOCAL_HEADS * D41_HEAD_DIM * 2u }, { (void **)&s->partial, r * D41_HIDDEN * 2u },
#if !D41_WHOLE
		{ (void **)&s->expert_act, routes * D41_MOE_INTER * 2u },
#endif
		{ (void **)&s->moe_send, D41_TP * r * D41_MOE_ROW_ELEMENTS * 2u }, { (void **)&s->moe_received, D41_TP * r * D41_MOE_ROW_ELEMENTS * 2u },
		{ (void **)&s->moe_gathered, s->moe_whole != 0u ? D41_TP * (r < D41_OWN_ROWS_MIN ? r : D41_OWN_ROWS_MIN) * D41_HIDDEN * 2u : D41_TP * r * D41_HIDDEN_SLICE * 2u },
		{ (void **)&s->engram_ids, (D41_ENGRAM_DISK ? 0u : 1u) * r * D41_ENGRAM_COLUMNS * 8u }, { (void **)&s->engram_ids_next, (D41_ENGRAM_DISK ? 0u : 1u) * r * D41_ENGRAM_COLUMNS * 8u },
		{ (void **)&s->engram_slot, sparse * 2u * r * D41_ENGRAM_COLUMNS * 4u }, { (void **)&s->engram_counts, sparse * 2u * D41_TP * D41_TP * 4u }, { (void **)&s->recurrent, sl * s->recurrent_bytes }
	};
	const CudaStageSlice engram_scratch[] = {
		{ (void **)&s->engram_embed, erows * D41_HIDDEN * 2u }, { (void **)&s->engram_send, sparse * D41_TP * omax * D41_ENGRAM_COLUMNS * D41K_ENGRAM_RECORD_BYTES },
		{ (void **)&s->engram_received, sparse * D41_TP * omax * D41_ENGRAM_COLUMNS * D41K_ENGRAM_RECORD_BYTES }, { (void **)&s->engram_kv, r * D41_ENGRAM_KV_ROWS * 2u },
		{ (void **)&s->engram_kv_local, r * D41_ENGRAM_KV_LOCAL * 2u }, { (void **)&s->engram_kv_gathered, r * D41_ENGRAM_KV_ROWS * 2u }
	};
	const CudaStageSlice attn_scratch[] = {
		{ (void **)&s->q_latent, r * D41_QLORA * 2u }, { (void **)&s->qrq, r * D41_QLORA * 2u }, { (void **)&s->q_local, arows * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) * 2u }, { (void **)&s->q_gathered, qg_b },
		{ (void **)&s->idx_key, r * D41_INDEX_DIM * 2u }, { (void **)&s->idx_pack_local, r * D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM * 2u }, { (void **)&s->idx_query, r * D41_INDEX_HEADS * D41_INDEX_DIM * 2u }, { (void **)&s->idx_w_full, r * D41_INDEX_HEADS * 2u },
		{ (void **)&s->local_scores, scored * s->local_score_stride * 4u }, { (void **)&s->topk_values, s->topk_entries * 4u }, { (void **)&s->topk_positions, s->topk_entries * 4u }, { (void **)&s->local_selected, r * D41_INDEX_TOPK * 4u },
		{ (void **)&s->candidates, r * D41_INDEX_TOPK * 8u }, { (void **)&s->candidates_gathered, exch * r * D41_INDEX_TOPK * 8u }, { (void **)&s->block_scores, scored * s->local_block_stride * 4u },
		{ (void **)&s->block_local_selected, r * s->local_block_keep * 4u }, { (void **)&s->block_candidates, sp_only * r * s->local_block_keep * 8u },
		{ (void **)&s->block_gathered, exch * D41_SELECTION_CHUNK * s->local_block_keep * 8u }, { (void **)&s->block_selected, sp_only * D41_SELECTION_CHUNK * s->global_block_keep * 4u },
		{ (void **)&s->records_send, exch * dest }, { (void **)&s->records_received, (D41_WHOLE ? 1u : D41_TP) * dest }, { (void **)&s->wo_a_group, (D41_WHOLE ? 1u : 0u) * r * D41_GROUP_ROWS * 2u },
		{ (void **)&s->group_input, gi_b }, { (void **)&s->wo_a_out, r * D41_WO_A_ROWS * 2u }
	};
	const CudaStageSlice moe_scratch[] = {
		{ (void **)&s->router_logits, r * D41_EXPERTS * 4u }, { (void **)&s->route_weight, routes * 4u }, { (void **)&s->packed_weight, routes * 4u }, { (void **)&s->route_expert, routes * 4u },
		{ (void **)&s->route_global, s->moe_whole != 0u ? routes * 4u : 0u }, { (void **)&s->group_row_offset, (D41_EXPERTS + 1u) * 4u }, { (void **)&s->route_packed_row, routes * 4u }, { (void **)&s->route_source_token, routes * 4u },
		{ (void **)&s->tile_prefix_up, (D41_EXPERTS + 1u) * 4u }, { (void **)&s->tile_prefix_down, (D41_EXPERTS + 1u) * 4u }, { (void **)&s->expert_gate_up, s->moe_whole != 0u ? 0u : routes * 2u * D41_EXPERT_SLICE * 2u },
#if D41_WHOLE
		{ (void **)&s->expert_act, routes * D41_MOE_INTER * 2u },
#endif
		{ (void **)&s->expert_slice, routes * (s->moe_whole != 0u ? D41_HIDDEN : D41_HIDDEN_SLICE) * 2u }, { (void **)&s->moe_final, r * (s->moe_whole != 0u ? D41_HIDDEN : D41_HIDDEN_SLICE) * 2u },
		{ (void **)&s->shared_gate, r * D41_MOE_INTER * 2u }, { (void **)&s->shared_up, r * D41_MOE_INTER * 2u }, { (void **)&s->shared_act, r * D41_MOE_INTER * 2u }, { (void **)&s->shared_out, r * D41_HIDDEN * 2u }
	};
	const uint64_t align = CUDA_STAGE_SLICE_ALIGNMENT, prefix = (CUDA_STAGE_PLACE(persistent, base) + align - 1u) & ~(align - 1u);
	uint8_t *ov = base != 0 ? base + prefix : 0;
	const uint64_t eb = CUDA_STAGE_PLACE(engram_scratch, ov), ab = CUDA_STAGE_PLACE(attn_scratch, ov), mb = CUDA_STAGE_PLACE(moe_scratch, ov);
	uint64_t peak = eb > ab ? eb : ab;
	return prefix + (mb > peak ? mb : peak);
}
static SparkStatus D41ReadFile(const char *path, uint64_t off, void *tgt, uint64_t bytes)
{
	FILE *f = fopen(path, "rb"); SparkStatus st = SPARK_STATUS_OK;
	if ( f == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( fseeko(f, (off_t)off, SEEK_SET) != 0 || fread(tgt, 1u, (size_t)bytes, f) != bytes ) st = SPARK_STATUS_IO_ERROR;
	fclose(f);
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
static uint64_t D41FileBytes(const char *path)
{
	FILE *f = fopen(path, "rb"); uint64_t b = 0u;
	if ( f == 0 ) return 0u;
	if ( fseeko(f, 0, SEEK_END) == 0 ) b = (uint64_t)ftello(f);
	fclose(f); return b;
}
static void D41Sibling(const char *p, const char *n, char *out, size_t cap) { const char *sl = strrchr(p, '/'); snprintf(out, cap, "%.*s/%s", sl != 0 ? (int)(sl - p) : 1, sl != 0 ? p : ".", n); }
static uint32_t D41BackupRank(uint32_t c, uint32_t o, uint32_t sl) { return c == 0u ? (o + 1u + sl % (D41_TP > 1u ? D41_TP - 1u : 1u)) % D41_TP : (o + D41_TP / 2u + sl % (D41_TP > 1u ? D41_TP / 2u : 1u)) % D41_TP; }
static uint32_t D41BackupPlaces(D41ModelState *s, const uint8_t *owner, const uint8_t *slot, uint8_t *backup, uint8_t *group)
{
	const uint64_t tbl = (uint64_t)D41_LAYERS * D41_EXPERTS; const uint32_t me = s->header.tp_rank;
	s->owner_host = (uint8_t *)malloc((2u + D41_BACKUP_COPIES) * tbl);
	s->expert_at_host = (uint16_t *)malloc((uint64_t)D41_LAYERS * D41_TP * D41_LOCAL_EXPERTS * sizeof(uint16_t));
	if ( s->owner_host == 0 || s->expert_at_host == 0 ) return 0u;
	s->backup_host = s->owner_host + tbl; s->group_host = s->owner_host + (1u + D41_BACKUP_COPIES) * tbl;
	for ( uint32_t l = 0u; l < D41_LAYERS; ++l )
	{
		const uint64_t base = (uint64_t)l * D41_EXPERTS; uint16_t *at = s->expert_at_host + (uint64_t)l * D41_TP * D41_LOCAL_EXPERTS;
		uint8_t *lb = backup + (uint64_t)l * D41_BACKUP_COPIES * D41_EXPERTS;
		uint32_t placed[D41_BACKUP_COPIES][D41_TP], held[D41_EXPERTS], copies = D41HasBackupLayer(l) != 0u ? D41BackupCopies(l) : 0u;
		memset(placed, 0, sizeof(placed));
		for ( uint32_t e = 0u; e < D41_EXPERTS; ++e )
		{
			at[owner[base + e] * D41_LOCAL_EXPERTS + slot[base + e]] = (uint16_t)e; held[e] = D41_HELD_EXPERTS;
			for ( uint32_t c = 0u; c < D41_BACKUP_COPIES; ++c ) lb[c * D41_EXPERTS + e] = c < copies ? (uint8_t)D41BackupRank(c, owner[base + e], slot[base + e]) : (uint8_t)UINT8_MAX;
		}
		for ( uint32_t c = 0u; c < copies; ++c ) for ( uint32_t h = 0u; h < D41_TP; ++h ) for ( uint32_t i = 0u; i < D41_LOCAL_EXPERTS; ++i )
		{
			const uint32_t e = at[h * D41_LOCAL_EXPERTS + i], hdr = lb[c * D41_EXPERTS + e];
			if ( hdr >= D41_TP || hdr == h || placed[c][hdr] >= D41_LOCAL_EXPERTS || (c != 0u && hdr == lb[e]) ) return 0u;
			if ( hdr == me ) held[e] = D41_LOCAL_EXPERTS + c * D41_LOCAL_EXPERTS + placed[c][hdr];
			placed[c][hdr]++;
		}
		for ( uint32_t e = 0u; e < D41_EXPERTS; ++e ) group[base + e] = owner[base + e] == me ? slot[base + e] : (uint8_t)held[e];
	}
	memcpy(s->owner_host, owner, tbl); memcpy(s->backup_host, backup, (uint64_t)D41_BACKUP_COPIES * tbl); memcpy(s->group_host, group, tbl);
	return 1u;
}
static SparkStatus D41OpenExpertPlacement(D41ModelState *s, const char *pack_path)
{
	const uint64_t tbl = (uint64_t)D41_LAYERS * D41_EXPERTS, mb = (3u + D41_BACKUP_COPIES) * tbl;
	uint16_t *ids = (uint16_t *)malloc(tbl * sizeof(uint16_t)); uint8_t *maps = (uint8_t *)calloc(mb, 1u);
	uint32_t head[5], placed = (s->header.flags & SPARK_DSV41_FLASH_STAGEPACK_FLAG_PLACED_EXPERTS) != 0u ? 1u : 0u, valid = 1u;
	char path[1024]; SparkStatus st = SPARK_STATUS_OK;
	if ( ids == 0 || maps == 0 ) { free(ids); free(maps); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	for ( uint64_t i = 0u; i < tbl; ++i ) ids[i] = (uint16_t)(i % D41_EXPERTS);
	D41Sibling(pack_path, "expert_placement.bin", path, sizeof(path));
	if ( placed != 0u && (D41ReadFile(path, 0u, head, sizeof(head)) != SPARK_STATUS_OK || head[0] != SPARK_DSV41_FLASH_EXPERT_PLACEMENT_MAGIC || head[1] != 1u || head[2] != D41_LAYERS || head[3] != D41_TP || head[4] != D41_LOCAL_EXPERTS || D41ReadFile(path, sizeof(head), ids, tbl * sizeof(uint16_t)) != SPARK_STATUS_OK) ) valid = 0u;
	for ( uint32_t l = 0u; l < D41_LAYERS && valid != 0u; ++l )
		for ( uint32_t i = 0u; i < D41_EXPERTS; ++i )
		{
			const uint32_t e = ids[(uint64_t)l * D41_EXPERTS + i]; uint8_t *o = maps + (uint64_t)l * D41_EXPERTS, *sl = maps + tbl + (uint64_t)l * D41_EXPERTS;
			if ( e >= D41_EXPERTS || o[e] != 0u ) { valid = 0u; break; }
			o[e] = (uint8_t)(i / D41_LOCAL_EXPERTS + 1u); sl[e] = (uint8_t)(i % D41_LOCAL_EXPERTS);
		}
	for ( uint64_t i = 0u; i < tbl; ++i ) maps[i] = (uint8_t)(maps[i] - 1u);
	free(ids);
	if ( valid != 0u ) valid = D41BackupPlaces(s, maps, maps + tbl, maps + 2u * tbl, maps + (2u + D41_BACKUP_COPIES) * tbl);
	if ( valid == 0u ) { fprintf(stderr, "sparkpipe_dsv41_flash: %s does not place every expert of every layer on one of %u ranks, %u a rank (tools/dsv41_flash_expert_placement.py)\n", path, D41_TP, D41_LOCAL_EXPERTS); free(maps); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); }
	if ( SparkGpuMalloc((void **)&s->expert_owner, mb) != SPARK_GPU_SUCCESS || SparkGpuMemcpy(s->expert_owner, maps, mb, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_CAPACITY_EXCEEDED;
	s->expert_slot = s->expert_owner + tbl; s->expert_backup = s->expert_owner + 2u * tbl; s->expert_group = s->expert_owner + (2u + D41_BACKUP_COPIES) * tbl;
	free(maps);
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}
static SparkStatus D41OpenEngramTables(D41ModelState *s, const char *pack_path)
{
	char path[1024]; uint32_t head[5]; uint64_t rows[2]; int64_t num[8 + 48 + 48];
	const size_t mb = D41_VOCAB * sizeof(int32_t), mul_b = D41_ENGRAM_MULTIPLIERS * sizeof(int64_t), col_b = D41_ENGRAM_COLUMNS * sizeof(int64_t);
	D41Sibling(pack_path, "engram_tables.bin", path, sizeof(path));
	if ( D41ReadFile(path, 0u, head, sizeof(head)) != SPARK_STATUS_OK || head[0] != D41_ENGRAM_TABLES_MAGIC || head[1] != 1u || head[2] != D41_VOCAB || head[3] != D41_ENGRAM_COLUMNS ||
		D41ReadFile(path, sizeof(head), rows, sizeof(rows)) != SPARK_STATUS_OK || D41ReadFile(path, sizeof(head) + sizeof(rows), num, sizeof(num)) != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_dsv41_flash: %s is not the engram hash table file (tools/dsv41_flash_engram_tables.py)\n", path); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); }
	s->engram_pad = (int32_t)head[4];
	int32_t *map = (int32_t *)malloc(mb);
	if ( map == 0 || D41ReadFile(path, sizeof(head) + sizeof(rows) + sizeof(num), map, mb) != SPARK_STATUS_OK ) { free(map); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); }
	if ( SparkGpuMalloc((void **)&s->token_map, mb) != SPARK_GPU_SUCCESS || SparkGpuMemcpy(s->token_map, map, mb, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) { free(map); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	free(map);
	for ( uint32_t w = 0u; w < 2u; ++w )
	{
		D41Engram *e = &s->engram[w]; const uint64_t part = (rows[w] + D41_TP - 1u) / D41_TP, first = (uint64_t)s->base.tp_rank * part;
		e->part = part; e->table_rows = rows[w]; e->first_row = first; e->local_rows = first >= rows[w] ? 0u : (rows[w] - first < part ? rows[w] - first : part);
		if ( SparkGpuMalloc((void **)&e->multipliers, mul_b) != SPARK_GPU_SUCCESS || SparkGpuMalloc((void **)&e->primes, col_b) != SPARK_GPU_SUCCESS || SparkGpuMalloc((void **)&e->offsets, col_b) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(e->multipliers, num + w * D41_ENGRAM_MULTIPLIERS, mul_b, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(e->primes, num + 8u + w * D41_ENGRAM_COLUMNS, col_b, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(e->offsets, num + 56u + w * D41_ENGRAM_COLUMNS, col_b, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus D41OpenEngramShard(D41ModelState *s, const char *pack_path)
{
	char sha_path[1100]; D41PackHeader h;
	D41Sibling(pack_path, "engram.spengram", s->engram_path, sizeof(s->engram_path));
	snprintf(sha_path, sizeof(sha_path), "%s.digest", s->engram_path);
	s->engram_bytes = D41FileBytes(s->engram_path);
	FILE *f = fopen(sha_path, "rb"); memset(s->engram_sha256, 0, sizeof(s->engram_sha256));
	if ( f != 0 ) { if ( fread(s->engram_sha256, 1u, SPARK_SHA256_HEX_BYTES - 1u, f) != SPARK_SHA256_HEX_BYTES - 1u ) s->engram_sha256[0] = 0; fclose(f); }
	memset(&h, 0, sizeof(h));
	if ( s->engram_bytes == 0u || strlen(s->engram_sha256) != 64u || D41ReadFile(s->engram_path, 0u, &h, sizeof(h)) != SPARK_STATUS_OK || h.magic != 0x31474544u )
	{ fprintf(stderr, "sparkpipe_dsv41_flash: the engram shard %s (with its .digest) is missing or not an engram shard\n", s->engram_path); SPARK_FAIL(SPARK_STATUS_NOT_FOUND); }
	const int32_t chk = SparkDsv41FlashEngramHeaderCheck(&h, &s->header, s->base.tp_rank, s->engram_bytes);
	if ( chk != 0 || D41ReadFile(s->engram_path, h.directory_offset, s->engram_entries, sizeof(s->engram_entries)) != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_dsv41_flash: the engram shard %s is not this rank's (%u of %u) shard of the rank pack's checkpoint (check %d; shard: format %u, rank %u of %u, %u tensors)\n", s->engram_path, s->base.tp_rank, D41_TP, chk, h.format_version, h.tp_rank, h.tp_degree, h.tensor_count); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	uint32_t at = 0u;
	if ( SparkDsv41FlashEngramDirectoryCheck(s->engram_entries, s->engram_bytes, &at) != 0 ) { fprintf(stderr, "sparkpipe_dsv41_flash: engram shard %s entry %u has the wrong kind, layer, codec, shape or bytes\n", s->engram_path, at); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
	return SPARK_STATUS_OK;
}
static void D41StageRelease(void *m)
{
	D41ModelState *s = (D41ModelState *)m;
	if ( s->engram_pack != 0 ) SparkWeightdLazyPackDestroy(s->engram_pack);
	if ( s->engram_ahead.started != 0u ) { pthread_mutex_lock(&s->engram_ahead.lock); s->engram_ahead.stop = 1u; pthread_cond_signal(&s->engram_ahead.wake); pthread_mutex_unlock(&s->engram_ahead.lock); pthread_join(s->engram_ahead.thread, 0); pthread_cond_destroy(&s->engram_ahead.done); pthread_cond_destroy(&s->engram_ahead.wake); pthread_mutex_destroy(&s->engram_ahead.lock); }
	for ( uint32_t w = 0u; w < 2u; ++w ) SparkRowFileClose(s->engram_file[w]);
	void *hp[] = { s->engram_ahead_ids_host[0], s->engram_ahead_ids_host[1], s->engram_ahead_rows_host[0], s->engram_ahead_rows_host[1], s->engram_ids_host, s->engram_rows_host, s->exchange_counts_host, s->exchange_totals_host };
	void *dp[] = { s->engram_resident, s->backup_cells, s->expert_owner, s->fp8_side, s->cells, s->token_map, s->full_frequency, s->engram[0].multipliers, s->engram[0].primes, s->engram[0].offsets, s->engram[1].multipliers, s->engram[1].primes, s->engram[1].offsets };
	SparkGpuEvent ev[] = { s->counts_ready, s->shared_join, s->shared_fork };
	void *cp[] = { s->engram_calls, s->owner_host, s->expert_at_host, s->dump_streams, s->dump_routes, s->dump_weights, s->entries };
	for ( size_t i = 0u; i < sizeof(hp) / sizeof(hp[0]); ++i ) if ( hp[i] != 0 ) (void)SparkGpuFreeHost(hp[i]);
	for ( size_t i = 0u; i < sizeof(dp) / sizeof(dp[0]); ++i ) if ( dp[i] != 0 ) (void)SparkGpuFree(dp[i]);
	for ( size_t i = 0u; i < sizeof(ev) / sizeof(ev[0]); ++i ) if ( ev[i] != 0 ) (void)SparkGpuEventDestroy(ev[i]);
	if ( s->shared_stream != 0 ) (void)SparkGpuStreamDestroy(s->shared_stream);
	if ( s->dump != 0 ) fclose(s->dump);
	for ( size_t i = 0u; i < sizeof(cp) / sizeof(cp[0]); ++i ) free(cp[i]);
}
static const CudaStageKvViewDesc kD41KvDescs[4] = {
	{ 0u, 3u, 0u, D41_RATIO2_PAGE_SLOTS, D41_RATIO2_PAGE_BYTES, D41_SLOT_BYTES, 0u, offsetof(D41ModelState, latent_views), 0 },
	{ 1u, 1u, 3u, D41_RATIO1_PAGE_SLOTS, D41_RATIO1_PAGE_BYTES, D41_SLOT_BYTES, 0u, offsetof(D41ModelState, latent_views), 0 },
	{ 0u, 3u, 0u, D41_RATIO2_PAGE_SLOTS, D41_RATIO2_PAGE_BYTES, D41_SLOT_BYTES, D41_HEAD_DIM * sizeof(uint16_t), offsetof(D41ModelState, index_views), 0 },
	{ 1u, 1u, 3u, D41_RATIO1_PAGE_SLOTS, D41_RATIO1_PAGE_BYTES, D41_SLOT_BYTES, D41_HEAD_DIM * sizeof(uint16_t), offsetof(D41ModelState, index_views), 0 }
};
static SparkStatus D41StageUpload(void *model);
static const SparkGpuStageSpec kD41StageSpec = { "sparkpipe_dsv41_flash", "DSV41-STATE", 0, D41_TP, D41_HIDDEN, D41_VOCAB, D41_LAYERS, D41_EPS, 0u, 0u, 0u, (uint32_t)sizeof(D41ModelState), SPARK_STATUS_UNSUPPORTED, kD41KvDescs, (uint32_t)CUDA_STAGE_ARRAY_LEN(kD41KvDescs), D41StageAccepts, 0, 0, 0, D41StagePlan, 0, 0, 0, 0, 0, 0, D41StageUpload, D41StageRelease, D41StageRecurrentParts, D41StageReportFields, 0, 0, 0, 0, 0 };

static SparkStatus D41StageConfigure(D41ModelState *s, const SparkStageRunnerConfiguration *c, SparkStageRunnerModelGeometry *g)
{
	s->configuration = c; s->context_slots = c->max_active_sequence_count; s->max_positions = c->kv_pages_per_sequence * D41_PAGE_TOKENS;
#ifdef DEBUG
	if ( getenv("SPARK_DSV41_FLASH_LAYER_DUMP") != 0 )
	{
		s->dump = fopen(getenv("SPARK_DSV41_FLASH_LAYER_DUMP"), "wb");
		s->dump_streams = (uint16_t *)malloc((size_t)s->base.max_rows * D41K_HC * D41_HIDDEN * sizeof(uint16_t));
		s->dump_routes = (uint32_t *)malloc((size_t)s->base.max_rows * D41_TOPK * sizeof(uint32_t));
		s->dump_weights = (float *)malloc((size_t)s->base.max_rows * D41_TOPK * sizeof(float));
		if ( s->dump == 0 || s->dump_streams == 0 || s->dump_routes == 0 || s->dump_weights == 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fprintf(stderr, "sparkpipe_dsv41_flash: this rank dumps every layer's streams and routes to %s (debug; graphs off)\n", getenv("SPARK_DSV41_FLASH_LAYER_DUMP"));
	}
#endif
	const uint64_t pb = D41FileBytes(c->rank_pack_path);
	SparkStatus st = D41ReadFile(c->rank_pack_path, 0u, &s->header, sizeof(s->header));
	if ( st != SPARK_STATUS_OK || s->header.magic != SPARK_DSV41_FLASH_STAGEPACK_MAGIC || s->header.format_version != SPARK_DSV41_FLASH_STAGEPACK_FORMAT_VERSION || s->header.tp_degree != D41_TP ||
		s->header.tp_rank != c->tp_rank || s->header.hidden_dimension != D41_HIDDEN || s->header.layer_count != D41_LAYERS || s->header.vocab_count != D41_VOCAB || s->header.file_bytes != pb || s->header.tensor_count == 0u ||
		s->header.header_bytes != sizeof(s->header) || s->header.directory_entry_bytes != sizeof(D41PackEntry) || s->header.codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION || (s->header.flags & ~SPARK_DSV41_FLASH_STAGEPACK_KNOWN_FLAGS) != 0u ||
		s->header.stage_count != 1u || s->header.stage_index != 0u || s->header.first_layer_index != 0u || s->header.total_layer_count != D41_LAYERS || s->header.routed_expert_count != D41_EXPERTS ||
		s->header.linear_weight_codec != SPARK_WEIGHT_CODEC_FP8_E4M3 || s->header.expert_weight_codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1 || s->header.directory_offset < s->header.header_bytes || s->header.directory_offset > pb ||
		s->header.tensor_count > (pb - s->header.directory_offset) / sizeof(D41PackEntry) )
	{ fprintf(stderr, "sparkpipe_dsv41_flash: %s is not this rank's DSV4.1 stage pack for %u ranks of format %u (expert slices)\n", c->rank_pack_path, D41_TP, SPARK_DSV41_FLASH_STAGEPACK_FORMAT_VERSION); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	s->moe_whole = (s->header.flags & SPARK_DSV41_FLASH_STAGEPACK_FLAG_WHOLE_EXPERTS) != 0u ? 1u : 0u;
	if ( s->moe_whole != 0u && !D41_WHOLE ) { fprintf(stderr, "sparkpipe_dsv41_flash: %s gives this rank whole experts; a %u-rank build that shards the context runs expert slices\n", c->rank_pack_path, D41_TP); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	int32_t idc = SparkDsv41FlashStagePackIdentityCheck(&s->header, DSV41_FLASH_CONTRACT_SHA256);
	if ( idc == SPARK_DSV41_FLASH_STAGEPACK_CHECK_CONTRACT ) idc = SparkDsv41FlashStagePackIdentityCheck(&s->header, SPARK_DSV41_FLASH_STAGEPACK_CONTRACT_1017_SHA256);
	if ( idc != 0 ) { fprintf(stderr, "sparkpipe_dsv41_flash: %s was not packed from this build's contract (%s) or carries no model revision or source identity (check %d)\n", c->rank_pack_path, DSV41_FLASH_CONTRACT_SHA256, idc); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	s->entries = (D41PackEntry *)malloc((size_t)s->header.tensor_count * sizeof(D41PackEntry));
	if ( s->entries == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st = D41ReadFile(c->rank_pack_path, s->header.directory_offset, s->entries, (uint64_t)s->header.tensor_count * sizeof(D41PackEntry));
	if ( st == SPARK_STATUS_OK ) st = D41PackDirectoryCheck(s, c->rank_pack_path);
	if ( st == SPARK_STATUS_OK ) st = D41OpenEngramTables(s, c->rank_pack_path);
	if ( st == SPARK_STATUS_OK ) st = D41OpenEngramShard(s, c->rank_pack_path);
	if ( st == SPARK_STATUS_OK ) st = D41OpenExpertPlacement(s, c->rank_pack_path);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( SparkGpuMalloc((void **)&s->full_frequency, 2u * D41K_ROPE_PAIRS * sizeof(float)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->compress_frequency = s->full_frequency + D41K_ROPE_PAIRS;
	st = D41Frequencies(s->full_frequency);
	if ( st != SPARK_STATUS_OK ) return st;
	D41SharedSlice(s->base.tp_rank, &s->shared_first, &s->shared_width);
	s->shard.degree = D41_KV_TP; s->shard.rank = D41_KV_RANK(s); s->shard.grain = D41_GRAIN;
	s->local_score_stride = ((SparkKvShardGatherKeys(s->shard, s->max_positions) + 63u) / 64u) * 64u;
	s->select_rows = s->base.max_rows;
	if ( D41_WHOLE && (uint64_t)s->select_rows * s->local_score_stride * sizeof(float) > D41_SELECT_BYTES ) s->select_rows = (uint32_t)(D41_SELECT_BYTES / ((uint64_t)s->local_score_stride * sizeof(float)));
	if ( s->select_rows == 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->global_score_stride = ((s->max_positions + 63u) / 64u) * 64u;
	s->candidate_blocks = s->max_positions > D41_CANDIDATE_ROWS ? 1u : 0u;
	if ( s->candidate_blocks != 0u )
	{
		s->local_block_stride = ((s->local_score_stride / D41_GRAIN + 63u) / 64u) * 64u;
		s->global_block_stride = (((s->max_positions + D41_GRAIN - 1u) / D41_GRAIN + 63u) / 64u) * 64u;
		s->local_block_keep = s->local_block_stride < D41_CANDIDATE_BLOCKS ? s->local_block_stride : D41_CANDIDATE_BLOCKS;
		s->global_block_keep = s->global_block_stride < D41_CANDIDATE_BLOCKS ? s->global_block_stride : D41_CANDIDATE_BLOCKS;
		s->block_round_parts = 1u;
		while ( s->local_block_keep * (uint32_t)(sizeof(D41U32x2) / sizeof(uint16_t)) / s->block_round_parts > D41_HIDDEN ) s->block_round_parts *= 2u;
	}
	const uint64_t loc = (uint64_t)s->select_rows * LmTopkExactCandidateEntries(s->local_score_stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK);
	const uint64_t loc_b = s->candidate_blocks != 0u ? (uint64_t)s->select_rows * LmTopkExactCandidateEntries(s->local_block_stride, s->local_block_keep, LM_TOPK_EXACT_CHUNK) : 0u;
	s->topk_entries = 2u * (loc > loc_b ? loc : loc_b);
	s->ring_bytes = (uint64_t)D41_LAYERS * D41_RING_ROWS * D41_HEAD_DIM * sizeof(uint16_t);
	s->compressor_bytes = 3u * 2u * D41_HEAD_DIM * sizeof(float); s->history_bytes = 4u * sizeof(int32_t);
	s->recurrent_bytes = (s->ring_bytes + s->compressor_bytes + s->history_bytes + 255u) & ~255ull;
	s->base.arena_bytes = D41StagePlan(s, 0, 0u);
	if ( s->base.arena_bytes > c->state_budget_bytes ) { fprintf(stderr, "sparkpipe_dsv41_flash: rank state %llu bytes is over the %llu-byte budget (rows %u, slots %u, positions %u)\n", (unsigned long long)s->base.arena_bytes, (unsigned long long)c->state_budget_bytes, s->base.max_rows, s->base.slots, s->max_positions); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	const D41PackEntry *emb = D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EMBEDDING, SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER), *nrm = D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_FINAL_NORM, SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER), *hd = D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_LM_HEAD, SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER);
	if ( emb == 0 || nrm == 0 || hd == 0 ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	g->hidden = D41_HIDDEN; g->vocab = D41_VOCAB; g->total_layers = g->layer_count = D41_LAYERS; g->rms_epsilon = D41_EPS; g->pack_bytes = pb;
	g->embed_offset = emb->payload_offset; g->embed_bytes = emb->payload_bytes; g->embed_rows = emb->rows; g->embed_gather = D41_ROWS ? 1u : 0u; g->graph_ignores_gather = 1u; g->sparse_context_threshold = D41_INDEX_TOPK;
	g->head_norm_offset = nrm->payload_offset; g->head_norm_bytes = nrm->payload_bytes; g->head_offset = hd->payload_offset; g->head_bytes = hd->payload_bytes; g->head_rows = hd->rows;
	CudaStageKvGeometryC(kD41KvDescs, (uint32_t)CUDA_STAGE_ARRAY_LEN(kD41KvDescs), g);
	g->kv_shard = s->shard; g->recurrent_bytes = s->recurrent_bytes; g->tree_verify = 1u; g->tree_slot_grain = (D41_KV_TP > 1u ? 2u : 1u) * D41_GRAIN * D41_KV_TP;
	return SPARK_STATUS_OK;
}
static SparkStatus D41DenseManifest(const struct SparkWeightdManifest *m, void *ctx)
{ (void)ctx; if ( m == 0 || m->range_count != 0u ) { fprintf(stderr, "sparkpipe_dsv41_flash: the stage runner attaches the DSV4.1 packs whole (a zero-range .experts manifest)\n"); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); } return SPARK_STATUS_OK; }
static SparkStatus D41SliceEntry(SparkWeightdLazyPack *pack, const D41PackEntry *e, uint32_t scale, const void **out)
{
	const uint64_t off = scale != 0u ? e->scale_offset : e->payload_offset, b = scale != 0u ? e->scale_bytes : e->payload_bytes;
	if ( b == 0u || SparkWeightdLazyPackSlice(pack, off, b, out) != SPARK_STATUS_OK || *out == 0 ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}
static SparkStatus D41Fp8SliceAt(D41ModelState *s, const D41PackEntry *e, const void *pl, const void *sc, uint32_t rf, uint32_t rows, uint32_t cf, uint32_t cols, uint32_t widen, uint64_t *cur, D41Fp8Linear *out)
{
	const uint32_t wr = cf == 0u && e != 0 && cols == e->columns ? 1u : 0u;
	const uint32_t nw = widen != 0u && !(cols % D41_MX_TILE_K == 0u && cols <= D41_MX_WIDTH && D41_MX_MIN_ROWS <= LM_SKINNY_ROWS_WIDE) ? 1u : 0u;
	if ( e == 0 || e->weight_codec != SPARK_WEIGHT_CODEC_FP8_E4M3 || e->rows % D41_FP8_BLOCK != 0u || e->columns % D41_FP8_BLOCK != 0u || rows == 0u || cols == 0u || rf % D41_FP8_BLOCK != 0u || cf % D41_FP8_BLOCK != 0u || cols % D41_FP8_BLOCK != 0u || rf > e->rows || rows > e->rows - rf || cf > e->columns || cols > e->columns - cf || (s->fp8_side != 0 && (pl == 0 || sc == 0 || ((uintptr_t)pl % 16u) != 0u)) ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const uint64_t sb = (((uint64_t)rows * (cols / D41_FP8_BLOCK)) + 255u) & ~255ull, wb = wr != 0u ? 0u : (((uint64_t)rows * cols) + 255u) & ~255ull, db = nw != 0u ? (((uint64_t)rows * cols * sizeof(uint16_t)) + 255u) & ~255ull : 0u;
	if ( s->fp8_side != 0 )
	{
		uint8_t *rs = s->fp8_side + *cur, *w = wr != 0u ? (uint8_t *)0 : rs + sb; uint16_t *wd = nw != 0u ? (uint16_t *)(rs + sb + wb) : (uint16_t *)0;
		(void)D41Fp8SliceLaunchC(D41Grid1(rows), 0, (const uint8_t *)pl, (const uint8_t *)sc, w, rs, wd, e->columns, rf, cf, cols);
		out->scale = rs; out->weight = wr != 0u ? (const uint8_t *)pl + (uint64_t)rf * e->columns : w; out->wide = wd;
	}
	*cur += sb + wb + db;
	return SPARK_STATUS_OK;
}
static SparkStatus D41Fp8SlicePack(D41ModelState *s, SparkWeightdLazyPack *p, const D41PackEntry *e, uint32_t rf, uint32_t r, uint32_t cf, uint32_t c, uint32_t w, uint64_t *cur, D41Fp8Linear *out)
{ const void *pl = 0, *sc = 0; if ( e == 0 || D41SliceEntry(p, e, 0u, &pl) != SPARK_STATUS_OK || D41SliceEntry(p, e, 1u, &sc) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); return D41Fp8SliceAt(s, e, pl, sc, rf, r, cf, c, w, cur, out); }
static SparkStatus D41Fp8(D41ModelState *s, SparkWeightdLazyPack *p, const D41PackEntry *e, uint64_t *cur, D41Fp8Linear *out)
{ if ( e == 0 ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); return D41Fp8SlicePack(s, p, e, 0u, e->rows, 0u, e->columns, 1u, cur, out); }

#define D41_ENTRY(kind, layer) D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_##kind, layer)
#define D41_PAYLOAD(kind, layer, field) do { const D41PackEntry *f_ = D41_ENTRY(kind, layer); const void *b_ = 0; if ( f_ == 0 || D41SliceEntry(lp, f_, 0u, &b_) != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_dsv41_flash: layer %u has no " #kind "\n", layer); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); } *(const void **)&(field) = b_; } while ( 0 )
#define D41_SCALE(kind, layer, field) do { const D41PackEntry *f_ = D41_ENTRY(kind, layer); const void *b_ = 0; if ( f_ == 0 || D41SliceEntry(lp, f_, 1u, &b_) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); *(const void **)&(field) = b_; } while ( 0 )
#define D41_FP8(kind, layer, field) do { if ( D41Fp8(s, lp, D41_ENTRY(kind, layer), &cur, &(field)) != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_dsv41_flash: layer %u " #kind " is not a 32x32-block fp8 tensor\n", layer); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); } } while ( 0 )
#define D41_FP8_SLICE_EX(kind, layer, field, fr, rc, fc, cc, wd) do { const D41PackEntry *f_ = D41_ENTRY(kind, layer); if ( f_ == 0 || D41Fp8SlicePack(s, lp, f_, fr, rc == 0u ? f_->rows : rc, fc, cc == 0u ? f_->columns : cc, wd, &cur, &(field)) != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_dsv41_flash: layer %u " #kind " has no 32x32-block fp8 slice for this rank\n", layer); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); } } while ( 0 )
#define D41_FP8_NARROW(kind, layer, field, fr, rc, fc, cc) D41_FP8_SLICE_EX(kind, layer, field, fr, rc, fc, cc, 0u)
#define D41_FP8_SLICE(kind, layer, field, fr, rc, fc, cc) D41_FP8_SLICE_EX(kind, layer, field, fr, rc, fc, cc, 1u)

static SparkStatus D41BindLayers(D41ModelState *s, SparkWeightdLazyPack *lp, uint64_t *side_bytes)
{
	uint64_t cur = 0u;
	for ( uint32_t i = 0u; i < D41_LAYERS; ++i )
	{
		D41Layer *l = &s->layers[i];
		D41_PAYLOAD(ATTN_NORM, i, l->attn_norm); D41_PAYLOAD(FFN_NORM, i, l->ffn_norm); D41_PAYLOAD(Q_NORM, i, l->q_norm); D41_PAYLOAD(KV_NORM, i, l->kv_norm); D41_PAYLOAD(ATTN_SINK, i, l->sink);
		if ( D41_ENTRY(ATTN_SINK, i)->columns != D41_HEADS ) { fprintf(stderr, "sparkpipe_dsv41_flash: layer %u carries %u attention sinks, not all %u\n", i, D41_ENTRY(ATTN_SINK, i)->columns, D41_HEADS); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
		l->group_sink = l->sink + (uint64_t)(D41_ATTENTION_RANK(s) / 2u) * 2u * D41_LOCAL_HEADS; l->sink += (uint64_t)D41_ATTENTION_RANK(s) * D41_LOCAL_HEADS;
		D41_FP8(Q_A, i, l->q_a); D41_FP8(Q_B, i, l->q_b); D41_FP8(KV_A, i, l->kv_a); D41_FP8(O_B, i, l->o_b);
		for ( uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g ) D41_FP8_SLICE(O_A, i, l->o_a[g], g * D41_GROUP_ROWS, D41_GROUP_ROWS, 0u, 0u);
		D41_PAYLOAD(HC_ATTN_FN, i, l->hc_attn_fn); D41_PAYLOAD(HC_ATTN_BASE, i, l->hc_attn_base); D41_PAYLOAD(HC_ATTN_SCALE, i, l->hc_attn_scale);
		D41_PAYLOAD(HC_FFN_FN, i, l->hc_ffn_fn); D41_PAYLOAD(HC_FFN_BASE, i, l->hc_ffn_base); D41_PAYLOAD(HC_FFN_SCALE, i, l->hc_ffn_scale);
		D41_PAYLOAD(ROUTER, i, l->router); D41_PAYLOAD(ROUTER_BIAS, i, l->router_bias);
		D41_PAYLOAD(EXPERT_W13_SLICE, i, l->e_w13); D41_SCALE(EXPERT_W13_SLICE, i, l->e_w13_scale); D41_PAYLOAD(EXPERT_W2_SLICE, i, l->e_w2); D41_SCALE(EXPERT_W2_SLICE, i, l->e_w2_scale);
		D41_FP8_SLICE(SHARED_W1, i, l->sh_w1, s->shared_first, s->shared_width, 0u, 0u); D41_FP8_SLICE(SHARED_W3, i, l->sh_w3, s->shared_first, s->shared_width, 0u, 0u);
		if ( D41_SHARED_ROUTED != 0u && s->moe_whole == 0u )
		{
			const uint32_t rs = D41_SHARED_ROUTED != 0u ? D41_TP : 0u;
			for ( uint32_t src = 0u; src < rs; ++src ) { uint32_t f, w; D41SharedSlice(src, &f, &w); D41_FP8_SLICE(SHARED_W2, i, l->sh_w2_part[src], s->base.tp_rank * D41_HIDDEN_SLICE, D41_HIDDEN_SLICE, f, w); }
		}
		else D41_FP8_SLICE(SHARED_W2, i, l->sh_w2, 0u, 0u, s->shared_first, s->shared_width);
		if ( D41_ROWS )
		{
			uint32_t sf, sw; D41SharedPart(s->base.tp_rank, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, &sf, &sw);
			D41_FP8_NARROW(SHARED_W1, i, l->sh_w1_split, sf, sw, 0u, 0u); D41_FP8_NARROW(SHARED_W3, i, l->sh_w3_split, sf, sw, 0u, 0u); D41_FP8_NARROW(SHARED_W2, i, l->sh_w2_split, 0u, 0u, sf, sw);
		}
		if ( D41KvSource(i) ) { D41_PAYLOAD(COMPRESSOR_WKV, i, l->c_wkv); D41_PAYLOAD(COMPRESSOR_NORM, i, l->c_norm); D41_PAYLOAD(INDEXER_WK, i, l->idx_wk); D41_PAYLOAD(INDEXER_K_NORM, i, l->idx_kn); if ( D41Ratio(i) > 1u ) D41_PAYLOAD(COMPRESSOR_WGATE, i, l->c_wgate); }
		if ( D41Ratio(i) > 0u && D41IndexSource(i) ) { D41_FP8(INDEXER_Q_B, i, l->idx_q_b); D41_PAYLOAD(INDEXER_WEIGHTS_PROJ, i, l->idx_wp); }
	}
	*side_bytes = cur;
	return SPARK_STATUS_OK;
}
static SparkStatus D41EngramPlane(D41ModelState *s, const D41PackEntry *e, uint32_t scale, uint64_t *res, const void **out)
{
	const uint64_t off = scale != 0u ? e->scale_offset : e->payload_offset, b = scale != 0u ? e->scale_bytes : e->payload_bytes, ch = 32ull << 20;
	if ( !D41_ENGRAM_DISK ) return D41SliceEntry(s->engram_pack, e, scale, out);
	*out = 0; if ( b == 0u ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( s->engram_resident != 0 )
	{
		uint8_t *bn = (uint8_t *)malloc((size_t)(b < ch ? b : ch)), *tgt = s->engram_resident + *res;
		SparkStatus st = bn != 0 ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
		for ( uint64_t d = 0u; d < b && st == SPARK_STATUS_OK; d += ch )
		{
			const uint64_t pc = b - d < ch ? b - d : ch; st = D41ReadFile(s->engram_path, off + d, bn, pc);
			if ( st == SPARK_STATUS_OK && SparkGpuMemcpy(tgt + d, bn, (size_t)pc, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
		}
		free(bn); if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st); *out = tgt;
	}
	*res += (b + 255u) & ~255ull;
	return SPARK_STATUS_OK;
}
static SparkStatus D41BindEngram(D41ModelState *s, uint64_t *cur, uint64_t *res, const SparkStageRunnerConfiguration *c)
{
	(void)c;
	for ( uint32_t w = 0u; w < 2u; ++w )
	{
		const D41PackEntry *em = &s->engram_entries[w * 4u], *wkv = &s->engram_entries[w * 4u + 1u], *q = &s->engram_entries[w * 4u + 2u], *k = &s->engram_entries[w * 4u + 3u];
		D41Engram *e = &s->engram[w]; const void *b = 0, *wp = 0, *ws = 0;
		if ( em->rows != e->local_rows || em->columns != D41_ENGRAM_HEAD_DIM || wkv->rows != D41_ENGRAM_KV_ROWS || wkv->columns != D41_ENGRAM_EMBED || q->rows != D41K_HC || q->columns != D41_HIDDEN )
		{ fprintf(stderr, "sparkpipe_dsv41_flash: engram shard layer %u holds %u rows of %u, expected %llu of %u\n", w == 0u ? 1u : 14u, em->rows, em->columns, (unsigned long long)e->local_rows, D41_ENGRAM_HEAD_DIM); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
		if ( !D41_ENGRAM_DISK ) { if ( D41SliceEntry(s->engram_pack, em, 0u, &b) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); e->payload = (const uint8_t *)b; }
		else if ( em->payload_bytes != (uint64_t)em->rows * D41_ENGRAM_HEAD_DIM ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		if ( D41EngramPlane(s, em, 1u, res, &b) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		e->scale = (const uint8_t *)b;
		if ( D41EngramPlane(s, q, 0u, res, &b) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		e->q_weight = (const uint16_t *)b;
		if ( D41EngramPlane(s, k, 0u, res, &b) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		e->k_weight = (const uint16_t *)b;
		if ( D41EngramPlane(s, wkv, 0u, res, &wp) != SPARK_STATUS_OK || D41EngramPlane(s, wkv, 1u, res, &ws) != SPARK_STATUS_OK ||
			D41Fp8SliceAt(s, wkv, wp, ws, s->base.tp_rank * D41_ENGRAM_KV_LOCAL, D41_ENGRAM_KV_LOCAL, 0u, D41_ENGRAM_EMBED, 1u, cur, &e->wkv) != SPARK_STATUS_OK ||
			(D41_WHOLE && D41Fp8SliceAt(s, wkv, wp, ws, 0u, D41_ENGRAM_KV_ROWS, 0u, D41_ENGRAM_EMBED, 0u, cur, &e->wkv_whole) != SPARK_STATUS_OK) ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus D41OpenEngramRows(D41ModelState *s)
{
	for ( uint32_t w = 0u; w < 2u; ++w )
	{
		const D41PackEntry *em = &s->engram_entries[w * 4u];
		const SparkRowFileOptions opt = { em->payload_offset, em->rows, D41_ENGRAM_HEAD_DIM, D41_ENGRAM_CACHE_ROWS, D41_ENGRAM_READERS, 0u };
		const SparkStatus st = SparkRowFileOpen(s->engram_path, &opt, &s->engram_file[w]);
		if ( st != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_dsv41_flash: the engram rows of layer %u in %s could not be opened for direct reads status=%d\n", w == 0u ? 1u : 14u, s->engram_path, (int)st); return st; }
	}
	return SPARK_STATUS_OK;
}
static SparkStatus D41EngramBuffers(D41ModelState *s)
{
	const uint64_t ids = (uint64_t)s->base.max_rows * D41_ENGRAM_COLUMNS * sizeof(int64_t), rows = (uint64_t)s->base.max_rows * D41_ENGRAM_COLUMNS * D41_ENGRAM_HEAD_DIM;
	s->engram_calls = (D41EngramCall *)calloc(2u * ((size_t)s->base.max_rows + 1u), sizeof(D41EngramCall));
	if ( s->engram_calls == 0 || SparkGpuHostAlloc((void **)&s->engram_ids_host, ids, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS || SparkGpuHostAlloc((void **)&s->engram_rows_host, rows, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(s->engram_ids_host, 0, ids); memset(s->engram_rows_host, 0, rows);
	if ( SparkGpuHostGetDevicePointer((void **)&s->engram_ids, s->engram_ids_host, 0u) != SPARK_GPU_SUCCESS || SparkGpuHostGetDevicePointer((void **)&s->engram_rows, s->engram_rows_host, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( s->base.max_rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS ) return SPARK_STATUS_OK;
	for ( uint32_t w = 0u; w < 2u; ++w )
	{
		if ( SparkGpuHostAlloc((void **)&s->engram_ahead_ids_host[w], ids, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS || SparkGpuHostAlloc((void **)&s->engram_ahead_rows_host[w], rows, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		memset(s->engram_ahead_ids_host[w], 0, ids); memset(s->engram_ahead_rows_host[w], 0, rows);
		if ( SparkGpuHostGetDevicePointer((void **)&s->engram_ahead_ids[w], s->engram_ahead_ids_host[w], 0u) != SPARK_GPU_SUCCESS || SparkGpuHostGetDevicePointer((void **)&s->engram_ahead_rows[w], s->engram_ahead_rows_host[w], 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	pthread_mutex_init(&s->engram_ahead.lock, 0); pthread_cond_init(&s->engram_ahead.wake, 0); pthread_cond_init(&s->engram_ahead.done, 0);
	if ( pthread_create(&s->engram_ahead.thread, 0, D41EngramAheadWork, s) != 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->engram_ahead.started = 1u;
	return SPARK_STATUS_OK;
}
static SparkStatus D41AttachEngram(D41ModelState *s, const SparkStageRunnerConfiguration *c)
{
	SparkWeightdLazyAttachRequest req; SparkWeightdLazyPackOptions opt; memset(&req, 0, sizeof(req)); memset(&opt, 0, sizeof(opt));
	memcpy(req.identity.pack_sha256, s->engram_sha256, SPARK_SHA256_HEX_BYTES);
	snprintf(req.identity.model, sizeof(req.identity.model), "%s", "deepseek-v4.1-flash-engram"); snprintf(req.identity.revision, sizeof(req.identity.revision), "%s", "official");
	req.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION; req.identity.arena_bytes = s->engram_bytes; req.identity.topology = D41_TP;
	if ( strlen(s->engram_path) >= sizeof(req.pack_path) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memcpy(req.pack_path, s->engram_path, strlen(s->engram_path) + 1u);
	opt.timeout_nanoseconds = SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS; opt.manifest_check = D41DenseManifest; opt.manifest_check_context = s;
	return SparkWeightdLazyPackCreate(c->weights.socket_path, &req, &opt, &s->engram_pack);
}
static SparkStatus D41PackCells(D41ModelState *s, SparkWeightdLazyPack *lp)
{
	const uint32_t kinds[2] = { SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EXPERT_W13_SLICE, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EXPERT_W2_SLICE };
	const uint32_t whole = s->moe_whole, groups = whole != 0u ? D41_LOCAL_EXPERTS : D41_EXPERTS;
	const uint32_t rows[2] = { 2u * (whole != 0u ? D41_MOE_INTER : D41_EXPERT_SLICE), whole != 0u ? D41_HIDDEN : D41_HIDDEN_SLICE }, cols[2] = { D41_HIDDEN, D41_MOE_INTER };
	const uint64_t bytes[2] = { D41CellPackBytes(groups, rows[0], cols[0]), D41CellPackBytes(groups, rows[1], cols[1]) };
	uint8_t *place[D41_LAYERS][2], *scratch = 0; uint64_t sep = 0u, inp = 0u;
	for ( uint32_t i = 0u; i < D41_LAYERS; ++i ) for ( uint32_t m = 0u; m < 2u; ++m )
	{
		const D41PackEntry *e = D41Find(s, kinds[m], i); void *reg = 0; place[i][m] = 0;
		if ( e == 0 || e->group_count != groups || e->rows != rows[m] || e->columns != cols[m] / 2u || e->weight_codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
		{ fprintf(stderr, "sparkpipe_dsv41_flash: layer %u expert tensor %u is not %u experts x %u rows x %u MXFP4 columns\n", i, m, groups, rows[m], cols[m]); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
		if ( e->scale_offset == e->payload_offset + e->payload_bytes && e->payload_bytes + e->scale_bytes == bytes[m] && SparkWeightdLazyPackPrivateSlice(lp, e->payload_offset, bytes[m], &reg) == SPARK_STATUS_OK ) { place[i][m] = (uint8_t *)reg; inp += bytes[m]; }
		else sep += bytes[m];
	}
	s->cells_bytes = sep;
	if ( (sep != 0u && SparkGpuMalloc((void **)&s->cells, sep) != SPARK_GPU_SUCCESS) || (inp != 0u && SparkGpuMalloc((void **)&scratch, bytes[0] > bytes[1] ? bytes[0] : bytes[1]) != SPARK_GPU_SUCCESS) )
	{ fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for the expert cells could not be allocated\n", (unsigned long long)sep); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	sep = 0u;
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < D41_LAYERS && st == SPARK_STATUS_OK; ++i )
	{
		D41Layer *l = &s->layers[i]; const uint8_t *pl[2] = { l->e_w13, l->e_w2 }, *sc[2] = { l->e_w13_scale, l->e_w2_scale }; const uint8_t **cl[2] = { &l->e_w13_cells, &l->e_w2_cells };
		for ( uint32_t m = 0u; m < 2u; ++m )
		{
			uint8_t *tgt = place[i][m];
			if ( tgt != 0 ) { const uint64_t pb = (uint64_t)groups * rows[m] * cols[m] / 2u; if ( SparkGpuMemcpy(scratch, tgt, bytes[m], SPARK_GPU_COPY_DEVICE_TO_DEVICE) != SPARK_GPU_SUCCESS || D41CellPackMxfp4(scratch, scratch + pb, tgt, groups, rows[m], cols[m], 0) != LM_LAUNCH_OK ) { st = SPARK_STATUS_INTERNAL_ERROR; break; } }
			else { tgt = s->cells + sep; sep += bytes[m]; if ( D41CellPackMxfp4(pl[m], sc[m], tgt, groups, rows[m], cols[m], 0) != LM_LAUNCH_OK ) { st = SPARK_STATUS_INTERNAL_ERROR; break; } }
			*cl[m] = tgt;
		}
		l->e_w13 = l->e_w13_scale = l->e_w2 = l->e_w2_scale = 0;
	}
	if ( st == SPARK_STATUS_OK && D41_BACKUP_LAYERS != 0u && whole != 0u )
	{
		const uint32_t bl = D41_BACKUP_LAYERS; const uint64_t g13 = bytes[0] / groups, g2 = bytes[1] / groups, cb = (uint64_t)D41_LOCAL_EXPERTS * (g13 + g2);
		uint64_t tc = 0u, off = 0u;
		for ( uint32_t i = 0u; i < bl; ++i ) tc += D41BackupCopies(i);
		if ( SparkGpuMalloc((void **)&s->backup_cells, tc * cb) != SPARK_GPU_SUCCESS ) { s->backup_cells = 0; fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for backup expert copies could not be allocated\n", (unsigned long long)(tc * cb)); st = SPARK_STATUS_CAPACITY_EXCEEDED; }
		else
		{
			for ( uint32_t i = 0u; i < bl; ++i ) { const uint64_t cp = D41BackupCopies(i); s->layers[i].e_w13_backup = s->backup_cells + off; s->layers[i].e_w2_backup = s->backup_cells + off + cp * D41_LOCAL_EXPERTS * g13; off += cp * cb; }
			s->backup_group13 = g13; s->backup_group2 = g2; s->backup_filled = 0u;
		}
	}
	if ( SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS && st == SPARK_STATUS_OK ) st = SPARK_STATUS_INTERNAL_ERROR;
	if ( scratch != 0 ) (void)SparkGpuFree(scratch);
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	fprintf(stderr, "DSV41-CELLS rank=%u experts=%s in_place_bytes=%llu separate_bytes=%llu\n", s->base.tp_rank, whole != 0u ? "whole" : "slices", (unsigned long long)inp, (unsigned long long)s->cells_bytes);
	return SPARK_STATUS_OK;
}
static SparkStatus D41StageBind(void *m, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *g)
{
	D41ModelState *s = (D41ModelState *)m; (void)g;
	uint64_t bytes = 0u, res = 0u;
	const size_t chb = 3u * D41_TP * D41_TP * sizeof(uint32_t), thb = sizeof(D41Totals) + (size_t)D41_BACKUP_COPIES * D41_TP * D41_EXPERTS * sizeof(uint16_t);
	SparkStatus st = D41_ENGRAM_DISK ? SPARK_STATUS_OK : D41AttachEngram(s, s->configuration);
	if ( st != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_dsv41_flash: weightd refused the engram shard %s status=%d\n", s->engram_path, (int)st); return st; }
	st = D41BindLayers(s, lp, &bytes);
	if ( st == SPARK_STATUS_OK ) st = D41BindEngram(s, &bytes, &res, s->configuration);
	if ( st != SPARK_STATUS_OK ) return st;
	s->fp8_side_bytes = bytes; s->engram_resident_bytes = res;
	if ( res != 0u && SparkGpuMalloc((void **)&s->engram_resident, res) != SPARK_GPU_SUCCESS ) { s->engram_resident = 0; fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for the engram scales and projections could not be allocated\n", (unsigned long long)res); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( SparkGpuMalloc((void **)&s->fp8_side, bytes) != SPARK_GPU_SUCCESS ) { s->fp8_side = 0; fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for the fp8 row scales, slices and bf16 widenings could not be allocated\n", (unsigned long long)bytes); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	bytes = res = 0u;
	st = D41BindLayers(s, lp, &bytes);
	if ( st == SPARK_STATUS_OK ) st = D41BindEngram(s, &bytes, &res, s->configuration);
	if ( st == SPARK_STATUS_OK && D41_ENGRAM_DISK ) st = D41OpenEngramRows(s);
	if ( st == SPARK_STATUS_OK ) st = D41PackCells(s, lp);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( D41_ROWS && SparkGpuHostAlloc((void **)&s->exchange_counts_host, chb, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS ) { s->exchange_counts_host = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( D41_ROWS && SparkGpuHostAlloc((void **)&s->exchange_totals_host, thb, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS ) { s->exchange_totals_host = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	s->exchange_quota_host = D41_ROWS ? (uint16_t *)(s->exchange_totals_host + 1) : 0;
	if ( D41_ROWS && SparkGpuEventCreateWithFlags(&s->counts_ready, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ) { s->counts_ready = 0; SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( SparkGpuStreamCreateWithFlags(&s->shared_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS || SparkGpuEventCreateWithFlags(&s->shared_fork, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS || SparkGpuEventCreateWithFlags(&s->shared_join, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS ) { fprintf(stderr, "sparkpipe_dsv41_flash: the %llu-byte rank state could not be allocated\n", (unsigned long long)s->base.arena_bytes); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	st = SparkGpuStageAllocate(&kD41StageSpec, s);
	if ( st == SPARK_STATUS_OK && D41_ENGRAM_DISK ) st = D41EngramBuffers(s);
	return st;
}
static SparkStatus D41StageUpload(void *m)
{
	D41ModelState *s = (D41ModelState *)m; const size_t ib = (size_t)s->base.max_rows * D41K_HC * sizeof(float);
	float *init = (float *)calloc((size_t)s->base.max_rows * D41K_HC, sizeof(float));
	if ( init == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t r = 0u; r < s->base.max_rows; ++r ) init[(uint64_t)r * D41K_HC] = 1.0f;
	const SparkGpuError e = SparkGpuMemcpy(s->pre_init, init, ib, SPARK_GPU_COPY_HOST_TO_DEVICE);
	free(init);
	if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}
#undef D41_FP8_SLICE
#undef D41_FP8_NARROW
#undef D41_FP8_SLICE_EX
#undef D41_FP8
#undef D41_SCALE
#undef D41_PAYLOAD
#undef D41_ENTRY
static uint32_t D41StageGraphKey(void *m, const SparkStageRunnerStep *step)
{
	(void)m;
	if ( step->commit != 0u && step->sequences > 1u && step->rows > step->sequences ) return 0u;
	return step->commit == 0u && step->last_rows_only == 0u && step->sequences == 1u && step->rows > 1u && step->rows <= D41_VERIFY_ROWS ? 2u : 1u;
}
static SparkStatus D41StageTapPlan(void *m, const SparkStageRunnerTapPlan *plan)
{
	D41ModelState *state = (D41ModelState *)m; int16_t out[D41_LAYERS]; uint32_t i, reach = UINT32_MAX;
	if ( state == 0 || plan == 0 || plan->first_row == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( i = 0u; i < D41_LAYERS; ++i ) out[i] = -1;
	for ( i = 0u; i < plan->entry_count; ++i )
	{
		const uint32_t l = plan->entries[i].layer;
		if ( plan->entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL ) continue;
		if ( plan->entries[i].form != SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT || l >= D41_LAYERS ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		out[l] = (int16_t)i;
		if ( l >= D41_CANDIDATE_SOURCE && D41TailReach(l + 1u) < reach ) reach = D41TailReach(l + 1u);
	}
	memcpy(state->tap_output, out, sizeof(out)); state->taps = 1u; state->tap_slab = plan->capture != 0u ? plan->slab : 0; state->tap_stride = plan->row_stride_elements; state->tap_first_row = plan->first_row; state->tap_reach = reach;
	fprintf(stderr, "sparkpipe_dsv41_flash: taps entries=%u capture=%u; layer outputs are the mean of the %u streams, valid on the last %u positions of a tail wave\n", plan->entry_count, plan->capture, D41K_HC, reach);
	return SPARK_STATUS_OK;
}
static SparkStatus D41StageOpen(const SparkStageRunnerModelOpen *req, void **m, SparkStageRunnerModelGeometry *g)
{
	const SparkStageRunnerConfiguration *c = req->configuration;
	if ( D41StageAccepts(c) == 0u || c->stage_count != 1u || c->tp_degree != D41_TP || c->max_input_row_count == 0u || c->state_budget_bytes == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	D41ModelState *s = (D41ModelState *)calloc(1u, sizeof(D41ModelState));
	if ( s == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*m = s; s->base.services = req->services; s->base.spec = &kD41StageSpec; s->base.tp_degree = c->tp_degree; s->base.tp_rank = c->tp_rank; s->base.max_rows = c->max_input_row_count;
	s->base.slots = c->resident_sequence_capacity > c->max_active_sequence_count ? c->resident_sequence_capacity : c->max_active_sequence_count;
	memset(g, 0, sizeof(*g));
	return D41StageConfigure(s, c, g);
}
static SparkStatus D41StageStep(void *m, const SparkStageRunnerStep *step, SparkDeviceQueue *stream) { D41Frame f; return D41ScheduleRun(&kD41ScheduleOps, m, step, stream, &f); }
static SparkStatus D41StageStepBegin(void *m, const SparkStageRunnerStep *step, void *f, void *stream) { return D41StageBegin(m, step, stream, f); }
static SparkStatus D41StageStepWave(void *m, void *f, void *stream, uint32_t *more) { (void)stream; return D41StageWave(m, f, more); }
static SparkStatus D41StageStepLayer(void *m, void *f, uint32_t l, void *stream) { (void)stream; return D41ScheduleLayerC(&kD41ScheduleOps, m, f, l); }
static SparkStatus D41StageStepWaveEnd(void *m, void *f, void *stream) { (void)stream; return D41StageWaveEnd(m, f); }
static SparkStatus D41StageStepEnd(void *m, void *f, SparkStatus st, void *stream) { (void)stream; return D41StageEnd(m, f, st); }
static inline const SparkStageRunnerModelInterface *D41StageInterface(void)
{
	static const SparkStageRunnerModelInterface t = SPARK_GPU_STAGE_INTERFACE_BASE("sparkpipe_dsv41_flash", "deepseek-v4.1-flash", "official",
		D41StageOpen, SparkGpuStageDenseManifest, D41StageBind, D41StageStep, SparkGpuStageAttachKv, SparkGpuStageReport, D41StageCheckErrors,
		D41StageStepBegin, D41StageStepLayer, D41StageStepEnd, D41Frame, .graph_key = D41StageGraphKey, .keep_rows = D41StageKeepRows,
		.tap_plan = D41StageTapPlan, .wave = D41StageStepWave, .wave_end = D41StageStepWaveEnd);
	return &t;
}
