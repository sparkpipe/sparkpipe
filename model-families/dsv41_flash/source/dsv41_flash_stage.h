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
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/cell_mma.cuh"
#include "inference/kernels/hc.cuh"
#include "inference/kernels/index_score.cuh"
#include "inference/kernels/index_shard.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_exact.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/weight_codec.h"
#include "inference/kernels/formats/mxfp8.h"
#include "runtime/gemm.cuh"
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
	LmKvAccessError *host_error;
	LmKvShardView latent_views[4], index_views[4];
	FILE *dump;
	uint16_t *dump_streams;
	uint32_t *dump_routes;
	float *dump_weights;
	SparkKvShard shard;
} D41ModelState;

static uint32_t D41Blocks(uint64_t elements)
{
	const uint32_t blocks = LmGridBlocksC(elements, D41_THREADS);
	return blocks < 1024u ? (blocks == 0u ? 1u : blocks) : 1024u;
}

static SparkStatus D41LaunchedAt(uint32_t line)
{
	const SparkGpuError error = SparkGpuPeekAtLastError();
	if ( error == SPARK_GPU_SUCCESS )
		return SPARK_STATUS_OK;
	fprintf(stderr, "sparkpipe_dsv41_flash: CUDA error seen at line %u: %s\n", line, SparkGpuGetErrorString(error));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

#define D41Launched() D41LaunchedAt(__LINE__)

static int32_t D41ProjectSkip(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, uint32_t row_invariant, SparkGpuStream stream,
	const uint32_t *skip_sequence, const uint32_t *skip_context, const uint32_t *skip_position, uint32_t skip_max_context)
{
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_invariant != 0u || (output_dimension <= 32u && rows <= 64u) )
	{
		LmSkinnyArguments args;
		memset(&args, 0, sizeof(args));
		args.weight = (const uint8_t *)weight;
		args.activation = source;
		args.output_bf16 = destination;
		args.output_f32 = destination_f32;
		args.scale = LmScaleTensorNone();
		args.rows = rows;
		args.input_dimension = input_dimension;
		args.output_dimension = output_dimension;
		args.skip_sequence_of_row = skip_sequence;
		args.skip_context_length = skip_context;
		args.skip_row_position = skip_position;
		args.skip_max_context = skip_max_context;
		const int32_t status = LmSkinnyLaunchC(LM_FMT_BF16, &args, stream, row_invariant != 0u || rows > LM_SKINNY_ROWS_WIDE ? 1u : 0u, 1u);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
		LM_LAUNCH_REFUSE("dsv41 linear: the skinny kernel refused %u rows of a %u x %u projection; waves of up to %u rows and row-invariant waves run "
			"on it, so the weight and activation need 16-byte alignment and an input that is a multiple of 8\n", rows, output_dimension, input_dimension,
			LM_SKINNY_ROWS_WIDE);
	}
	const int32_t status = LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination, destination_f32, rows,
		input_dimension, output_dimension, 0u, 0u, multiprocessors, stream);
	if ( status != LM_LAUNCH_ERR_SHAPE )
		return status;
	LM_LAUNCH_REFUSE("dsv41 linear: the stream GEMM refused %u rows of a %u x %u projection; prefill waves run on it, so the input must be a multiple "
		"of 64, the output even and the operands 16-byte aligned\n", rows, output_dimension, input_dimension);
}

static inline int32_t D41Project(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32,
	uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t multiprocessors, uint32_t row_invariant, SparkGpuStream stream)
{
	return D41ProjectSkip(weight, source, destination, destination_f32, rows, input_dimension, output_dimension, multiprocessors, row_invariant, stream, 0, 0, 0, 0u);
}

static uint32_t D41MxReady(const D41Mx *mx, uint32_t rows, uint32_t input_dimension, uint32_t row_invariant);

static uint32_t D41RowsAttention(const D41ModelState *state)
{
	return D41_ROWS && state->own_rows != 0u && D41MxReady(&state->mx, state->own_rows, D41_QLORA, state->row_invariant) != 0u ? 1u : 0u;
}

static uint32_t D41AttentionSplitOwn(const D41ModelState *state, const SparkStageRunnerStep *step)
{
	const uint32_t rows = step->rows;
	const uint32_t split = (rows + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	return D41_ROWS && state->own_rows == 0u && step->commit != 0u && state->dump == 0 && state->row_invariant == 0u &&
		rows > 160u && state->own_out != 0 && split * D41_TP <= state->base.max_rows &&
		D41MxReady(&state->mx, split, D41_QLORA, state->row_invariant) != 0u ? split : 0u;
}

static uint32_t D41MxReady(const D41Mx *mx, uint32_t rows, uint32_t input_dimension, uint32_t row_invariant)
{
	return mx != 0 && mx->codes != 0 && rows >= D41_MX_MIN_ROWS &&
		(row_invariant == 0u || (D41_WHOLE && rows <= 128u)) && input_dimension % D41_MX_TILE_K == 0u &&
		input_dimension <= D41_MX_WIDTH ? 1u : 0u;
}

static uint32_t D41MxSmallReady(const D41Mx *mx, const D41Fp8Linear *linear, const void *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension)
{
	return rows != 0u && rows <= 256u && input_dimension % D41_MX_TILE_K == 0u && output_dimension != 0u && (output_dimension & 1u) == 0u &&
		(((uintptr_t)mx->codes | (uintptr_t)linear->weight) & 15u) == 0u && (((uintptr_t)mx->scales | (uintptr_t)linear->scale | (uintptr_t)destination) & 3u) == 0u ? 1u : 0u;
}

static int32_t D41LaunchMxBatch(D41MxBatchDesc desc, uint32_t count, uint32_t rows, SparkGpuStream stream)
{
	uint32_t acc = 0u;
	const uint32_t my = (rows + 15u) / 16u;
	for ( uint32_t i = 0u; i < 4u; ++i )
	{
		if ( i < count ) acc += (desc.out_dim[i] + 15u) / 16u;
		desc.tile_end[i] = acc;
	}
	if ( acc * my < 48u )
	{
		acc = 0u;
		for ( uint32_t i = 0u; i < 4u; ++i )
		{
			if ( i < count ) acc += (desc.out_dim[i] + 7u) / 8u;
			desc.tile_end[i] = acc;
		}
		return D41MxGemmBatch16LaunchC(8u, D41Grid2(acc, my), stream, &desc, rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	return D41MxGemmBatch16LaunchC(16u, D41Grid2(acc, my), stream, &desc, rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static int32_t D41LaunchMxSmallC(uint32_t out_f32, uint32_t wide, const D41Mx *mx, const D41Fp8Linear *first, void *first_dst, uint32_t first_dim,
	const D41Fp8Linear *second, void *second_dst, uint32_t second_dim, uint32_t rows, uint32_t input_dimension, uint32_t out_stride,
	uint32_t out_col, const uint32_t *skip_seq, const uint32_t *skip_ctx, const uint32_t *skip_pos, uint32_t skip_max, SparkGpuStream stream)
{
	const uint8_t *w2 = second != 0 ? second->weight : (const uint8_t *)0;
	const uint8_t *s2 = second != 0 ? second->scale : (const uint8_t *)0;
	SparkGpuError error;
	if ( wide != 0u )
		error = D41MxGemmSmallLaunchC(32u, out_f32,
			D41Grid2((first_dim + 63u) / 64u + (second_dim != 0u ? (second_dim + 63u) / 64u : 0u), (rows + 31u) / 32u), stream,
			mx->codes, mx->scales, first->weight, first->scale, first_dst, first_dim, w2, s2, second_dst, second_dim, rows, input_dimension,
			out_stride, out_col, skip_seq, skip_ctx, skip_pos, skip_max);
	else
		error = D41MxGemmSmallLaunchC(16u, out_f32,
			D41Grid2((first_dim + 31u) / 32u + (second_dim != 0u ? (second_dim + 31u) / 32u : 0u), (rows + 15u) / 16u), stream,
			mx->codes, mx->scales, first->weight, first->scale, first_dst, first_dim, w2, s2, second_dst, second_dim, rows, input_dimension,
			out_stride, out_col, skip_seq, skip_ctx, skip_pos, skip_max);
	return error == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static int32_t D41LinearMxEx(const D41Fp8Linear *linear, const D41Mx *mx, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream, uint32_t out_stride, uint32_t out_col,
	const uint32_t *skip_sequence, const uint32_t *skip_context, const uint32_t *skip_position, uint32_t skip_max_context,
	uint32_t row_invariant)
{
	LmWeightPrefetchNote(stream, linear->weight, (uint64_t)output_dimension * input_dimension);
	if ( (rows <= 16u || row_invariant != 0u) && D41MxSmallReady(mx, linear, destination, rows, input_dimension, output_dimension) != 0u &&
		((out_stride | out_col) & 1u) == 0u )
	{
		D41MxBatchDesc desc;
		memset(&desc, 0, sizeof(desc));
		desc.act[0] = mx->codes; desc.act_scale[0] = mx->scales;
		desc.w[0] = linear->weight; desc.ws[0] = linear->scale; desc.out[0] = destination;
		desc.in_dim[0] = input_dimension; desc.out_dim[0] = output_dimension;
		desc.out_stride[0] = out_stride != 0u ? out_stride : output_dimension;
		desc.out_col[0] = out_col;
		desc.skip_seq = skip_sequence; desc.skip_len = skip_context; desc.skip_bound = skip_position;
		desc.skip_max = skip_max_context; desc.skip_grp = 0u;
		return D41LaunchMxBatch(desc, 1u, rows, stream);
	}
	if ( D41MxSmallReady(mx, linear, destination, rows, input_dimension, output_dimension) != 0u &&
		((out_stride | out_col) & 1u) == 0u &&
		((rows + 31u) / 32u) * ((output_dimension + 127u) / 128u) < multiprocessors )
		return D41LaunchMxSmallC(0u, (rows > 16u && ((rows + 31u) / 32u) * ((output_dimension + 63u) / 64u) >= multiprocessors) ? 1u : 0u,
			mx, linear, destination, output_dimension, (const D41Fp8Linear *)0, (void *)0, 0u, rows, input_dimension, out_stride, out_col,
			skip_sequence, skip_context, skip_position, skip_max_context, stream);
	return D41MxGemmDenseGrid(mx->codes, mx->scales, linear->weight, linear->scale, destination, rows, input_dimension, output_dimension, out_stride, out_col,
		multiprocessors, mx->grid != 0u ? mx->grid : multiprocessors, stream);
}

static inline int32_t D41LinearMx(const D41Fp8Linear *linear, const D41Mx *mx, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream)
{
	return D41LinearMxEx(linear, mx, destination, rows, input_dimension, output_dimension, multiprocessors, stream, 0u, 0u, 0, 0, 0, 0u, 0u);
}

static int32_t D41LinearMxF32(const D41Fp8Linear *linear, const D41Mx *mx, float *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, SparkGpuStream stream, uint32_t row_invariant)
{
	LmWeightPrefetchNote(stream, linear->weight, (uint64_t)output_dimension * input_dimension);
	if ( D41MxSmallReady(mx, linear, destination, rows, input_dimension, output_dimension) == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	return D41LaunchMxSmallC(1u, (rows > 16u && row_invariant == 0u) ? 1u : 0u, mx, linear, destination, output_dimension, (const D41Fp8Linear *)0, (void *)0,
		0u, rows, input_dimension, 0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, stream);
}

static int32_t D41SkinnyLinear(const D41Fp8Linear *linear, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t output_row_stride, uint32_t output_column_offset, uint32_t row_invariant, SparkGpuStream stream)
{
	LmSkinnyArguments args;
	memset(&args, 0, sizeof(args));
	args.weight = linear->weight;
	args.activation = source;
	args.output_bf16 = destination;
	args.scale = LmScaleTensorBlockUe8m0(linear->scale, 1u, output_dimension, input_dimension, 1u, LM_MXFP8_GROUP);
	args.rows = rows;
	args.input_dimension = input_dimension;
	args.output_dimension = output_dimension;
	args.output_row_stride = output_row_stride;
	args.output_column_offset = output_column_offset;
	return LmSkinnyLaunchC(LM_FMT_MXFP8, &args, stream, row_invariant, 1u);
}

static int32_t D41Linear(const D41Fp8Linear *linear, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, uint32_t row_invariant, const D41Mx *mx, SparkGpuStream stream)
{
	if ( D41MxReady(mx, rows, input_dimension, row_invariant) != 0u )
	{
		const int32_t status = D41MxQuantize(source, mx->codes, mx->scales, (uint64_t)rows * input_dimension, stream);
		return status != LM_LAUNCH_OK ? status : D41LinearMxEx(linear, mx, destination, rows, input_dimension, output_dimension, multiprocessors, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, row_invariant);
	}
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_invariant != 0u )
	{
		const int32_t status = D41SkinnyLinear(linear, source, destination, rows, input_dimension, output_dimension, 0u, 0u, row_invariant, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
		LM_LAUNCH_REFUSE("dsv41 fp8 linear: the skinny kernel refused %u rows of a %u x %u projection; waves of up to %u rows and row-invariant waves "
			"run on it, so the weight needs 16-byte alignment, an input that is a multiple of 32 and a ue8m0 scale for every 32-wide block\n", rows,
			output_dimension, input_dimension, LM_SKINNY_ROWS_WIDE);
	}
	if ( linear->wide == 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmStreamGemmDenseC(LM_FMT_BF16_B32, linear->wide, LmScaleTensorNone(), source, destination, (float *)0, rows, input_dimension,
		output_dimension, 0u, 0u, multiprocessors, stream);
}

static LmSkinnyDenseTarget D41Target(const D41Fp8Linear *linear, uint16_t *destination, uint32_t input_dimension, uint32_t output_dimension)
{
	LmSkinnyDenseTarget target;
	memset(&target, 0, sizeof(target));
	target.weight = linear->weight;
	target.output_bf16 = destination;
	target.output_dimension = output_dimension;
	target.scale = LmScaleTensorBlockUe8m0(linear->scale, 1u, output_dimension, input_dimension, 1u, LM_MXFP8_GROUP);
	return target;
}

static int32_t D41LinearPairMxEx(const D41Fp8Linear *first, const D41Fp8Linear *second, const D41Mx *mx, uint16_t *first_destination,
	uint16_t *second_destination, uint32_t rows, uint32_t input_dimension, uint32_t first_dimension, uint32_t second_dimension,
	uint32_t multiprocessors, SparkGpuStream stream,
	const uint32_t *second_skip_sequence, const uint32_t *second_skip_context, const uint32_t *second_skip_position, uint32_t second_skip_max_context,
	uint32_t row_invariant)
{
	LmWeightPrefetchNote(stream, first->weight, (uint64_t)first_dimension * input_dimension);
	LmWeightPrefetchNote(stream, second->weight, (uint64_t)second_dimension * input_dimension);
	if ( (rows <= 16u || row_invariant != 0u) &&
		D41MxSmallReady(mx, first, first_destination, rows, input_dimension, first_dimension) != 0u &&
		D41MxSmallReady(mx, second, second_destination, rows, input_dimension, second_dimension) != 0u )
	{
		D41MxBatchDesc desc;
		memset(&desc, 0, sizeof(desc));
		desc.act[0] = mx->codes; desc.act_scale[0] = mx->scales;
		desc.w[0] = first->weight; desc.ws[0] = first->scale; desc.out[0] = first_destination;
		desc.in_dim[0] = input_dimension; desc.out_dim[0] = first_dimension; desc.out_stride[0] = first_dimension;
		desc.act[1] = mx->codes; desc.act_scale[1] = mx->scales;
		desc.w[1] = second->weight; desc.ws[1] = second->scale; desc.out[1] = second_destination;
		desc.in_dim[1] = input_dimension; desc.out_dim[1] = second_dimension; desc.out_stride[1] = second_dimension;
		desc.skip_seq = second_skip_sequence; desc.skip_len = second_skip_context; desc.skip_bound = second_skip_position;
		desc.skip_max = second_skip_max_context; desc.skip_grp = 1u;
		return D41LaunchMxBatch(desc, 2u, rows, stream);
	}
	if ( D41MxSmallReady(mx, first, first_destination, rows, input_dimension, first_dimension) != 0u &&
		D41MxSmallReady(mx, second, second_destination, rows, input_dimension, second_dimension) != 0u &&
		((rows + 31u) / 32u) * (((first_dimension + 127u) / 128u) + ((second_dimension + 127u) / 128u)) < multiprocessors )
		return D41LaunchMxSmallC(0u, (rows > 16u && ((rows + 31u) / 32u) * (((first_dimension + 63u) / 64u) + ((second_dimension + 63u) / 64u)) >= multiprocessors) ? 1u : 0u,
			mx, first, first_destination, first_dimension, second, second_destination, second_dimension, rows, input_dimension, 0u, 0u,
			second_skip_sequence, second_skip_context, second_skip_position, second_skip_max_context, stream);
	const int32_t status = D41LinearMx(first, mx, first_destination, rows, input_dimension, first_dimension, multiprocessors, stream);
	return status != LM_LAUNCH_OK ? status : D41LinearMxEx(second, mx, second_destination, rows, input_dimension, second_dimension, multiprocessors, stream,
		0u, 0u, second_skip_sequence, second_skip_context, second_skip_position, second_skip_max_context, 0u);
}

static inline int32_t D41LinearPairMx(const D41Fp8Linear *first, const D41Fp8Linear *second, const D41Mx *mx, uint16_t *first_destination,
	uint16_t *second_destination, uint32_t rows, uint32_t input_dimension, uint32_t first_dimension, uint32_t second_dimension,
	uint32_t multiprocessors, SparkGpuStream stream)
{
	return D41LinearPairMxEx(first, second, mx, first_destination, second_destination, rows, input_dimension, first_dimension, second_dimension,
		multiprocessors, stream, 0, 0, 0, 0u, 0u);
}

static int32_t D41LinearPairEx(const D41Fp8Linear *first, const D41Fp8Linear *second, const uint16_t *source, uint16_t *first_destination,
	uint16_t *second_destination, uint32_t rows, uint32_t input_dimension, uint32_t first_dimension, uint32_t second_dimension,
	uint32_t multiprocessors, uint32_t row_invariant, const D41Mx *mx, SparkGpuStream stream,
	const uint32_t *second_skip_sequence, const uint32_t *second_skip_context, const uint32_t *second_skip_position, uint32_t second_skip_max_context)
{
	if ( D41MxReady(mx, rows, input_dimension, row_invariant) != 0u )
	{
		const int32_t status = D41MxQuantize(source, mx->codes, mx->scales, (uint64_t)rows * input_dimension, stream);
		return status != LM_LAUNCH_OK ? status : D41LinearPairMxEx(first, second, mx, first_destination, second_destination, rows, input_dimension,
			first_dimension, second_dimension, multiprocessors, stream, second_skip_sequence, second_skip_context, second_skip_position,
			second_skip_max_context, row_invariant);
	}
	if ( rows <= LM_SKINNY_ROWS_WIDE || row_invariant != 0u )
	{
		const LmSkinnyDenseTarget targets[2] = { D41Target(first, first_destination, input_dimension, first_dimension),
			D41Target(second, second_destination, input_dimension, second_dimension) };
		const int32_t status = LmSkinnyDenseMultiC(LM_FMT_MXFP8, targets, 2u, source, rows, input_dimension, stream, row_invariant, 0u,
			second_skip_max_context != 0u ? 1u : LM_SKINNY_MULTI_MAX, second_skip_sequence, second_skip_context, second_skip_position, second_skip_max_context);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
		LM_LAUNCH_REFUSE("dsv41 fp8 pair: the fused launch refused %u rows of %u + %u outputs over %u inputs; waves of up to %u rows and row-invariant "
			"waves run on it, so both weights need 16-byte alignment, an input that is a multiple of 32 and a ue8m0 scale for every 32-wide block\n",
			rows, first_dimension, second_dimension, input_dimension, LM_SKINNY_ROWS_WIDE);
	}
	const int32_t status = D41Linear(first, source, first_destination, rows, input_dimension, first_dimension, multiprocessors, 0u, (const D41Mx *)0,
		stream);
	return status != LM_LAUNCH_OK ? status :
		D41Linear(second, source, second_destination, rows, input_dimension, second_dimension, multiprocessors, 0u, (const D41Mx *)0, stream);
}

static inline int32_t D41LinearPair(const D41Fp8Linear *first, const D41Fp8Linear *second, const uint16_t *source, uint16_t *first_destination,
	uint16_t *second_destination, uint32_t rows, uint32_t input_dimension, uint32_t first_dimension, uint32_t second_dimension,
	uint32_t multiprocessors, uint32_t row_invariant, const D41Mx *mx, SparkGpuStream stream)
{
	return D41LinearPairEx(first, second, source, first_destination, second_destination, rows, input_dimension, first_dimension, second_dimension,
		multiprocessors, row_invariant, mx, stream, 0, 0, 0, 0u);
}

static void D41RmsNorm(const uint16_t *input, const uint16_t *weight, uint16_t *output, uint32_t rows, uint32_t width, SparkGpuStream stream)
{
	(void)NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream,
		input, (const uint16_t *)0, weight, (uint16_t *)0, output, width, width, D41_EPS);
}

static void D41Fp8Qdq(uint16_t *data, uint64_t elements, SparkGpuStream stream)
{
	(void)SparkDsv41FlashLaunchFp8Qdq(stream, data, elements);
}

static int32_t D41LinearF32(const D41Fp8Linear *linear, const uint16_t *source, float *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t row_invariant, SparkGpuStream stream)
{
	LmSkinnyArguments args;
	memset(&args, 0, sizeof(args));
	args.weight = linear->weight;
	args.activation = source;
	args.output_f32 = destination;
	args.scale = LmScaleTensorBlockUe8m0(linear->scale, 1u, output_dimension, input_dimension, 1u, LM_MXFP8_GROUP);
	args.rows = rows;
	args.input_dimension = input_dimension;
	args.output_dimension = output_dimension;
	return LmSkinnyLaunchC(LM_FMT_MXFP8, &args, stream, row_invariant, 1u);
}

static inline void D41Fp8QdqCopy(const uint16_t *source, uint16_t *data, uint64_t elements, SparkGpuStream stream)
{
	(void)SparkDsv41FlashLaunchFp8QdqCopy(stream, source, data, elements);
}

static int32_t D41QdqLinear(const D41Fp8Linear *linear, uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension, uint32_t multiprocessors, uint32_t row_invariant, const D41Mx *mx, SparkGpuStream stream)
{
	if ( D41MxReady(mx, rows, input_dimension, row_invariant) == 0u )
		D41Fp8Qdq(source, (uint64_t)rows * input_dimension, stream);
	return D41Linear(linear, source, destination, rows, input_dimension, output_dimension, multiprocessors, row_invariant, mx, stream);
}

static uint32_t D41NormParts(uint32_t rows, uint32_t width)
{
	return rows <= D41_NORM_SPLIT_ROWS ? width / D41_THREADS : 1u;
}

static void D41QKvNormRopeQdq(const uint16_t *q_in, const uint16_t *q_w, uint16_t *q_qdq, uint8_t *mx_codes, uint8_t *mx_scales,
	const uint16_t *kv_in, const uint16_t *kv_w, const uint32_t *positions, const float *freq, uint16_t *kv_out, uint32_t rows, SparkGpuStream stream,
	const D41Float2 *rope_sc)
{
	const uint32_t q_parts = D41NormParts(rows, D41_QLORA);
	(void)D41QKvNormRopeQdqLaunchC(D41Grid2(rows, q_parts + 1u), (D41_QLORA + 8u) * sizeof(float), stream,
		q_in, q_w, q_qdq, mx_codes, mx_scales, D41_QLORA, q_parts, kv_in, kv_w, positions, freq, kv_out, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, D41_EPS,
		rope_sc);
}

static void D41CollapseNormQdq(const uint16_t *streams, const float *pre, const uint16_t *weight, uint16_t *output, uint16_t *quantized,
	uint32_t rows, SparkGpuStream stream, uint8_t *mx_codes, uint8_t *mx_scales)
{
	D41_STATIC_ASSERT(D41_HIDDEN % D41_THREADS == 0u, "the hidden row splits evenly over the norm block");
	(void)D41RmsNormQdqLaunchC(D41Grid2(rows, D41NormParts(rows, D41_HIDDEN)), (D41_HIDDEN + 8u) * sizeof(float),
		stream, (const uint16_t *)0, streams, pre, weight, output, quantized, D41_HIDDEN, D41_EPS, mx_codes, mx_scales);
}

static void D41Rope(uint16_t *data, uint32_t rows, uint32_t heads, uint32_t head_stride, uint32_t rope_offset,
	const uint32_t *positions, int32_t shift, const float *frequency, uint32_t inverse, const uint32_t *row_valid, SparkGpuStream stream,
	const D41Float2 *rope_sc)
{
	(void)D41RopeRowsLaunchC(D41Grid2(rows, heads), stream, data, heads, head_stride, rope_offset, positions, shift,
		frequency, inverse, row_valid, rope_sc);
}

static const float *D41CollapsePre(const D41ModelState *state, uint32_t index, D41Part part)
{
	return part == D41_FFN_PART ? state->pre_attn : index == 0u ? state->pre_init : state->pre_head;
}

static SparkStatus D41HcMixes(D41ModelState *state, const uint16_t *streams, const float *fn, const float *base, const float *scale,
	float *pre, float *post, float *comb, uint32_t rows, SparkGpuStream stream)
{
	if ( LmHcSinkhornMixes4C(streams, fn, scale, base, state->mixes, pre, post, comb, rows, D41_HIDDEN, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS,
		stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static void D41EngramFetch(void *argument)
{
	const D41EngramCall *call = (const D41EngramCall *)argument;
	D41ModelState *state = call->state;
	if ( SparkRowFileFetch(state->engram_file[call->which], state->engram_ids_host, (uint64_t)call->rows * D41_ENGRAM_COLUMNS,
		(int64_t)state->engram[call->which].first_row, state->engram_rows_host, D41_ENGRAM_HEAD_DIM) != SPARK_STATUS_OK )
		state->engram_failed = 1u;
}

static void *D41EngramAheadWork(void *argument)
{
	D41ModelState *state = (D41ModelState *)argument;
	D41EngramAhead *ahead = &state->engram_ahead;
	pthread_mutex_lock(&ahead->lock);
	for ( ;; )
	{
		while ( ahead->stop == 0u && ahead->pending == 0u )
			pthread_cond_wait(&ahead->wake, &ahead->lock);
		if ( ahead->stop != 0u )
			break;
		const uint32_t which = (ahead->pending & 1u) != 0u ? 0u : 1u, rows = ahead->rows;
		ahead->pending &= ~(1u << which);
		ahead->busy = 1u;
		pthread_mutex_unlock(&ahead->lock);
		const SparkStatus status = SparkRowFileFetch(state->engram_file[which], state->engram_ahead_ids_host[which],
			(uint64_t)rows * D41_ENGRAM_COLUMNS, (int64_t)state->engram[which].first_row, state->engram_ahead_rows_host[which], D41_ENGRAM_HEAD_DIM);
		pthread_mutex_lock(&ahead->lock);
		ahead->busy = 0u;
		ahead->finished |= 1u << which;
		if ( status != SPARK_STATUS_OK )
			ahead->failed |= 1u << which;
		pthread_cond_broadcast(&ahead->done);
	}
	pthread_mutex_unlock(&ahead->lock);
	return 0;
}

static void D41EngramAheadStart(void *argument)
{
	const D41EngramCall *call = (const D41EngramCall *)argument;
	D41EngramAhead *ahead = &call->state->engram_ahead;
	pthread_mutex_lock(&ahead->lock);
	while ( ahead->busy != 0u )
		pthread_cond_wait(&ahead->done, &ahead->lock);
	ahead->rows = call->rows;
	ahead->pending = 3u;
	ahead->finished = 0u;
	ahead->failed = 0u;
	pthread_cond_signal(&ahead->wake);
	pthread_mutex_unlock(&ahead->lock);
}

static void D41EngramAheadJoin(void *argument)
{
	const D41EngramCall *call = (const D41EngramCall *)argument;
	D41EngramAhead *ahead = &call->state->engram_ahead;
	pthread_mutex_lock(&ahead->lock);
	while ( (ahead->finished & (1u << call->which)) == 0u )
		pthread_cond_wait(&ahead->done, &ahead->lock);
	if ( (ahead->failed & (1u << call->which)) != 0u )
		call->state->engram_failed = 1u;
	pthread_mutex_unlock(&ahead->lock);
}

static const uint32_t *D41ForkPositions(const D41ModelState *state, const SparkStageRunnerStep *step, uint32_t ratio)
{
	return step->tree != 0u ? (ratio == 2u ? state->fork_ratio2 : step->fork_positions) : (const uint32_t *)0;
}

static const uint32_t *D41SlotOffsets(const D41ModelState *state, const SparkStageRunnerStep *step, uint32_t ratio)
{
	return step->tree != 0u ? (ratio == 2u ? state->offset_ratio2 : step->slot_offsets) : (const uint32_t *)0;
}

static void D41EngramHash(D41ModelState *state, uint32_t which, const SparkStageRunnerStep *step, int64_t *ids, SparkGpuStream stream)
{
	const D41Engram *engram = &state->engram[which];
	if ( step->tree != 0u )
		(void)D41TreeNgramHashLaunchC(D41Grid1((step->rows + 63u) / 64u), stream, step->token_ids, state->token_map, step->positions,
			step->parent_rows, step->recurrent_index, (const int32_t *)(state->recurrent + state->ring_bytes + state->compressor_bytes),
			(uint32_t)(state->recurrent_bytes / sizeof(int32_t)), engram->multipliers, engram->primes, engram->offsets, ids, step->rows,
			D41_ENGRAM_ORDERS, D41_ENGRAM_HEADS, state->engram_pad);
	else
		(void)D41NgramHashLaunchC(D41Grid1((step->rows + 63u) / 64u), stream, step->token_ids, state->token_map, step->positions,
			state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
			(const int32_t *)(state->recurrent + state->ring_bytes + state->compressor_bytes), (uint32_t)(state->recurrent_bytes / sizeof(int32_t)),
			engram->multipliers, engram->primes, engram->offsets, ids, step->rows, D41_ENGRAM_ORDERS, D41_ENGRAM_HEADS, state->engram_pad, -1, 0u);
}

static D41EngramCall *D41EngramCallOf(D41ModelState *state, uint32_t which, uint32_t rows)
{
	D41EngramCall *call = &state->engram_calls[(uint64_t)which * (state->base.max_rows + 1u) + rows];
	call->state = state;
	call->which = which;
	call->rows = rows;
	return call;
}

static SparkStatus D41EngramAheadBegin(D41ModelState *state, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	state->engram_ahead_step = 0u;
	if ( state->engram_ahead.started == 0u || step->rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS )
		return SPARK_STATUS_OK;
	for ( uint32_t which = 0u; which < 2u; ++which )
		D41EngramHash(state, which, step, state->engram_ahead_ids[which], stream);
	if ( SparkGpuLaunchHostFunc(stream, D41EngramAheadStart, D41EngramCallOf(state, 0u, step->rows)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	state->engram_ahead_step = step->rows;
	return D41Launched();
}

static void D41NgramHistory(D41ModelState *state, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	(void)D41NgramHistoryLaunchC(D41Grid1((step->sequences + 63u) / 64u), stream, step->token_ids, state->token_map, step->sequence_row_begin,
		step->sequence_row_indices, step->recurrent_index,
		(int32_t *)(state->recurrent + state->ring_bytes + state->compressor_bytes), (uint32_t)(state->recurrent_bytes / sizeof(int32_t)),
		step->sequences, D41_ENGRAM_ORDERS, step->commit, (const uint32_t *)0);
}

static SparkStatus D41EngramPlanExchange(D41ModelState *state, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	uint32_t *counts_host = state->exchange_counts_host + D41_TP * D41_TP;
	const size_t counts_bytes = 2u * D41_TP * D41_TP * sizeof(uint32_t);
	for ( uint32_t which = 0u; which < 2u; ++which )
		(void)D41EngramSlotsLaunchC(D41_TP, D41Grid1(D41_TP), stream, which == 0u ? state->engram_ids : state->engram_ids_next, step->rows,
			state->own_rows, D41_ENGRAM_COLUMNS, state->engram[which].part, state->engram[which].table_rows,
			state->engram_slot + (uint64_t)which * state->base.max_rows * D41_ENGRAM_COLUMNS, state->engram_counts + which * D41_TP * D41_TP);
	if ( D41Launched() != SPARK_STATUS_OK ||
		SparkGpuMemcpyAsync(counts_host, state->engram_counts, counts_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		uint32_t capacity = 0u;
		for ( uint32_t index = 0u; index < D41_TP * D41_TP; ++index )
			capacity = counts_host[which * D41_TP * D41_TP + index] > capacity ? counts_host[which * D41_TP * D41_TP + index] : capacity;
		capacity = capacity != 0u ? (capacity + 7u) / 8u * 8u : 8u;
		if ( capacity > state->own_rows * D41_ENGRAM_COLUMNS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		state->engram_capacity[which] = capacity;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41EngramExchange(D41ModelState *state, uint32_t which, const int64_t *ids, const SparkStageRunnerStep *step,
	SparkGpuStream stream)
{
	const D41Engram *engram = &state->engram[which];
	const uint32_t own = state->own_rows, capacity = state->engram_capacity[which];
	const uint32_t *slot = state->engram_slot + (uint64_t)which * state->base.max_rows * D41_ENGRAM_COLUMNS;
	SparkStatus status;
	(void)D41EngramPackLaunchC(D41Grid1(step->rows), stream, ids, slot, engram->payload, engram->scale, own, D41_ENGRAM_COLUMNS,
		engram->first_row, engram->local_rows, capacity, state->engram_send);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, capacity, D41K_ENGRAM_RECORD_BYTES / 2u,
			state->engram_send, state->engram_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41EngramUnpackLaunchC(D41Grid2(own, D41_ENGRAM_COLUMNS), stream, ids, slot, state->engram_received, step->rows,
		state->own_first, D41_ENGRAM_COLUMNS, engram->part, engram->table_rows, capacity, state->engram_kv_local);
	if ( D41QdqLinear(&engram->wkv_whole, state->engram_kv_local, state->engram_kv, own, D41_ENGRAM_EMBED, D41_ENGRAM_KV_ROWS,
		step->multiprocessors, state->row_invariant, &state->mx, stream) != LM_LAUNCH_OK ||
		SparkDsv41FlashLaunchEngramGate(stream, state->streams + (uint64_t)state->own_first * D41K_HC * D41_HIDDEN, state->engram_kv,
		engram->q_weight, engram->k_weight, own, D41K_HC, D41_HIDDEN, D41_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41EngramApply(D41ModelState *state, uint32_t which, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	const D41Engram *engram = &state->engram[which];
	const uint32_t split = rows <= D41_ENGRAM_SPLIT_ROWS ? 1u : 0u;
	const uint32_t ar_rows = split != 0u ? 2u * rows : (rows * D41_ENGRAM_EMBED + D41_HIDDEN - 1u) / D41_HIDDEN;
	const uint32_t ar_width = split != 0u ? D41_ENGRAM_HALF : D41_HIDDEN;
	const uint32_t ahead = state->engram_ahead_step == rows ? 1u : 0u;
	const uint32_t own = D41_WHOLE && split == 0u && state->row_invariant == 0u ? state->own_rows : 0u;
	const int64_t *ids = !D41_ENGRAM_DISK && which != 0u ? state->engram_ids_next : state->engram_ids;
	const uint64_t embed_bytes = own != 0u ? (uint64_t)own * D41_TP * D41_ENGRAM_EMBED * sizeof(uint16_t) :
		(uint64_t)ar_rows * ar_width * sizeof(uint16_t);
	SparkStatus status;
	if ( ahead == 0u && (D41_ENGRAM_DISK || which == 0u) )
		D41EngramHash(state, which, step, state->engram_ids, stream);
	if ( !D41_ENGRAM_DISK && which == 0u )
	{
		D41EngramHash(state, 1u, step, state->engram_ids_next, stream);
		D41NgramHistory(state, step, stream);
		if ( own != 0u && D41EngramPlanExchange(state, step, stream) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !D41_ENGRAM_DISK && own != 0u )
		return D41EngramExchange(state, which, ids, step, stream);
	(void)SparkGpuMemsetAsync(state->engram_embed, 0, embed_bytes, stream);
	if ( ahead != 0u )
	{
		if ( SparkGpuLaunchHostFunc(stream, D41EngramAheadJoin, D41EngramCallOf(state, which, rows)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41NgramGatherFetchedE8m0LaunchC(D41Grid2(rows, D41_ENGRAM_COLUMNS), stream, state->engram_ahead_ids[which],
			state->engram_ahead_rows[which], engram->scale, state->engram_embed, engram->first_row, engram->local_rows, D41_ENGRAM_COLUMNS,
			D41_ENGRAM_HEAD_DIM);
	}
	else if ( D41_ENGRAM_DISK )
	{
		if ( SparkGpuLaunchHostFunc(stream, D41EngramFetch, D41EngramCallOf(state, which, rows)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41NgramGatherFetchedE8m0LaunchC(D41Grid2(rows, D41_ENGRAM_COLUMNS), stream, state->engram_ids, state->engram_rows, engram->scale,
			state->engram_embed, engram->first_row, engram->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	}
	else
		(void)D41NgramGatherE8m0LaunchC(D41Grid2(rows, D41_ENGRAM_COLUMNS), stream, ids, engram->payload, engram->scale,
			state->engram_embed, engram->first_row, engram->local_rows, D41_ENGRAM_COLUMNS, D41_ENGRAM_HEAD_DIM);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK && own != 0u )
	{
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16, 2u * own * D41_TP, D41_ENGRAM_HALF,
			state->engram_embed, state->engram_kv_local);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( D41QdqLinear(&engram->wkv_whole, state->engram_kv_local, state->engram_kv, own, D41_ENGRAM_EMBED, D41_ENGRAM_KV_ROWS,
			step->multiprocessors, state->row_invariant, &state->mx, stream) != LM_LAUNCH_OK ||
			SparkDsv41FlashLaunchEngramGate(stream, state->streams + (uint64_t)state->own_first * D41K_HC * D41_HIDDEN, state->engram_kv,
			engram->q_weight, engram->k_weight, own, D41K_HC, D41_HIDDEN, D41_EPS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return D41Launched();
	}
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, ar_rows, ar_width, state->engram_embed,
			state->engram_embed);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( D41QdqLinear(&engram->wkv, state->engram_embed, state->engram_kv_local, rows, D41_ENGRAM_EMBED, D41_ENGRAM_KV_LOCAL,
		step->multiprocessors, state->row_invariant, &state->mx, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows * D41_ENGRAM_KV_PARTS,
		D41_ENGRAM_KV_LOCAL / D41_ENGRAM_KV_PARTS, state->engram_kv_local, state->engram_kv_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_ENGRAM_KV_ROWS / 8u), rows, 1u, 0u, 1u, stream, state->engram_kv_gathered,
		state->engram_kv, rows, D41_ENGRAM_KV_LOCAL, D41_TP, 0u);
	if ( state->own_pad != 0u )
	{
		const uint64_t pad_bytes = (uint64_t)state->own_pad * D41_ENGRAM_KV_ROWS * sizeof(uint16_t);
		(void)SparkGpuMemsetAsync(state->engram_kv + (uint64_t)rows * D41_ENGRAM_KV_ROWS, 0, pad_bytes, stream);
	}
	if ( SparkDsv41FlashLaunchEngramGate(stream, state->streams + (uint64_t)state->own_first * D41K_HC * D41_HIDDEN,
		state->engram_kv + (uint64_t)state->own_first * D41_ENGRAM_KV_ROWS, engram->q_weight, engram->k_weight,
		state->own_rows != 0u ? state->own_rows : rows, D41K_HC, D41_HIDDEN, D41_EPS) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41Compress(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step,
	SparkGpuStream stream)
{
	const uint32_t rows = step->rows, ratio = D41Ratio(index), cache = D41CacheIndex(index), sms = step->multiprocessors;
	float *compressor_state = (float *)(state->recurrent + state->ring_bytes) + (uint64_t)cache * 2u * D41_HEAD_DIM;
	const uint32_t state_stride = (uint32_t)(state->recurrent_bytes / sizeof(float));
	if ( D41_ROWS && state->own_rows != 0u && state->x_complete == 0u )
	{
		const uint32_t own = state->own_rows;
		float *own_kv = state->own_c, *own_score = state->own_c + (uint64_t)own * D41_HEAD_DIM;
		SparkStatus status;
		if ( D41Project(layer->c_wkv, state->own_x, 0, own_kv, own, D41_HIDDEN, D41_HEAD_DIM, sms, state->row_invariant, stream) != LM_LAUNCH_OK ||
			(ratio > 1u && D41Project(layer->c_wgate, state->own_x, 0, own_score, own, D41_HIDDEN, D41_HEAD_DIM, sms, state->row_invariant, stream) !=
			LM_LAUNCH_OK) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, 2u * D41_HEAD_DIM, own_kv, state->c_kv);
		if ( status == SPARK_STATUS_OK && ratio > 1u )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, 2u * D41_HEAD_DIM, own_score, state->c_score);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	else if ( ratio > 1u && (rows <= LM_SKINNY_ROWS_WIDE || state->row_invariant != 0u) )
	{
		LmSkinnyDenseTarget targets[2];
		memset(targets, 0, sizeof(targets));
		targets[0].weight = (const uint8_t *)layer->c_wkv;
		targets[0].output_f32 = state->c_kv;
		targets[0].output_dimension = D41_HEAD_DIM;
		targets[0].scale = LmScaleTensorNone();
		targets[1].weight = (const uint8_t *)layer->c_wgate;
		targets[1].output_f32 = state->c_score;
		targets[1].output_dimension = D41_HEAD_DIM;
		targets[1].scale = LmScaleTensorNone();
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, targets, 2u, state->x, rows, D41_HIDDEN, stream, state->row_invariant, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( D41Project(layer->c_wkv, state->x, 0, state->c_kv, rows, D41_HIDDEN, D41_HEAD_DIM, sms, state->row_invariant, stream) != LM_LAUNCH_OK ||
		(ratio > 1u && D41Project(layer->c_wgate, state->x, 0, state->c_score, rows, D41_HIDDEN, D41_HEAD_DIM, sms, state->row_invariant, stream) != LM_LAUNCH_OK) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t save_inline = ratio > 1u && step->commit != 0u && step->tree == 0u && rows == 1u ? 1u : 0u;
	(void)D41CompressorRowsLaunchC(D41Grid1(rows), stream, state->c_kv, state->c_score, state->c_latent, state->emit_row,
		compressor_state, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
		step->recurrent_index, ratio, state_stride, D41_HEAD_DIM, step->tree != 0u ? step->slots : (const uint32_t *)0,
		step->tree != 0u ? step->parent_rows : (const uint32_t *)0, layer->c_norm, D41_EPS, save_inline);
	if ( ratio > 1u && step->commit == 0u )
	{
		const uint64_t verify_bytes = (uint64_t)rows * D41_HEAD_DIM * sizeof(float);
		if ( rows > D41_VERIFY_ROWS || cache >= D41_PAIR_CACHES )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		(void)SparkGpuMemcpyAsync(state->verify_c_kv + (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM, state->c_kv,
			verify_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream);
		(void)SparkGpuMemcpyAsync(state->verify_c_score + (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM, state->c_score,
			verify_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream);
	}
	if ( ratio > 1u && step->commit != 0u && save_inline == 0u )
		(void)D41CompressorSaveLaunchC(D41Grid1(rows), stream, state->c_kv, state->c_score, compressor_state, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->recurrent_index, rows, ratio, state_stride, D41_HEAD_DIM, step->commit, (const uint32_t *)0, (const uint32_t *)0);
	if ( D41Project(layer->idx_wk, state->c_latent, state->idx_key, 0, rows, D41_HEAD_DIM, D41_INDEX_DIM, sms, state->row_invariant, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41CompressFinishStoreLaunchC(cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS, D41_SLOT_BYTES,
		D41Grid1(rows), stream, state->latent_views[cache], state->c_latent,
		state->idx_key, layer->idx_kn, step->positions, 1 - (int32_t)ratio, state->compress_frequency, state->emit_row, step->sequence_of_row,
		D41_INDEX_DIM, D41_EPS);
	return D41Launched();
}

static SparkStatus D41CandidateBlocks(D41ModelState *state, const SparkStageRunnerStep *step, const uint32_t *bound,
	const uint32_t *length, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, keep = state->local_block_keep;
	const SparkKvShard blocks = { D41_TP, state->shard.rank, 1u };
	SparkStatus status;
	if ( SparkDsv41FlashLaunchShardBlockMax(stream, state->local_scores, state->step_score_stride, state->shard, step->sequence_of_row,
			length, bound, state->block_scores, state->local_block_stride, rows) != SPARK_GPU_SUCCESS ||
		LmTopkExactLaunchC(state->block_scores, rows, state->local_block_stride, keep, LM_TOPK_EXACT_CHUNK,
			LM_TOPK_EXACT_CHUNKED_ROWS, state->topk_values, state->topk_positions, state->topk_entries, state->block_local_selected, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
		LmIndexShardCandidatePackLaunchC(blocks, state->block_scores, state->local_block_stride, state->block_local_selected,
			keep, rows, state->block_candidates, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t first = 0u; first < rows; first += D41_SELECTION_CHUNK )
	{
		const uint32_t count = rows - first < D41_SELECTION_CHUNK ? rows - first : D41_SELECTION_CHUNK;
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, count * state->block_round_parts,
			keep * (uint32_t)(sizeof(D41U32x2) / sizeof(uint16_t)) / state->block_round_parts, state->block_candidates + (uint64_t)first * keep,
			state->block_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( LmIndexShardCandidateTopkLaunchC(D41_CANDIDATE_BLOCKS, state->block_gathered, (uint64_t)count * keep, D41_TP, keep, count,
				state->global_block_stride, state->global_block_keep, 0u, state->block_selected, stream) != SPARK_GPU_SUCCESS ||
			SparkDsv41FlashLaunchShardBlockMask(stream, state->global_block_stride, state->block_selected, state->global_block_keep,
				blocks, state->block_mask + (uint64_t)first * state->local_block_stride, state->local_block_stride, count) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41Launched();
}

static SparkStatus D41IndexQuerySkip(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step,
	uint16_t *packed, SparkGpuStream stream, const uint32_t *skip_length, const uint32_t *skip_bound, uint32_t skip_max_context)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors;
	const uint32_t local_width = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	if ( state->candidate_blocks != 0u && index >= D41_CANDIDATE_SOURCE && D41Ratio(index) != 1u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( D41ProjectSkip(layer->idx_wp, state->x, state->idx_w_full, 0, rows, D41_HIDDEN, D41_LOCAL_INDEX_HEADS, sms, state->row_invariant, stream,
			skip_max_context != 0u ? step->sequence_of_row : (const uint32_t *)0, skip_length, skip_bound, skip_max_context) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41IndexQueryPrepLaunchC(D41Grid2(rows, D41_LOCAL_INDEX_HEADS), stream, state->idx_pack_local, state->idx_w_full,
		step->positions, state->compress_frequency, D41_LOCAL_INDEX_HEADS, D41_INDEX_DIM, (float)(1.0 / sqrt((double)D41_INDEX_DIM) / sqrt((double)D41_INDEX_HEADS)),
		skip_max_context != 0u ? step->sequence_of_row : (const uint32_t *)0, skip_length, skip_bound, skip_max_context, state->rope_sc_compress);
	if ( packed != 0 )
		(void)D41IndexPackLaunchC(D41Grid1(rows), stream, state->idx_pack_local, state->idx_w_full, packed, local_width, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	return D41Launched();
}

static uint32_t D41IndexScoreFastC(uint32_t page_slots, uint32_t slot_bytes, uint32_t round_bf16, D41ModelState *state, uint32_t cache,
	const SparkStageRunnerStep *step, const uint16_t *query, const uint16_t *weights, const uint32_t *sequences, const uint32_t *length,
	const uint32_t *bounds, const uint8_t *mask, uint32_t count, uint32_t stride, uint32_t pack_keys, SparkGpuStream stream, uint32_t dense_limit)
{
	const uint64_t act_bytes = D41_WHOLE ?
		(uint64_t)D41_TP * state->base.max_rows * D41_MOE_ROW_ELEMENTS * sizeof(uint16_t) :
		(uint64_t)state->base.max_rows * D41_TOPK * D41_MOE_INTER * sizeof(uint16_t);
	const uint64_t k_codes_bytes = (uint64_t)stride * 64u, k_bytes = (k_codes_bytes + (uint64_t)stride * 4u + 127u) & ~127ull;
	const uint64_t q_codes_bytes = (uint64_t)count * D41_INDEX_HEADS * 64u, q_bytes = (q_codes_bytes + (uint64_t)count * D41_INDEX_HEADS * 4u + 127u) & ~127ull;
	if ( step->sequences != 1u || step->tree != 0u || count < 8u || (stride & 7u) != 0u || !LmKvViewIsConfigured(state->index_views[cache].pages) ||
		k_bytes + q_bytes > act_bytes )
		return 0u;
	uint8_t *scratch = (uint8_t *)(D41_WHOLE ? state->moe_send : state->expert_act);
	uint32_t *k_codes = (uint32_t *)scratch, *k_scales = (uint32_t *)(scratch + k_codes_bytes);
	uint32_t *q_codes = (uint32_t *)(scratch + k_bytes);
	uint8_t *q_scales = scratch + k_bytes + q_codes_bytes;
	if ( pack_keys != 0u )
		(void)D41PackIndexKeysMxfp4LaunchC(page_slots, slot_bytes, D41Grid1((uint32_t)(((uint64_t)stride * 16u + 255u) / 256u)), stream,
			state->index_views[cache], sequences, length, stride, k_codes, k_scales);
	const uint64_t q_octets = (uint64_t)count * D41_INDEX_HEADS * (D41_INDEX_DIM / 8u);
	(void)D41PackIndexQueriesMxfp4LaunchC(D41Grid1((uint32_t)((q_octets + 255u) / 256u)), stream, query, q_codes, q_scales, q_octets);
	(void)D41IndexScoreMxfp4LaunchC(round_bf16, D41Grid2((stride + 255u) / 256u, (count + 7u) / 8u), stream,
		q_codes, (const uint32_t *)q_scales, weights, k_codes, k_scales, state->index_views[cache].shard, sequences, length, bounds,
		mask, state->local_block_stride, count, stride, state->local_scores, dense_limit);
	return mask != 0 ? 2u : 1u;
}

static SparkStatus D41SelectC(uint32_t page_slots, uint32_t slot_bytes, D41ModelState *state, uint32_t index, const SparkStageRunnerStep *step,
	const uint32_t *bound, const uint32_t *length, const uint16_t *packed, uint64_t rank_stride, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index);
	const uint32_t local_width = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const uint8_t *apply_mask = state->step_blocks != 0u && index > D41_CANDIDATE_SOURCE ? state->block_mask : (const uint8_t *)0;
	SparkStatus status;
	(void)D41IndexUnpackLaunchC(D41Grid2(rows, D41_TP), stream, packed, rank_stride, state->idx_query, state->idx_w_full, local_width, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	const uint32_t fast = D41IndexScoreFastC(page_slots, slot_bytes, 1u, state, cache, step, state->idx_query, state->idx_w_full, step->sequence_of_row,
		length, bound, apply_mask, rows, state->step_score_stride, 1u, stream, 0u);
	if ( fast == 0u && LmWeightedSparseScoreLaunchC(page_slots, slot_bytes, D41_INDEX_HEADS, D41_INDEX_DIM, 1u, 0u, (const uint8_t *)0,
		state->index_views[cache], state->idx_query, state->idx_w_full, step->sequence_of_row, length, bound, rows, state->step_score_stride,
		1.0f, state->local_scores, stream, D41ForkPositions(state, step, D41Ratio(index)), D41SlotOffsets(state, step, D41Ratio(index)), 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->step_blocks != 0u && index == D41_CANDIDATE_SOURCE )
	{
		status = D41CandidateBlocks(state, step, bound, length, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	else if ( apply_mask != 0 && fast < 2u &&
		SparkDsv41FlashLaunchShardBlockApply(stream, state->local_scores, state->step_score_stride, D41_GRAIN, state->block_mask,
			state->local_block_stride, rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmTopkExactLaunchC(state->local_scores, rows, state->step_score_stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK,
			LM_TOPK_EXACT_CHUNKED_ROWS, state->topk_values, state->topk_positions, state->topk_entries, state->local_selected, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
		LmIndexShardCandidatePackLaunchC(state->index_views[cache].shard, state->local_scores, state->step_score_stride,
			state->local_selected, D41_INDEX_TOPK, rows, state->candidates, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows,
		D41_INDEX_TOPK * (uint32_t)(sizeof(D41U32x2) / sizeof(uint16_t)), state->candidates, state->candidates_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( LmIndexShardCandidateTopkLaunchC(D41_INDEX_TOPK, state->candidates_gathered, (uint64_t)rows * D41_INDEX_TOPK, D41_TP,
			D41_INDEX_TOPK, rows, state->global_score_stride, D41_INDEX_TOPK, 1u, state->selected, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41SelectWholeC(uint32_t page_slots, uint32_t slot_bytes, D41ModelState *state, uint32_t index, const SparkStageRunnerStep *step,
	const uint32_t *bound, const uint32_t *length, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index), keep = state->local_block_keep;
	const uint32_t local_width = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const uint32_t stride = D41Ratio(index) == 2u ? state->step_ratio2_stride : state->step_score_stride;
	const uint32_t own = state->own_rows, begin = state->own_first, end = own != 0u && begin + own < rows ? begin + own : rows;
	const uint32_t unpacked = D41_ROWS && own != 0u ? own : rows, unpack_first = D41_ROWS && own != 0u ? begin : 0u;
	if ( !D41_ROWS )
		(void)D41IndexUnpackLaunchC(D41Grid2(unpacked, D41_TP), stream, state->q_gathered, (uint64_t)unpacked * D41_INDEX_PACK,
			state->idx_query + (uint64_t)unpack_first * D41_INDEX_HEADS * D41_INDEX_DIM,
			state->idx_w_full + (uint64_t)unpack_first * D41_INDEX_HEADS, local_width, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
	const uint64_t fits = (uint64_t)state->select_rows * state->local_score_stride / stride;
	const uint32_t chunk = D41Ratio(index) != 2u ? state->select_rows : fits < (uint64_t)state->base.max_rows ? (uint32_t)fits : state->base.max_rows;
	const uint32_t *forks = D41ForkPositions(state, step, D41Ratio(index));
	const uint32_t *offsets = D41SlotOffsets(state, step, D41Ratio(index));
	const uint32_t dense_limit = state->dump == 0 ? D41_INDEX_TOPK : 0u;
	for ( uint32_t first = begin; first < end; first += chunk )
	{
		const uint32_t count = end - first < chunk ? end - first : chunk;
		const uint32_t q_offset = D41_ROWS && own != 0u ? first - begin : first;
		const uint16_t *row_q = (D41_ROWS ? state->idx_pack_local : state->idx_query) + (uint64_t)q_offset * D41_INDEX_HEADS * D41_INDEX_DIM;
		const uint16_t *row_w = state->idx_w_full + (uint64_t)q_offset * D41_INDEX_HEADS;
		const uint32_t *sequences = step->sequence_of_row + first, *bounds = bound + first;
		uint32_t *chosen = state->local_selected + (uint64_t)first * D41_INDEX_TOPK;
		uint32_t *selected = own != 0u ? state->own_selected + (uint64_t)(first - begin) * D41_INDEX_TOPK : state->selected + (uint64_t)first * D41_INDEX_TOPK;
		D41U32x2 *candidates = state->candidates + (uint64_t)first * D41_INDEX_TOPK;
		const uint8_t *apply_mask = state->step_blocks != 0u && index > D41_CANDIDATE_SOURCE ? state->block_mask + (uint64_t)first * state->local_block_stride : (const uint8_t *)0;
		const uint32_t fast = D41IndexScoreFastC(page_slots, slot_bytes, 0u, state, cache, step,
			row_q, row_w, sequences, length, bounds, apply_mask, count, stride, first == begin ? 1u : 0u, stream, dense_limit);
		if ( fast == 0u )
		{
			if ( D41IndexScoreDirectLaunchC(page_slots, slot_bytes, D41Grid2((stride + 255u) / 256u, count), stream,
				row_q, row_w, state->index_views[cache], sequences, length, bounds, apply_mask, state->local_block_stride,
				count, stride, 1.0f, state->local_scores, forks != 0 ? forks + first : (const uint32_t *)0,
				offsets != 0 ? offsets + first : (const uint32_t *)0, dense_limit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( state->step_blocks != 0u && index == D41_CANDIDATE_SOURCE )
		{
			uint32_t *block_chosen = state->block_local_selected + (uint64_t)first * keep;
			const uint32_t block_dense = state->dump == 0 ? D41_CANDIDATE_ROWS : 0u;
			(void)D41WholeBlockMaxLaunchC(D41Grid2((state->local_block_stride + D41_THREADS - 1u) / D41_THREADS, count), stream, state->local_scores, stride, sequences, length, bounds, state->block_scores, state->local_block_stride, D41_GRAIN, block_dense);
			if ( D41TopkExactLaunchC(state->block_scores, count, state->local_block_stride, keep, block_chosen, stream,
					block_dense != 0u ? sequences : (const uint32_t *)0, block_dense != 0u ? length : (const uint32_t *)0,
					block_dense != 0u ? bounds : (const uint32_t *)0, block_dense, D41_GRAIN,
					state->topk_values, state->topk_positions, state->topk_entries) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			(void)D41WholeBlockMaskLaunchC(D41Grid1(count), stream, state->block_scores, block_chosen, keep, state->block_mask + (uint64_t)first * state->local_block_stride, state->local_block_stride, block_dense != 0u ? sequences : (const uint32_t *)0, block_dense != 0u ? length : (const uint32_t *)0, block_dense != 0u ? bounds : (const uint32_t *)0, D41_GRAIN, block_dense);
		}
		if ( stride >= D41_INDEX_TOPK )
		{
			if ( D41TopkExactLaunchC(state->local_scores, count, stride, D41_INDEX_TOPK, selected, stream,
					dense_limit != 0u ? sequences : (const uint32_t *)0, dense_limit != 0u ? length : (const uint32_t *)0,
					dense_limit != 0u ? bounds : (const uint32_t *)0, dense_limit, 1u,
					state->topk_values, state->topk_positions, state->topk_entries) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( LmTopkExactLaunchC(state->local_scores, count, stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS,
				state->topk_values, state->topk_positions, state->topk_entries, chosen, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
			LmIndexShardCandidatePackLaunchC(state->index_views[cache].shard, state->local_scores, stride, chosen, D41_INDEX_TOPK, count,
				candidates, stream) != SPARK_GPU_SUCCESS ||
			LmIndexShardCandidateTopkLaunchC(D41_INDEX_TOPK, candidates, (uint64_t)count * D41_INDEX_TOPK, 1u, D41_INDEX_TOPK, count,
				state->global_score_stride, D41_INDEX_TOPK, 1u, selected, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( !D41_ROWS && own != 0u && D41Launched() == SPARK_STATUS_OK )
		return CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_INDEX_TOPK * (uint32_t)(sizeof(uint32_t) / sizeof(uint16_t)),
			state->own_selected, state->selected);
	return D41Launched();
}

static uint64_t D41DestinationStride(uint32_t rows, uint32_t record_heads)
{
	return (uint64_t)rows * record_heads * D41K_RECORD;
}

static uint32_t D41PairRecords(const D41ModelState *state, uint32_t rows)
{
	return rows <= D41_PAIR_RECORD_CHOSEN_ROWS && 2u * rows <= state->base.max_rows ? 1u : 0u;
}

static uint32_t D41LandingClass(uint32_t cache)
{
	return cache < SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES ? 0u : 1u;
}

static SparkStatus D41LandCacheC(uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, D41ModelState *state, uint32_t cache,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t landing = D41LandingClass(cache);
	uint8_t *send = (uint8_t *)state->q_gathered;
	(void)D41GatherPlanLaunch(stream, state->gather_plan, state->base.slots, step->sequence_of_row, landing == 0u ? state->length_ratio2 : state->length_ratio1);
	if ( D41Launched() != SPARK_STATUS_OK ||
		LmKvShardGatherPackRangeLaunchC(state->latent_views[cache], state->gather_plan, state->gather_plan + state->base.slots,
			state->gather_plan + 2u * state->base.slots, 1u, 0u, state->landing_keys[landing], state->landing_keys[landing], send,
			page_slots, page_bytes, slot_bytes, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, state->landing_rows[landing], D41_HIDDEN, send, state->landing);
}

static SparkStatus D41LocalPartialsC(uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, D41ModelState *state, uint32_t index,
	const SparkStageRunnerStep *step, const uint32_t *bound, const uint32_t *length, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index), landing = D41LandingClass(cache);
	const uint64_t stride = D41DestinationStride(rows, D41_LOCAL_HEADS);
	if ( LmLatentShardSplitLaunch(state->latent_views[cache].shard, state->selected, D41_INDEX_TOPK, bound, state->split_selected, state->split_offsets,
			rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t source = 0u; source < D41_TP; ++source )
	{
		LmKvShardGatherView view;
		SparkKvShard shard = state->latent_views[cache].shard;
		shard.rank = source;
		if ( LmKvShardGatherViewInitC(&view, page_slots, 1u, state->latent_views[cache].pages, shard,
				state->landing + (uint64_t)source * state->landing_stride[landing], state->gather_plan + state->base.slots, state->gather_plan + 2u * state->base.slots) != 0 ||
			LmKvShardGatherViewWindow(&view, 0u, state->landing_keys[landing]) != 0 ||
			LmLatentShardAttendHeadsLaunchC(page_slots, page_bytes, slot_bytes, D41_HEAD_DIM, 0u, LmKvShardGatherToAnyView(view), state->q_local,
				(uint64_t)rows * D41_LOCAL_HEADS * D41_HEAD_DIM, D41_LOCAL_HEADS, D41_LOCAL_HEADS, step->sequence_of_row, length, bound, state->selected,
				D41_INDEX_TOPK, D41_INDEX_TOPK, 1.0f / sqrtf((float)D41_HEAD_DIM), state->records_received + (uint64_t)source * stride, stride,
				D41_LOCAL_HEADS, 1u, rows, stream, state->split_selected, state->split_offsets, 1u, 0, 0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41Launched();
}

static SparkStatus D41PartialsC(uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, D41ModelState *state, uint32_t index,
	const SparkStageRunnerStep *step, const uint32_t *bound, const uint32_t *length, uint64_t query_rank_stride, uint32_t record_heads,
	uint32_t record_copies, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, cache = D41CacheIndex(index);
	if ( LmLatentShardAttendHeadsLaunchC(page_slots, page_bytes, slot_bytes, D41_HEAD_DIM, 0u, LmKvShardToAnyView(state->latent_views[cache]),
		state->q_gathered, query_rank_stride, D41_LOCAL_HEADS, D41_HEADS, step->sequence_of_row, length, bound, state->selected,
		D41_INDEX_TOPK, D41_INDEX_TOPK, 1.0f / sqrtf((float)D41_HEAD_DIM), state->records_send, D41DestinationStride(rows, record_heads), record_heads,
		record_copies, rows, stream, (const uint32_t *)0, (const uint32_t *)0, 4u,
		D41ForkPositions(state, step, D41Ratio(index)), D41SlotOffsets(state, step, D41Ratio(index))) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41OwnerOutputWeights(D41ModelState *state, SparkGpuStream stream)
{
	const uint64_t slice = (uint64_t)D41_HIDDEN * D41_WO_A_ROWS, slice_scale = (uint64_t)D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK);
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t index = 0u; index < D41_LAYERS && status == SPARK_STATUS_OK; ++index )
	{
		const D41Fp8Linear *o_b = &state->layers[index].o_b;
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, D41_HIDDEN, D41_WO_A_ROWS / 2u, o_b->weight,
			state->o_b_all + (uint64_t)index * D41_TP * slice);
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, D41_HIDDEN, D41_WO_A_ROWS / D41_FP8_BLOCK / 2u,
				o_b->scale, state->o_b_all_scale + (uint64_t)index * D41_TP * slice_scale);
	}
	if ( status == SPARK_STATUS_OK )
		state->o_b_ready = 1u;
	return status;
}

static SparkStatus D41OutputToOwners(D41ModelState *state, uint32_t index, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t own = state->own_rows;
	const uint64_t block = (uint64_t)own * D41_OWNER_OUTPUT_ELEMENTS * sizeof(uint16_t), codes_bytes = (uint64_t)own * D41_WO_A_ROWS;
	const uint64_t slice = (uint64_t)D41_HIDDEN * D41_WO_A_ROWS, slice_scale = (uint64_t)D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK);
	uint8_t *send = (uint8_t *)state->moe_send;
	const uint8_t *received = (const uint8_t *)state->moe_received;
	SparkStatus status;
	if ( state->own_pad != 0u )
	{
		const uint64_t pad_bytes = (uint64_t)state->own_pad * D41_WO_A_ROWS * sizeof(uint16_t);
		(void)SparkGpuMemsetAsync(state->wo_a_out + (uint64_t)rows * D41_WO_A_ROWS, 0, pad_bytes, stream);
	}
	for ( uint32_t owner = 0u; owner < D41_TP; ++owner )
		if ( D41MxQuantize(state->wo_a_out + (uint64_t)owner * own * D41_WO_A_ROWS, send + owner * block, send + owner * block + codes_bytes, codes_bytes,
			stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, own, D41_OWNER_OUTPUT_ELEMENTS, state->moe_send,
			state->moe_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( uint32_t source = 0u; source < D41_TP; ++source )
	{
		const uint64_t at = (uint64_t)index * D41_TP + source;
		if ( D41MxGemmDense(received + source * block, received + source * block + codes_bytes, state->o_b_all + at * slice,
			state->o_b_all_scale + at * slice_scale, state->partial + (uint64_t)source * own * D41_HIDDEN, own, D41_WO_A_ROWS, D41_HIDDEN, 0u, 0u, sms,
			stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	(void)D41SumGatheredLaunchC(D41Grid1(D41Blocks((uint64_t)own * D41_HIDDEN / 8u)), stream, state->partial, state->own_out, (uint64_t)own * D41_HIDDEN, D41_TP);
	state->owner_reduced = 1u;
	return D41Launched();
}

#define D41_SPREAD_HEADS (D41_HEADS / D41_TP)
#define D41_SPREAD (D41_ROWS && D41_HEADS % D41_TP == 0u && (D41_HEADS / D41_OGROUPS) % D41_SPREAD_HEADS == 0u && D41_WO_A_ROWS % D41_TP == 0u && \
	D41_HIDDEN % D41_TP == 0u)

#define D41_SPREAD_ROWS D41_VERIFY_ROWS
D41_STATIC_ASSERT(!D41_SPREAD || (D41_SPREAD_ROWS <= D41_OWN_ROWS_MIN && D41_SPREAD_ROWS <= D41_VERIFY_ROWS &&
	D41_SPREAD_ROWS * D41_SPREAD_HEADS <= D41_WHOLE_RECORD_ROWS * D41_LOCAL_HEADS &&
	D41_SPREAD_HEADS * D41_HEAD_DIM <= D41_HIDDEN && D41_WO_A_ROWS / D41_TP <= D41_HIDDEN),
	"a spread step fits moe_gathered, records and verify buffers, and each spread slice fits one collective row");

static SparkStatus D41VerifyWindow(D41ModelState *state, uint32_t index, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( step->commit != 0u )
		return SPARK_STATUS_OK;
	if ( step->rows > D41_VERIFY_ROWS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint64_t window_bytes = (uint64_t)step->rows * D41_HEAD_DIM * sizeof(uint16_t);
	if ( SparkGpuMemcpyAsync(state->verify_window + (uint64_t)index * D41_VERIFY_ROWS * D41_HEAD_DIM, state->window_kv,
		window_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t D41SpreadRow(const D41ModelState *state, const SparkStageRunnerStep *step)
{
	return D41_SPREAD && step->rows >= 1u && step->rows <= D41_SPREAD_ROWS && state->own_rows == 0u && state->dump == 0 ? 1u : 0u;
}

static SparkStatus D41HcRoundEx(D41ModelState *state, SparkGpuStream stream, uint32_t op, uint32_t rows, uint32_t width,
	const void *send, void *recv, uint32_t ffn, uint32_t fallback_post)
{
	if ( state->dump == 0 )
		SparkTpMeshArEpilogueArmHc4(stream, (uint64_t)rows * D41_HIDDEN, D41_HIDDEN,
			ffn != 0u ? state->post_ffn : state->post_attn, ffn != 0u ? state->comb_ffn : state->comb_attn, state->streams);
	const SparkStatus status = CudaStageRound(&state->base, stream, op, rows, width, send, recv);
	if ( SparkTpMeshArEpilogueConsumed() != 0u ) state->post_mode = 4u;
	else if ( status == SPARK_STATUS_OK && fallback_post != 0u ) state->post_mode = fallback_post;
	return status;
}

static SparkStatus D41SpreadGatherEx(D41ModelState *state, SparkGpuStream stream, uint32_t rows, uint32_t width, uint16_t *source, uint16_t *target,
	uint32_t first_rank, uint32_t ranks, uint32_t operation, D41Mx *mx, uint32_t qdq)
{
	const uint32_t gathered_rows = state->base.max_rows < D41_OWN_ROWS_MIN ? state->base.max_rows : D41_OWN_ROWS_MIN;
	SparkStatus status;
	if ( rows == 1u && mx == 0 && qdq == 0u && (ranks == D41_TP || operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) )
		return CudaStageRound(&state->base, stream, operation, 1u, width, source, target);
	if ( width % 8u != 0u || (uint64_t)D41_TP * rows * width > (uint64_t)D41_TP * gathered_rows * D41_HIDDEN )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = CudaStageRound(&state->base, stream, operation, rows, width, source, state->moe_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( mx != 0 )
		(void)D41RankMajorMxLaunchC(D41Grid2(D41Blocks((uint64_t)ranks * width / 8u), rows), stream, state->moe_gathered, mx->codes, mx->scales, rows, width, ranks, first_rank);
	else if ( qdq != 0u )
		(void)D41RankMajorQdqLaunchC(D41Grid2(D41Blocks((uint64_t)ranks * width / 8u), rows), stream, state->moe_gathered, target, rows, width, ranks, first_rank);
	else
		(void)NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks((uint64_t)ranks * width / 8u), rows, 1u, 0u, 1u, stream, state->moe_gathered, target,
			rows, width, ranks, first_rank);
	return D41Launched();
}

static D41Fp8Linear D41RowsOf(const D41Fp8Linear *linear, uint32_t first_row, uint32_t input_dimension)
{
	D41Fp8Linear part;
	part.weight = linear->weight + (uint64_t)first_row * input_dimension;
	part.scale = linear->scale + (uint64_t)first_row * (input_dimension / D41_FP8_BLOCK);
	part.wide = linear->wide != 0 ? linear->wide + (uint64_t)first_row * input_dimension : (const uint16_t *)0;
	return part;
}

static void D41L2PrefetchJoin(D41ModelState *state, SparkGpuStream stream, uint32_t armed)
{
	if ( armed != 0u )
		(void)SparkGpuStreamWaitEvent(stream, state->shared_join, 0u);
}

static SparkStatus D41AttentionSpread(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step,
	SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const uint32_t heads = D41_SPREAD_HEADS, head_first = state->base.tp_rank * heads, width = heads * D41_HEAD_DIM;
	const uint32_t group_heads = D41_HEADS / D41_OGROUPS, group = head_first / group_heads;
	const uint32_t o_a_rows = D41_WO_A_ROWS / D41_TP, o_b_rows = D41_HIDDEN / D41_TP;
	const uint32_t o_a_first = (head_first % group_heads) / heads * o_a_rows;
	const float *frequency = ratio > 0u ? state->compress_frequency : state->full_frequency;
	const D41Float2 *rope_sc = ratio > 0u ? state->rope_sc_compress : state->rope_sc_full;
	const uint32_t *bound = ratio == 2u ? state->bound_ratio2 : state->bound_ratio1;
	const uint32_t *length = ratio == 2u ? state->length_ratio2 : state->length_ratio1;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) ? 1u : 0u;
	const uint64_t stride = D41DestinationStride(rows, heads);
	const float qk_scale = 1.0f / sqrtf((float)D41_HEAD_DIM);
	uint16_t *ring = (uint16_t *)state->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	const uint32_t group_ranks = group_heads / heads;
	uint16_t *group_input = group_ranks == 1u ? state->attn_merged :
		rows == 1u ? state->group_input + (uint64_t)group * group_heads * D41_HEAD_DIM : state->group_input;
	const D41Fp8Linear q_part = D41RowsOf(&layer->q_b, head_first * D41_HEAD_DIM, D41_QLORA);
	const D41Fp8Linear o_a_part = D41RowsOf(&layer->o_a[group], o_a_first, D41_GROUP_WIDTH);
	const D41Fp8Linear o_b_part = D41RowsOf(&layer->o_b, state->base.tp_rank * o_b_rows, D41_WO_A_ROWS);
	const uint32_t in_mx = state->mx_valid, q_mx = D41MxReady(&state->mx, rows, D41_QLORA, state->row_invariant);
	const uint32_t oa_mx = D41MxReady(&state->mx, rows, D41_GROUP_WIDTH, state->row_invariant);
	const uint32_t ob_mx = D41MxReady(&state->mx, rows, D41_WO_A_ROWS, state->row_invariant);
	const uint32_t group_op = group_ranks == 2u ? SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER : SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
	const uint32_t kv_slots = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	const uint32_t kv_bytes = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	state->mx_valid = 0u;
	SparkStatus status;
	D41_STATIC_ASSERT(!D41_SPREAD || D41_LOCAL_HEADS == D41_HEADS, "a spread row starts from every head's weights on every rank");
	if ( (in_mx != 0u ? D41LinearPairMxEx(&layer->q_a, &layer->kv_a, &state->mx, state->q_latent, state->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, stream,
			(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
		D41LinearPair(&layer->q_a, &layer->kv_a, state->xq, state->q_latent, state->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms,
		state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41QKvNormRopeQdq(state->q_latent, layer->q_norm, q_mx != 0u ? (uint16_t *)0 : state->qrq,
		q_mx != 0u ? state->mx.codes : (uint8_t *)0, q_mx != 0u ? state->mx.scales : (uint8_t *)0,
		state->kv, layer->kv_norm, step->positions, frequency, state->window_kv, rows, stream, rope_sc);
	const uint32_t idx_skip = rows <= 64u && state->dump == 0 ? D41_INDEX_TOPK : 0u;
	if ( (q_mx != 0u ? (indexed != 0u ? D41LinearPairMxEx(&q_part, &layer->idx_q_b, &state->mx, state->q_local, state->idx_pack_local, rows, D41_QLORA, width,
			D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, stream,
			idx_skip != 0u ? step->sequence_of_row : (const uint32_t *)0, idx_skip != 0u ? length : (const uint32_t *)0,
			idx_skip != 0u ? bound : (const uint32_t *)0, idx_skip, state->row_invariant) :
			D41LinearMxEx(&q_part, &state->mx, state->q_local, rows, D41_QLORA, width, sms, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant)) :
		indexed != 0u ? D41LinearPairEx(&q_part, &layer->idx_q_b, state->qrq, state->q_local, state->idx_pack_local, rows, D41_QLORA, width,
			D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, state->row_invariant, &state->mx, stream,
			idx_skip != 0u ? step->sequence_of_row : (const uint32_t *)0, idx_skip != 0u ? length : (const uint32_t *)0,
			idx_skip != 0u ? bound : (const uint32_t *)0, idx_skip) :
		D41Linear(&q_part, state->qrq, state->q_local, rows, D41_QLORA, width, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41Rope(state->q_local, rows, heads, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, frequency, 0u, 0, stream, rope_sc);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK && D41KvSource(index) && state->compress_done == 0u )
		status = D41Compress(state, layer, index, step, stream);
	if ( status == SPARK_STATUS_OK && indexed != 0u )
		status = D41IndexQuerySkip(state, layer, index, step, (uint16_t *)0, stream, length, bound, idx_skip);
	if ( status == SPARK_STATUS_OK && indexed != 0u )
		status = D41SelectWholeC(kv_slots, D41_SLOT_BYTES, state, index, step, bound, length, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( ratio > 0u )
	{
		const uint32_t *forks = D41ForkPositions(state, step, ratio), *offsets = D41SlotOffsets(state, step, ratio);
		if ( LmLatentShardAttendHeadsLaunchC(kv_slots, kv_bytes, D41_SLOT_BYTES, D41_HEAD_DIM, 0u, LmKvShardToAnyView(state->latent_views[cache]),
			state->q_local, (uint64_t)rows * width, heads, heads, step->sequence_of_row, length, bound, state->selected, D41_INDEX_TOPK, D41_INDEX_TOPK,
			qk_scale, state->records_received, stride, heads, 1u, rows, stream, (const uint32_t *)0, (const uint32_t *)0, 4u, forks, offsets) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( step->tree != 0u )
		D41InitRecords(state->records_received, stride, rows, heads, 1u, stream);
	status = D41VerifyWindow(state, index, step, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( step->tree != 0u )
	{
		(void)D41WindowFoldLaunchC(D41Grid2(rows, heads), stream, state->records_received, stride, heads, state->q_local,
			(uint64_t)rows * width, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, 1u, 0u, qk_scale,
			heads, 1u, step->parent_rows);
		(void)D41SpreadOutputRingLaunchC(D41Grid1(rows * (heads + 1u)), stream, state->records_received, stride, heads,
			layer->sink + head_first, step->positions, frequency, state->attn_merged, oa_mx == 0u ? 1u : 0u, state->window_kv, ring, state->row_lane,
			state->row_ordinal, step->sequence_row_begin, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, rows,
			step->commit);
	}
#if D41_SPREAD_HEADS == 4u
	else if ( rows <= 8u || state->row_invariant != 0u )
	{
		(void)D41WindowFoldSpreadClusterLaunchC(D41Grid2(D41K_WINDOW_PARTS, rows), stream,
			state->records_received, ratio > 0u ? 1u : 0u, state->q_local, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS,
			D41_WINDOW, qk_scale, layer->sink + head_first, rope_sc, state->attn_merged, oa_mx == 0u ? 1u : 0u, rows, step->commit);
	}
#endif
	else
		(void)D41WindowFoldSpreadLaunchC(D41_SPREAD_HEADS, D41Grid2(rows, D41_SPREAD_HEADS / 2u), stream, state->records_received,
			ratio > 0u ? 1u : 0u, state->q_local, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, qk_scale,
			layer->sink + head_first, rope_sc, state->attn_merged, oa_mx == 0u ? 1u : 0u, rows, step->commit);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK && group_ranks > 1u )
		status = D41SpreadGatherEx(state, stream, rows, width, state->attn_merged, state->group_input, group * group_ranks,
			group_ranks, group_op, oa_mx != 0u ? &state->mx : (D41Mx *)0, 0u);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( (oa_mx != 0u && group_ranks > 1u ? D41LinearMxEx(&o_a_part, &state->mx, state->wo_a_group, rows, D41_GROUP_WIDTH, o_a_rows, sms, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
		D41Linear(&o_a_part, group_input, state->wo_a_group, rows, D41_GROUP_WIDTH, o_a_rows, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = D41Launched();
	const uint32_t ob_qdq = rows > 1u && ob_mx == 0u ? 1u : 0u;
	if ( status == SPARK_STATUS_OK )
		status = D41SpreadGatherEx(state, stream, rows, o_a_rows, state->wo_a_group, state->wo_a_out, 0u, D41_TP,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, ob_mx != 0u ? &state->mx : (D41Mx *)0, ob_qdq);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( (ob_mx != 0u ? D41LinearMxEx(&o_b_part, &state->mx, state->wo_a_group, rows, D41_WO_A_ROWS, o_b_rows, sms, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
		ob_qdq != 0u ? D41Linear(&o_b_part, state->wo_a_out, state->wo_a_group, rows, D41_WO_A_ROWS, o_b_rows, sms, state->row_invariant, &state->mx, stream) :
		D41QdqLinear(&o_b_part, state->wo_a_out, state->wo_a_group, rows, D41_WO_A_ROWS, o_b_rows, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = state->dump == 0 ?
			D41HcRoundEx(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, o_b_rows, state->wo_a_group,
				rows > 1u ? state->moe_gathered : state->partial, 0u, rows > 1u ? 1u : 0u) :
			D41SpreadGatherEx(state, stream, rows, o_b_rows, state->wo_a_group, state->partial, 0u, D41_TP, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 0, 0u);
	state->owner_reduced = 1u;
	return status;
}

static uint32_t D41OutputFuses(const D41ModelState *state, uint32_t rows, uint32_t fused)
{
	return fused == 0u && state->own_rows == 0u && state->dump == 0 && rows >= 1u && rows <= D41FusedOutputRows &&
		D41MxReady(&state->mx, rows, D41_GROUP_WIDTH, state->row_invariant) == 0u ? 1u : 0u;
}

static SparkStatus D41OutputFused(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, uint16_t *ring, uint64_t stride,
	const float *frequency, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	const D41FusedOutputArguments fused = { state->records_received, stride, layer->sink, step->positions, frequency, state->group_input,
		state->window_kv, ring, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->recurrent_index,
		state->recurrent_bytes / sizeof(uint16_t), step->commit };
	if ( D41FusedOutputLaunch(&fused, rows, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
		if ( D41SkinnyLinear(&layer->o_a[group], state->group_input + (uint64_t)group * rows * D41_GROUP_WIDTH, state->wo_a_out, rows, D41_GROUP_WIDTH,
			D41_GROUP_ROWS, D41_WO_A_ROWS, group * D41_GROUP_ROWS, state->row_invariant, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41LaunchOaGroupsMx(D41ModelState *state, const D41Layer *layer, uint8_t *merged_codes, uint32_t rows, uint32_t sms,
	uint32_t allow_batch, SparkGpuStream stream)
{
	const uint64_t codes_bytes = (uint64_t)rows * D41_GROUP_WIDTH;
	if ( allow_batch != 0u && D41_LOCAL_GROUPS == 2u )
	{
		D41MxBatchDesc desc;
		memset(&desc, 0, sizeof(desc));
		uint32_t batch_ok = 1u;
		for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
		{
			const D41Mx grp_mx = { merged_codes + group * codes_bytes, merged_codes + D41_LOCAL_GROUPS * codes_bytes + group * (codes_bytes / D41_FP8_BLOCK), state->mx.grid };
			if ( D41MxSmallReady(&grp_mx, &layer->o_a[group], state->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS) == 0u )
				batch_ok = 0u;
			desc.act[group] = grp_mx.codes; desc.act_scale[group] = grp_mx.scales;
			desc.w[group] = layer->o_a[group].weight; desc.ws[group] = layer->o_a[group].scale;
			desc.out[group] = state->wo_a_out; desc.in_dim[group] = D41_GROUP_WIDTH;
			desc.out_dim[group] = D41_GROUP_ROWS; desc.out_stride[group] = D41_WO_A_ROWS; desc.out_col[group] = group * D41_GROUP_ROWS;
		}
		if ( batch_ok != 0u )
		{
			for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
				LmWeightPrefetchNote(stream, layer->o_a[group].weight, (uint64_t)D41_GROUP_ROWS * D41_GROUP_WIDTH);
			if ( D41LaunchMxBatch(desc, D41_LOCAL_GROUPS, rows, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
	}
	for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
	{
		const D41Mx grp_mx = { merged_codes + group * codes_bytes, merged_codes + D41_LOCAL_GROUPS * codes_bytes + group * (codes_bytes / D41_FP8_BLOCK), state->mx.grid };
		if ( D41LinearMxEx(&layer->o_a[group], &grp_mx, state->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, sms, stream,
			D41_WO_A_ROWS, group * D41_GROUP_ROWS, 0, 0, 0, 0u, 0u) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41OutputProject(D41ModelState *state, const D41Layer *layer, uint32_t index, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( state->own_rows != 0u && state->o_b_ready != 0u && D41MxReady(&state->mx, state->own_rows, D41_WO_A_ROWS, state->row_invariant) != 0u )
		return D41OutputToOwners(state, index, rows, sms, stream);
	if ( D41QdqLinear(&layer->o_b, state->wo_a_out, state->partial, rows, D41_WO_A_ROWS, D41_HIDDEN, sms, state->row_invariant, &state->mx, stream) !=
		LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	state->owner_reduced = D41_ROWS ? 1u : 0u;
	return D41Launched();
}

static SparkStatus D41AttentionWhole(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step,
	SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const float *frequency = ratio > 0u ? state->compress_frequency : state->full_frequency;
	const D41Float2 *rope_sc = ratio > 0u ? state->rope_sc_compress : state->rope_sc_full;
	const uint32_t *bound = ratio == 2u ? state->bound_ratio2 : state->bound_ratio1;
	const uint32_t *length = ratio == 2u ? state->length_ratio2 : state->length_ratio1;
	const uint32_t local_width = D41_LOCAL_HEADS * D41_HEAD_DIM;
	const uint32_t own = state->own_rows, projected = own != 0u ? own : rows;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) &&
		!(own != 0u && step->tree == 0u && state->dump == 0 && state->step_reach <= ratio * D41_INDEX_TOPK) ? 1u : 0u;
	const uint64_t stride = D41DestinationStride(rows, D41_LOCAL_HEADS), query_stride = (uint64_t)rows * local_width;
	const float qk_scale = 1.0f / sqrtf((float)D41_HEAD_DIM);
	uint16_t *ring = (uint16_t *)state->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	uint16_t *packed = state->q_local + query_stride;
	uint16_t *own_qrq = state->own_q, *own_kv = state->own_q + (uint64_t)own * D41_QLORA;
	const uint32_t q_coded = own != 0u && D41MxReady(&state->mx, rows, D41_QLORA, state->row_invariant) != 0u ? 1u : 0u;
	const uint32_t q_mx = own == 0u && D41MxReady(&state->mx, rows, D41_QLORA, state->row_invariant) != 0u ? 1u : 0u;
	const uint32_t in_mx = state->mx_valid;
	const uint32_t kv_slots = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	const uint32_t kv_bytes = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	state->mx_valid = 0u;
	SparkStatus status;
	if ( (in_mx != 0u ? D41LinearPairMxEx(&layer->q_a, &layer->kv_a, &state->mx, state->q_latent, state->kv, projected, D41_HIDDEN, D41_QLORA,
		D41_HEAD_DIM, sms, stream, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
		D41LinearPair(&layer->q_a, &layer->kv_a, own != 0u ? state->own_out : state->xq, state->q_latent, state->kv,
		projected, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( q_coded != 0u )
	{
		uint8_t *block = (uint8_t *)state->moe_send;
		D41QKvNormRopeQdq(state->q_latent, layer->q_norm, (uint16_t *)0, block, block + (uint64_t)own * D41_QLORA,
			state->kv, layer->kv_norm, step->positions + state->own_first, frequency, own_kv, own, stream, rope_sc + (uint64_t)state->own_first * D41K_ROPE_PAIRS);
	}
	else if ( q_mx != 0u )
		D41QKvNormRopeQdq(state->q_latent, layer->q_norm, (uint16_t *)0, state->mx.codes, state->mx.scales,
			state->kv, layer->kv_norm, step->positions + state->own_first, frequency, state->window_kv, rows, stream, rope_sc + (uint64_t)state->own_first * D41K_ROPE_PAIRS);
	else
		D41QKvNormRopeQdq(state->q_latent, layer->q_norm, own != 0u ? own_qrq : state->qrq, (uint8_t *)0, (uint8_t *)0,
			state->kv, layer->kv_norm, step->positions + state->own_first, frequency, own != 0u ? own_kv : state->window_kv, projected, stream,
			rope_sc + (uint64_t)state->own_first * D41K_ROPE_PAIRS);
	if ( own != 0u )
	{
		status = D41Launched();
		if ( status == SPARK_STATUS_OK && q_coded != 0u )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_Q_CODE_ELEMENTS, state->moe_send,
				state->moe_received);
		else if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_QLORA, own_qrq, state->qrq);
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HEAD_DIM, own_kv, state->window_kv);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	const uint32_t idx_skip = own == 0u && state->dump == 0 && rows <= 64u ? D41_INDEX_TOPK : 0u;
	if ( q_coded != 0u )
	{
		const uint64_t segment = (uint64_t)own * D41_Q_CODE_ELEMENTS * sizeof(uint16_t);
		(void)D41UnpackQCodesLaunchC(D41_QLORA, D41Grid2(1u, rows), stream, (const uint8_t *)state->moe_received, state->mx.codes, state->mx.scales, own, segment);
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ||
			(indexed != 0u ? D41LinearPairMx(&layer->q_b, &layer->idx_q_b, &state->mx, state->q_local, state->idx_pack_local, rows, D41_QLORA,
			local_width, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, stream) :
			D41LinearMx(&layer->q_b, &state->mx, state->q_local, rows, D41_QLORA, local_width, sms, stream)) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( q_mx != 0u )
	{
		if ( (indexed != 0u ? D41LinearPairMxEx(&layer->q_b, &layer->idx_q_b, &state->mx, state->q_local, state->idx_pack_local, rows, D41_QLORA,
			local_width, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, stream,
			idx_skip != 0u ? step->sequence_of_row : (const uint32_t *)0, idx_skip != 0u ? length : (const uint32_t *)0,
			idx_skip != 0u ? bound : (const uint32_t *)0, idx_skip, state->row_invariant) :
			D41LinearMxEx(&layer->q_b, &state->mx, state->q_local, rows, D41_QLORA, local_width, sms, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant)) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( (indexed != 0u ? D41LinearPairEx(&layer->q_b, &layer->idx_q_b, state->qrq, state->q_local, state->idx_pack_local, rows, D41_QLORA,
		local_width, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, state->row_invariant, &state->mx, stream,
		idx_skip != 0u ? step->sequence_of_row : (const uint32_t *)0, idx_skip != 0u ? length : (const uint32_t *)0,
		idx_skip != 0u ? bound : (const uint32_t *)0, idx_skip) :
		D41Linear(&layer->q_b, state->qrq, state->q_local, rows, D41_QLORA, local_width, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( indexed != 0u && !D41_ROWS )
	{
		status = D41IndexQuerySkip(state, layer, index, step, packed, stream,
			idx_skip != 0u ? length : (const uint32_t *)0, idx_skip != 0u ? bound : (const uint32_t *)0, idx_skip);
		if ( status == SPARK_STATUS_OK )
			status = state->base.services->round(state->base.services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
				SPARK_STAGE_RUNNER_ROUND_BEGIN, rows, D41_INDEX_PACK, packed, state->q_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		D41Rope(state->q_local, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, frequency, 0u, 0, stream, rope_sc);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK && D41KvSource(index) && state->compress_done == 0u )
			status = D41Compress(state, layer, index, step, stream);
		{
			const SparkStatus fin = state->base.services->round(state->base.services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
				SPARK_STAGE_RUNNER_ROUND_FINISH, rows, D41_INDEX_PACK, packed, state->q_gathered);
			if ( status == SPARK_STATUS_OK )
				status = fin;
		}
		if ( status == SPARK_STATUS_OK )
			status = D41SelectWholeC(kv_slots, D41_SLOT_BYTES, state, index, step, bound, length, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	else
	{
		D41Rope(state->q_local, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, frequency, 0u, 0, stream, rope_sc);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK && D41KvSource(index) && state->compress_done == 0u )
			status = D41Compress(state, layer, index, step, stream);
		if ( status == SPARK_STATUS_OK && indexed != 0u )
			status = D41IndexQuerySkip(state, layer, index, step, (uint16_t *)0, stream,
				idx_skip != 0u ? length : (const uint32_t *)0, idx_skip != 0u ? bound : (const uint32_t *)0, idx_skip);
		if ( status == SPARK_STATUS_OK && indexed != 0u )
			status = D41SelectWholeC(kv_slots, D41_SLOT_BYTES, state, index, step, bound, length, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	const uint32_t fused = (rows > SPARK_STAGE_RUNNER_GRAPH_ROWS || (state->row_invariant == 0u && rows >= 4u && step->tree == 0u)) &&
		D41_LOCAL_HEADS <= D41A_QUERIES ? 1u : 0u;
	if ( fused == 0u && rows > D41_RECORDED_ROWS(state) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t *forks = D41ForkPositions(state, step, ratio), *offsets = D41SlotOffsets(state, step, ratio);
	const uint32_t *parents = step->tree != 0u ? step->parent_rows : (const uint32_t *)0;
	const uint32_t split_max = D41_RECORDED_ROWS(state) / 8u < D41FusedOutputRows ? D41_RECORDED_ROWS(state) / 8u : (uint32_t)D41FusedOutputRows;
	const uint32_t split_s = state->row_invariant != 0u || rows <= 8u ? 8u : 4u;
	const uint32_t split_decode_ok = D41_LOCAL_HEADS == D41A_QUERIES && state->own_rows == 0u && state->dump == 0 && state->mix_counters != 0 &&
		((state->row_invariant != 0u && split_max >= 1u) ||
		(step->tree == 0u && rows >= 1u && rows <= 8u && rows * split_s <= D41_RECORDED_ROWS(state))) ? 1u : 0u;
	const uint32_t coded = (fused != 0u || split_decode_ok != 0u) && D41MxReady(&state->mx, rows, D41_GROUP_WIDTH, state->row_invariant) != 0u ? 1u : 0u;
	uint16_t *const merged = coded != 0u ? (uint16_t *)0 : state->attn_merged;
	uint8_t *const merged_codes = coded != 0u ? (uint8_t *)state->attn_merged : (uint8_t *)0;
	if ( split_decode_ok != 0u )
	{
		const uint32_t attended = ratio > 0u ? 1u : 0u;
		const uint64_t ring_stride = state->recurrent_bytes / sizeof(uint16_t);
		const uint32_t step_rows = state->row_invariant != 0u ? split_max : rows;
		if ( coded == 0u )
		{
			for ( uint32_t r0 = 0u; r0 < rows; r0 += step_rows )
			{
				const uint32_t chunk = rows - r0 < step_rows ? rows - r0 : step_rows;
				if ( D41AttendSplitDecodeLaunchC(kv_slots, D41_SLOT_BYTES, D41_HEAD_DIM, 0u, state->latent_views[cache], attended,
					state->q_local, step->sequence_of_row, length, bound, state->selected, D41_INDEX_TOPK, state->window_kv, ring, ring_stride, D41_RING_ROWS,
					step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
					layer->sink, qk_scale, rope_sc, D41_GROUP_WIDTH / D41_HEAD_DIM, state->group_input, (uint8_t *)0, state->records_received, state->mix_counters,
					chunk, split_s, rows == 1u ? step->commit : 0u, stream, r0, forks, offsets, parents, 0u) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
					if ( D41SkinnyLinear(&layer->o_a[group], state->group_input + (uint64_t)group * chunk * D41_GROUP_WIDTH,
						state->wo_a_out + (uint64_t)r0 * D41_WO_A_ROWS, chunk, D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS,
						group * D41_GROUP_ROWS, state->row_invariant, stream) != LM_LAUNCH_OK )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		else
		{
			for ( uint32_t r0 = 0u; r0 < rows; r0 += step_rows )
			{
				const uint32_t chunk = rows - r0 < step_rows ? rows - r0 : step_rows;
				if ( D41AttendSplitDecodeLaunchC(kv_slots, D41_SLOT_BYTES, D41_HEAD_DIM, 1u, state->latent_views[cache], attended,
					state->q_local, step->sequence_of_row, length, bound, state->selected, D41_INDEX_TOPK, state->window_kv, ring, ring_stride, D41_RING_ROWS,
					step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
					layer->sink, qk_scale, rope_sc, D41_GROUP_WIDTH / D41_HEAD_DIM, (uint16_t *)0, merged_codes, state->records_received, state->mix_counters,
					chunk, split_s, rows == 1u ? step->commit : 0u, stream, r0, forks, offsets, parents, rows) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
		if ( rows > 1u && step->commit != 0u )
			(void)D41WindowRingStoreLaunchC(D41Grid1(rows), stream, state->window_kv, ring, step->positions, state->row_lane,
				state->row_ordinal, step->sequence_row_begin, step->recurrent_index, ring_stride, D41_RING_ROWS, D41_WINDOW, 1u, 0u, rows,
				step->commit, (const uint32_t *)0, (const uint32_t *)0);
		status = D41VerifyWindow(state, index, step, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( coded == 0u )
			return D41OutputProject(state, layer, index, rows, sms, stream);
		status = D41LaunchOaGroupsMx(state, layer, merged_codes, rows, sms, 1u, stream);
		return status != SPARK_STATUS_OK ? status : D41OutputProject(state, layer, index, rows, sms, stream);
	}
	if ( fused != 0u )
	{
		const uint32_t attended = ratio > 0u ? 1u : 0u;
		const uint64_t ring_stride = state->recurrent_bytes / sizeof(uint16_t);
		if ( D41AttendLaunchC(kv_slots, D41_SLOT_BYTES, D41_HEAD_DIM, 1u, 1u, state->latent_views[cache], attended, state->q_local, step->sequence_of_row, length,
			bound, state->selected, D41_INDEX_TOPK, state->window_kv, ring, ring_stride, D41_RING_ROWS, step->positions, state->row_lane,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, layer->sink, qk_scale, merged, frequency, D41_HEAD_DIM - D41_ROPE,
			D41_GROUP_WIDTH / D41_HEAD_DIM, merged_codes, rows, rows, 0u, stream, 0u, 0u, 0u, forks, offsets, parents, rope_sc, 1u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( ratio > 0u )
	{
		if ( LmLatentShardAttendHeadsLaunchC(kv_slots, kv_bytes, D41_SLOT_BYTES, D41_HEAD_DIM, 0u, LmKvShardToAnyView(state->latent_views[cache]),
			state->q_local, query_stride, D41_LOCAL_HEADS, D41_LOCAL_HEADS, step->sequence_of_row, length, bound, state->selected, D41_INDEX_TOPK, D41_INDEX_TOPK,
			qk_scale, state->records_received, stride, D41_LOCAL_HEADS, 1u, rows, stream, (const uint32_t *)0, (const uint32_t *)0, 4u, forks, offsets) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
		D41InitRecords(state->records_received, stride, rows, D41_LOCAL_HEADS, 1u, stream);
	const uint32_t prefetch_oa = 0u;
	if ( fused == 0u && step->tree != 0u )
		(void)D41WindowFoldLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, state->records_received, stride, D41_LOCAL_HEADS, state->q_local,
			query_stride, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
			step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, 1u, 0u, qk_scale, D41_LOCAL_HEADS, 1u, parents);
	else if ( fused == 0u && rows == 1u )
		(void)D41WindowFoldClusterLaunchC(D41Grid3(D41K_WINDOW_PARTS, D41_LOCAL_HEADS, rows), stream, state->records_received, D41_LOCAL_HEADS,
			state->q_local, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
			step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_WINDOW, qk_scale);
	else if ( fused == 0u && rows >= 16u && D41_LOCAL_HEADS % 4u == 0u )
		(void)D41WindowFoldWholeTiled4LaunchC(D41Grid2(rows, D41_LOCAL_HEADS / 4u), stream, state->records_received,
			D41_LOCAL_HEADS, state->q_local, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_WINDOW, qk_scale);
	else if ( fused == 0u )
		(void)D41WindowFoldWholeLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, state->records_received, D41_LOCAL_HEADS, state->q_local,
			state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
			step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_WINDOW, qk_scale);
	status = D41Launched();
	if ( status != SPARK_STATUS_OK )
		return status;
	status = D41VerifyWindow(state, index, step, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( D41OutputFuses(state, rows, fused) != 0u )
	{
		status = D41OutputFused(state, layer, step, ring, stride, frequency, stream);
		status = status != SPARK_STATUS_OK ? status : D41OutputProject(state, layer, index, rows, sms, stream);
		D41L2PrefetchJoin(state, stream, prefetch_oa);
		return status;
	}
	(void)D41WindowRingStoreLaunchC(D41Grid1(rows), stream, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal,
		step->sequence_row_begin, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, 1u, 0u, rows,
		step->commit, (const uint32_t *)0, (const uint32_t *)0);
	if ( fused == 0u )
		(void)D41MergeSinkLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, state->records_received, stride, 1u, D41_LOCAL_HEADS, layer->sink,
			state->attn_merged);
	if ( coded == 0u )
		D41Rope(state->attn_merged, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, frequency, 1u, 0, stream, rope_sc);
	status = D41Launched();
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( coded != 0u )
	{
		status = D41LaunchOaGroupsMx(state, layer, merged_codes, rows, sms, rows <= 16u ? 1u : 0u, stream);
		status = status != SPARK_STATUS_OK ? status : D41OutputProject(state, layer, index, rows, sms, stream);
		D41L2PrefetchJoin(state, stream, prefetch_oa);
		return status;
	}
	for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
	{
		if ( D41MxReady(&state->mx, rows, D41_GROUP_WIDTH, state->row_invariant) != 0u )
		{
			if ( D41MxQuantizeRows(state->attn_merged + (uint64_t)group * D41_GROUP_WIDTH, local_width, state->mx.codes, state->mx.scales, rows, D41_GROUP_WIDTH,
				stream) != LM_LAUNCH_OK ||
				D41LinearMxEx(&layer->o_a[group], &state->mx, state->wo_a_out, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, sms, stream,
				D41_WO_A_ROWS, group * D41_GROUP_ROWS, 0, 0, 0, 0u, 0u) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			continue;
		}
		(void)NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_WIDTH / 8u), rows, 1u, 0u, 1u, stream, state->attn_merged,
			state->group_input, local_width, group * D41_GROUP_WIDTH, D41_GROUP_WIDTH, 0u);
		if ( D41QdqLinear(&layer->o_a[group], state->group_input, state->wo_a_group, rows, D41_GROUP_WIDTH, D41_GROUP_ROWS, sms, state->row_invariant,
			&state->mx, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)NormSkl2_lm_slice_columns_pdl_bf16x8(D41Blocks(D41_GROUP_ROWS / 8u), rows, 1u, 0u, 1u, stream, state->wo_a_group,
			state->wo_a_out + (uint64_t)group * D41_GROUP_ROWS, D41_GROUP_ROWS, 0u, D41_GROUP_ROWS, D41_WO_A_ROWS);
	}
	status = D41OutputProject(state, layer, index, rows, sms, stream);
	D41L2PrefetchJoin(state, stream, prefetch_oa);
	return status;
}

static SparkStatus D41AttentionRows(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step,
	SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index), cache = D41CacheIndex(index);
	const uint32_t own = state->own_rows, first = state->own_first, parts = D41_HEADS / D41A_QUERIES;
	const uint32_t edge_need = (D41_WINDOW + state->own_pad + 7u) / 8u * 8u;
	const uint32_t live = first < rows ? (rows - first < own ? rows - first : own) : 0u, edge = own < edge_need ? own : edge_need;
	const uint32_t part_width = D41A_QUERIES * D41_HEAD_DIM, index_width = D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM;
	const float *frequency = ratio > 0u ? state->compress_frequency : state->full_frequency;
	const D41Float2 *rope_sc = ratio > 0u ? state->rope_sc_compress : state->rope_sc_full;
	const uint32_t *bound = ratio == 2u ? state->bound_ratio2 : state->bound_ratio1;
	const uint32_t *length = ratio == 2u ? state->length_ratio2 : state->length_ratio1;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) ? 1u : 0u, attended = ratio > 0u ? 1u : 0u;
	const float qk_scale = 1.0f / sqrtf((float)D41_HEAD_DIM);
	const uint64_t ring_stride = state->recurrent_bytes / sizeof(uint16_t);
	const uint64_t part_codes = 2u * (uint64_t)own * D41_GROUP_WIDTH, part_bytes = part_codes + part_codes / D41_FP8_BLOCK;
	const uint32_t kv_slots = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	uint16_t *ring = (uint16_t *)state->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	uint16_t *own_kv = state->own_q + (uint64_t)own * D41_QLORA;
	uint8_t *qcodes = (uint8_t *)state->moe_send, *qscales = qcodes + (uint64_t)own * D41_QLORA, *codes = (uint8_t *)state->attn_merged;
	const uint32_t in_mx = state->mx_valid;
	state->mx_valid = 0u;
	SparkStatus status;
	D41_STATIC_ASSERT(D41_HEADS % D41A_QUERIES == 0u && D41A_QUERIES == 2u * (D41_GROUP_WIDTH / D41_HEAD_DIM), "a part of the heads covers two output groups");
	if ( (in_mx != 0u ? D41LinearPairMx(&layer->q_a, &layer->kv_a, &state->mx, state->q_latent, state->kv, own, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, stream) :
		D41LinearPair(&layer->q_a, &layer->kv_a, state->own_out, state->q_latent, state->kv, own, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms,
		state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41QKvNormRopeQdq(state->q_latent, layer->q_norm, (uint16_t *)0, qcodes, qscales,
		state->kv, layer->kv_norm, step->positions + first, frequency, own_kv, own, stream, rope_sc + (uint64_t)first * D41K_ROPE_PAIRS);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, edge, D41_HEAD_DIM,
			own_kv + (uint64_t)(own - edge) * D41_HEAD_DIM, state->window_edges);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41WindowAssembleLaunchC(D41Grid1(own + D41_TP * edge), stream, own_kv, state->window_edges, state->window_kv, own, edge, first);
	for ( uint32_t part = 0u; part < parts; ++part )
	{
		uint16_t *query = state->q_local + (uint64_t)part * own * part_width;
		if ( D41MxGemmDense(qcodes, qscales, layer->q_b.weight + (uint64_t)part * part_width * D41_QLORA,
			layer->q_b.scale + (uint64_t)part * part_width * (D41_QLORA / D41_FP8_BLOCK), query, own, D41_QLORA, part_width, 0u, 0u,
			sms, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		D41Rope(query, own, D41A_QUERIES, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions + first, 0, frequency, 0u, 0, stream,
			rope_sc + (uint64_t)first * D41K_ROPE_PAIRS);
	}
	status = D41Launched();
	if ( status == SPARK_STATUS_OK && D41KvSource(index) && state->compress_done == 0u )
		status = D41Compress(state, layer, index, step, stream);
	if ( status == SPARK_STATUS_OK && indexed != 0u )
	{
		if ( D41MxGemmDense(qcodes, qscales, layer->idx_q_b.weight, layer->idx_q_b.scale, state->idx_pack_local, own, D41_QLORA, index_width, 0u, 0u, sms,
				stream) != LM_LAUNCH_OK ||
			D41Project(layer->idx_wp, state->x_complete != 0u ? state->x + (uint64_t)first * D41_HIDDEN : state->own_x, state->idx_w_full, 0, own,
				D41_HIDDEN, D41_LOCAL_INDEX_HEADS, sms, state->row_invariant, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		D41Rope(state->idx_pack_local, own, D41_LOCAL_INDEX_HEADS, D41_INDEX_DIM, D41_INDEX_DIM - D41_ROPE, step->positions + first, 0,
			state->compress_frequency, 0u, 0, stream, state->rope_sc_compress + (uint64_t)first * D41K_ROPE_PAIRS);
		(void)SparkDsv41FlashLaunchFp4Pow2Qdq(stream, state->idx_pack_local, (uint64_t)own * (index_width / 32u), 32u);
		(void)NormSkl2_lm_scale_elements_bf16_pdl(D41Blocks(((uint64_t)own * D41_LOCAL_INDEX_HEADS + 7u) >> 3u), 1u, 1u, 0u, 1u, stream, state->idx_w_full,
			(uint64_t)own * D41_LOCAL_INDEX_HEADS, (float)(1.0 / sqrt((double)D41_INDEX_DIM) / sqrt((double)D41_INDEX_HEADS)));
		if ( !D41_ROWS )
			(void)D41IndexPackLaunchC(D41Grid1(own), stream, state->idx_pack_local, state->idx_w_full, state->q_gathered, index_width, D41_LOCAL_INDEX_HEADS, D41_INDEX_PACK);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = D41SelectWholeC(kv_slots, D41_SLOT_BYTES, state, index, step, bound, length, stream);
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	D41_STATIC_ASSERT(D41_HEADS % (D41_ATTEND_TILES * D41A_QUERIES) == 0u, "the heads split into whole passes of query tiles");
	if ( live <= 12u && parts > 1u )
	{
		if ( D41AttendLaunchC(kv_slots, D41_SLOT_BYTES, D41_HEAD_DIM, 1u, 1u, state->latent_views[cache], attended, state->q_local, step->sequence_of_row + first, length,
			bound + first, state->own_selected, D41_INDEX_TOPK, state->window_kv, ring, ring_stride, D41_RING_ROWS, step->positions, state->row_lane + first,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, layer->sink, qk_scale, (uint16_t *)0, frequency, D41_HEAD_DIM - D41_ROPE,
			D41_GROUP_WIDTH / D41_HEAD_DIM, codes, own, live, first, stream, (uint64_t)own * part_width, 0u, part_bytes, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, rope_sc, parts) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( parts == D41_ATTEND_TILES * 2u )
	{
		if ( D41AttendLaunchC(kv_slots, D41_SLOT_BYTES, D41_HEAD_DIM, D41_ATTEND_TILES, 1u, state->latent_views[cache], attended, state->q_local, step->sequence_of_row + first, length,
			bound + first, state->own_selected, D41_INDEX_TOPK, state->window_kv, ring, ring_stride, D41_RING_ROWS, step->positions, state->row_lane + first,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, layer->sink, qk_scale, (uint16_t *)0, frequency, D41_HEAD_DIM - D41_ROPE,
			D41_GROUP_WIDTH / D41_HEAD_DIM, codes, own, live, first, stream, (uint64_t)own * part_width, 0u, part_bytes, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, rope_sc, 2u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		for ( uint32_t part = 0u; part < parts; part += D41_ATTEND_TILES )
		{
			const uint16_t *query = state->q_local + (uint64_t)part * own * part_width;
			uint8_t *part_out = codes + (uint64_t)part * part_bytes;
			const float *sink = layer->sink + part * D41A_QUERIES;
			if ( D41AttendLaunchC(kv_slots, D41_SLOT_BYTES, D41_HEAD_DIM, D41_ATTEND_TILES, 1u, state->latent_views[cache], attended, query, step->sequence_of_row + first, length,
				bound + first, state->own_selected, D41_INDEX_TOPK, state->window_kv, ring, ring_stride, D41_RING_ROWS, step->positions, state->row_lane + first,
				step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, sink, qk_scale, (uint16_t *)0, frequency, D41_HEAD_DIM - D41_ROPE,
				D41_GROUP_WIDTH / D41_HEAD_DIM, part_out, own, live, first, stream, (uint64_t)own * part_width, 0u, part_bytes, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, rope_sc, 1u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	(void)D41WindowRingStoreLaunchC(D41Grid1(rows), stream, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal,
		step->sequence_row_begin, step->recurrent_index, ring_stride, D41_RING_ROWS, D41_WINDOW, 1u, 0u, rows, step->commit, (const uint32_t *)0, (const uint32_t *)0);
	{
		const uint8_t *group_codes[D41_LOCAL_GROUPS], *group_scales[D41_LOCAL_GROUPS], *group_weights[D41_LOCAL_GROUPS], *group_weight_scales[D41_LOCAL_GROUPS];
		uint32_t group_columns[D41_LOCAL_GROUPS];
		D41_STATIC_ASSERT(D41_LOCAL_GROUPS <= D41_MX_MAX_GROUPS, "one launch multiplies every output group");
		for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
		{
			const uint8_t *part_out = codes + (uint64_t)(group / 2u) * part_bytes;
			const uint64_t sub = group % 2u;
			group_codes[group] = part_out + sub * own * D41_GROUP_WIDTH;
			group_scales[group] = part_out + part_codes + sub * own * (D41_GROUP_WIDTH / D41_FP8_BLOCK);
			group_weights[group] = layer->o_a[group].weight;
			group_weight_scales[group] = layer->o_a[group].scale;
			group_columns[group] = group * D41_GROUP_ROWS;
		}
		if ( D41MxGemmGrouped(group_codes, group_scales, group_weights, group_weight_scales, group_columns, D41_LOCAL_GROUPS, state->wo_a_out, own,
			D41_GROUP_WIDTH, D41_GROUP_ROWS, D41_WO_A_ROWS, sms, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( D41MxQuantize(state->wo_a_out, state->mx.codes, state->mx.scales, (uint64_t)own * D41_WO_A_ROWS, stream) != LM_LAUNCH_OK ||
		D41MxGemmDense(state->mx.codes, state->mx.scales, layer->o_b.weight, layer->o_b.scale, state->own_out, own, D41_WO_A_ROWS, D41_HIDDEN, 0u, 0u, sms,
			stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	state->owner_reduced = 1u;
	return D41Launched();
}

static SparkStatus D41AttentionSplit(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step, uint32_t own,
	SparkGpuStream stream)
{
	const uint32_t rows = step->rows, first = state->base.tp_rank * own;
	const uint32_t live = first < rows ? (rows - first < own ? rows - first : own) : 0u;
	const uint64_t live_bytes = (uint64_t)live * D41_HIDDEN * sizeof(uint16_t);
	SparkStatus status = SPARK_STATUS_OK;
	if ( live != 0u && SparkGpuMemcpyAsync(state->own_out, state->xq + (uint64_t)first * D41_HIDDEN, live_bytes,
		SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	state->own_rows = own;
	state->own_first = first;
	state->own_pad = own * D41_TP - rows;
	status = D41AttentionRows(state, layer, index, step, stream);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, state->own_out, state->partial);
	state->own_rows = 0u;
	state->own_first = 0u;
	state->own_pad = 0u;
	state->owner_reduced = 1u;
	return status;
}

static SparkStatus D41Attention(D41ModelState *state, const D41Layer *layer, uint32_t index, const SparkStageRunnerStep *step,
	SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, ratio = D41Ratio(index);
	const float *frequency = ratio > 0u ? state->compress_frequency : state->full_frequency;
	const D41Float2 *rope_sc = ratio > 0u ? state->rope_sc_compress : state->rope_sc_full;
	const uint32_t pair = D41PairRecords(state, rows);
	const uint32_t local = (index < D41_CANDIDATE_SOURCE ? state->local_attention : state->local_upper) != 0u ? 1u : 0u;
	const uint32_t record_heads = pair != 0u ? 2u * D41_LOCAL_HEADS : D41_LOCAL_HEADS, record_copies = pair != 0u ? 2u : 1u;
	const uint64_t destination_stride = D41DestinationStride(rows, record_heads);
	const uint32_t *bound = ratio == 2u ? state->bound_ratio2 : state->bound_ratio1;
	const uint32_t *length = ratio == 2u ? state->length_ratio2 : state->length_ratio1;
	const uint32_t local_width = D41_LOCAL_HEADS * D41_HEAD_DIM;
	const uint32_t indexed = ratio > 0u && D41IndexSource(index) ? 1u : 0u;
	const uint32_t gather_width = local_width + (indexed != 0u ? D41_INDEX_PACK : 0u);
	const uint64_t query_rank_stride = (uint64_t)rows * gather_width;
	const uint32_t cache = D41CacheIndex(index);
	const uint32_t kv_slots = cache < 3u ? D41_RATIO2_PAGE_SLOTS : D41_RATIO1_PAGE_SLOTS;
	const uint32_t kv_bytes = cache < 3u ? D41_RATIO2_PAGE_BYTES : D41_RATIO1_PAGE_BYTES;
	uint16_t *ring = (uint16_t *)state->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM;
	SparkStatus status;
	if ( D41_WHOLE )
	{
		const uint32_t split = D41AttentionSplitOwn(state, step);
		if ( split != 0u )
			return D41AttentionSplit(state, layer, index, step, split, stream);
		if ( D41SpreadRow(state, step) != 0u )
			return D41AttentionSpread(state, layer, index, step, stream);
		return D41RowsAttention(state) != 0u ? D41AttentionRows(state, layer, index, step, stream) : D41AttentionWhole(state, layer, index, step, stream);
	}
	const uint32_t in_mx = state->mx_valid, q_mx = D41MxReady(&state->mx, rows, D41_QLORA, state->row_invariant);
	state->mx_valid = 0u;
	if ( (in_mx != 0u ? D41LinearPairMx(&layer->q_a, &layer->kv_a, &state->mx, state->q_latent, state->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, stream) :
		D41LinearPair(&layer->q_a, &layer->kv_a, state->xq, state->q_latent, state->kv, rows, D41_HIDDEN, D41_QLORA, D41_HEAD_DIM, sms, state->row_invariant,
		&state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41QKvNormRopeQdq(state->q_latent, layer->q_norm, q_mx != 0u ? (uint16_t *)0 : state->qrq,
		q_mx != 0u ? state->mx.codes : (uint8_t *)0, q_mx != 0u ? state->mx.scales : (uint8_t *)0,
		state->kv, layer->kv_norm, step->positions, frequency, state->window_kv, rows, stream, rope_sc);
	if ( (q_mx != 0u ? (indexed != 0u ? D41LinearPairMx(&layer->q_b, &layer->idx_q_b, &state->mx, state->q_local, state->idx_pack_local, rows, D41_QLORA,
			local_width, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, stream) :
			D41LinearMx(&layer->q_b, &state->mx, state->q_local, rows, D41_QLORA, local_width, sms, stream)) :
		indexed != 0u ? D41LinearPair(&layer->q_b, &layer->idx_q_b, state->qrq, state->q_local, state->idx_pack_local, rows, D41_QLORA,
			local_width, D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM, sms, state->row_invariant, &state->mx, stream) :
		D41Linear(&layer->q_b, state->qrq, state->q_local, rows, D41_QLORA, local_width, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41Rope(state->q_local, rows, D41_LOCAL_HEADS, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, frequency, 0u, 0, stream, rope_sc);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK && D41KvSource(index) && state->compress_done == 0u )
		status = D41Compress(state, layer, index, step, stream);
	if ( status == SPARK_STATUS_OK && local != 0u && D41KvSource(index) )
		status = D41LandCacheC(kv_slots, kv_bytes, D41_SLOT_BYTES, state, cache, step, stream);
	if ( status == SPARK_STATUS_OK && indexed != 0u )
		status = D41IndexQuerySkip(state, layer, index, step, state->q_local + (uint64_t)rows * local_width, stream, 0, 0, 0u);
	if ( status == SPARK_STATUS_OK && local == 0u )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, gather_width, state->q_local, state->q_gathered);
	else if ( status == SPARK_STATUS_OK && indexed != 0u )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, D41_INDEX_PACK,
			state->q_local + (uint64_t)rows * local_width, state->q_gathered);
	if ( status == SPARK_STATUS_OK )
		status = D41Launched();
	if ( status == SPARK_STATUS_OK && indexed != 0u )
	{
		const uint16_t *packed = local != 0u ? state->q_gathered : state->q_gathered + (uint64_t)rows * local_width;
		const uint64_t packed_stride = local != 0u ? (uint64_t)rows * D41_INDEX_PACK : query_rank_stride;
		status = D41SelectC(kv_slots, D41_SLOT_BYTES, state, index, step, bound, length, packed, packed_stride, stream);
	}
	if ( status == SPARK_STATUS_OK && ratio > 0u && local != 0u )
		status = D41LocalPartialsC(kv_slots, kv_bytes, D41_SLOT_BYTES, state, index, step, bound, length, stream);
	else if ( status == SPARK_STATUS_OK && ratio > 0u )
		status = D41PartialsC(kv_slots, kv_bytes, D41_SLOT_BYTES, state, index, step, bound, length, query_rank_stride, record_heads, record_copies, stream);
	else if ( status == SPARK_STATUS_OK )
	{
		D41InitRecords(local != 0u ? state->records_received : state->records_send, destination_stride, rows, record_heads, D41_TP, stream);
		status = D41Launched();
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( local != 0u )
		for ( uint32_t source = 0u; source < D41_TP; ++source )
			(void)D41WindowFoldLaunchC(D41Grid2(rows, D41_LOCAL_HEADS), stream, state->records_received + (uint64_t)source * destination_stride,
				destination_stride, D41_LOCAL_HEADS, state->q_local, (uint64_t)rows * local_width, state->window_kv,
				state->ring_landing + (uint64_t)source * D41_RING_LANDING_ROWS * D41_HIDDEN + (uint64_t)index * D41_RING_ELEMENTS, step->positions, state->row_lane,
				state->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, 0u, D41_RING_ROWS, D41_WINDOW, D41_TP,
				source, 1.0f / sqrtf((float)D41_HEAD_DIM), D41_LOCAL_HEADS, 1u, (const uint32_t *)0);
	else
		(void)D41WindowFoldLaunchC(D41Grid2(rows, D41_HEADS), stream, state->records_send, destination_stride, D41_LOCAL_HEADS,
			state->q_gathered, query_rank_stride, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal,
			step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS,
			D41_WINDOW, D41_TP, state->base.tp_rank,
			1.0f / sqrtf((float)D41_HEAD_DIM), record_heads, record_copies, step->tree != 0u ? step->parent_rows : (const uint32_t *)0);
	status = D41Launched();
	if ( status != SPARK_STATUS_OK )
		return status;
	status = D41VerifyWindow(state, index, step, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41WindowRingStoreLaunchC(D41Grid1(rows), stream, state->window_kv, ring, step->positions, state->row_lane, state->row_ordinal,
		step->sequence_row_begin, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, D41_TP,
		state->base.tp_rank, rows, step->commit, (const uint32_t *)0, (const uint32_t *)0);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK && local == 0u )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, record_copies * rows, D41_RECORD_ROW_ELEMENTS,
			state->records_send, state->records_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	{
		uint16_t *merged = pair != 0u ? state->group_input : state->attn_merged;
		(void)D41MergeSinkLaunchC(D41Grid2(rows, record_heads), stream, state->records_received, destination_stride, D41_TP,
			record_heads, pair != 0u ? layer->group_sink : layer->sink, merged);
		D41Rope(merged, rows, record_heads, D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, step->positions, 0, frequency, 1u, 0, stream, rope_sc);
	}
	status = D41Launched();
	const uint32_t oa_mx = pair == 0u && D41MxReady(&state->mx, rows, 2u * local_width, state->row_invariant) != 0u ? 1u : 0u;
	if ( status == SPARK_STATUS_OK && pair == 0u )
	{
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER, rows, local_width, state->attn_merged,
			state->attn_gathered);
		if ( status == SPARK_STATUS_OK )
		{
			if ( oa_mx != 0u )
				(void)D41RankMajorMxLaunchC(D41Grid2(D41Blocks((2u * local_width) / 8u), rows), stream, state->attn_gathered, state->mx.codes, state->mx.scales, rows, local_width, 2u, (state->base.tp_rank / 2u) * 2u);
			else
				(void)NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks((2u * local_width) / 8u), rows, 1u, 0u, 1u, stream, state->attn_gathered,
					state->group_input, rows, local_width, 2u, (state->base.tp_rank / 2u) * 2u);
			status = D41Launched();
		}
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( (oa_mx != 0u ? D41LinearMx(&layer->o_a[0], &state->mx, state->wo_a_out, rows, 2u * local_width, D41_WO_A_ROWS, sms, stream) :
		D41QdqLinear(&layer->o_a[0], state->group_input, state->wo_a_out, rows, 2u * local_width, D41_WO_A_ROWS, sms, state->row_invariant, &state->mx,
		stream)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( D41QdqLinear(&layer->o_b, state->wo_a_out, state->partial, rows, D41_WO_A_ROWS, D41_HIDDEN, sms, state->row_invariant, &state->mx, stream) !=
		LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return D41Launched();
}

static SparkStatus D41DumpRows(D41ModelState *state, uint32_t layer, uint32_t kind, const uint16_t *rows_bf16, uint32_t rows,
	uint32_t width, SparkGpuStream stream);

static int32_t D41ExpertsSplit(const uint8_t *cells, const uint16_t *activation, uint16_t *output, const D41ModelState *state, uint32_t rows,
	uint32_t routes, uint32_t packed, uint32_t input_dimension, uint32_t output_dimension, uint32_t groups, SparkGpuStream stream,
	const uint8_t *backup, uint32_t primary_groups)
{
	const uint32_t *source = packed != 0u ? (const uint32_t *)0 : state->route_source_token;
	if ( rows <= D41_SKINNY_EXPERT_ROWS || state->row_invariant != 0u )
		return LmSkinnyCellExpertsSplit(cells, backup, backup != 0 ? primary_groups : groups, activation, output, state->group_row_offset, source,
			groups, routes, rows, packed, input_dimension, output_dimension, LM_SKINNY_CELL_TILE_K, stream);
	if ( backup != 0 )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmCellMmaExperts(cells, activation, output, state->group_row_offset, source, groups, routes, packed, input_dimension,
		output_dimension, LM_SKINNY_CELL_TILE_K, stream);
}

static void D41SharedSlice(uint32_t rank, uint32_t *first, uint32_t *width)
{
	D41SharedPart(D41_ROWS ? 0u : rank, D41_ROWS ? 1u : D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, first, width);
}

static uint32_t D41SharedSplitStep(const D41ModelState *state, uint32_t rows)
{
	const uint32_t room = state->base.max_rows < D41_OWN_ROWS_MIN ? state->base.max_rows : D41_OWN_ROWS_MIN;
	const uint32_t cap = D41_TP >= 8u && state->dump == 0 ? state->base.max_rows : room;
	const uint32_t fit = state->row_invariant != 0u || (rows <= D41_SHARED_SPLIT_ROWS &&
		(rows <= LM_SKINNY_ROWS_WIDE || (state->dump == 0 && D41MxReady(&state->mx, rows, D41_HIDDEN, state->row_invariant) != 0u))) ? 1u : 0u;
	return D41_ROWS && state->own_rows == 0u && fit != 0u && 2u * rows <= cap ? 1u : 0u;
}

static SparkStatus D41SharedPartials(D41ModelState *state, const D41Layer *layer, uint32_t rows, uint64_t stride, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t count = D41_SHARED_ROUTED != 0u ? D41_TP : 0u;
	uint32_t any_dequant = 0u;
	for ( uint32_t source = 0u; source < count; ++source )
	{
		uint32_t first, width;
		D41SharedSlice(source, &first, &width);
		if ( D41MxReady(&state->mx, rows, width, state->row_invariant) == 0u )
			any_dequant = 1u;
	}
	if ( any_dequant != 0u && state->dump == 0 && count == 4u && D41_HIDDEN_SLICE % 16u == 0u )
	{
		D41SharedPartialsDesc desc;
		memset(&desc, 0, sizeof(desc));
		uint32_t fused_ok = 1u;
		for ( uint32_t source = 0u; source < 4u; ++source )
		{
			uint32_t first, width;
			D41SharedSlice(source, &first, &width);
			if ( width > D41_SHARED_SLICE_MAX || (width & 31u) != 0u || ((uintptr_t)layer->sh_w2_part[source].weight & 15u) != 0u )
				fused_ok = 0u;
			desc.w[source] = layer->sh_w2_part[source].weight;
			desc.ws[source] = layer->sh_w2_part[source].scale;
			desc.out[source] = state->shared_out + (uint64_t)source * rows * D41_HIDDEN_SLICE;
			desc.width[source] = width;
		}
		if ( fused_ok != 0u )
		{
			for ( uint32_t source = 0u; source < 4u; ++source )
				LmWeightPrefetchNote(stream, desc.w[source], (uint64_t)D41_HIDDEN_SLICE * desc.width[source]);
			const uint32_t blocks = 4u * (D41_HIDDEN_SLICE / 16u);
			if ( rows == 1u )
				(void)D41SharedPartialsFusedLaunchC(1u, D41_HIDDEN_SLICE, D41Grid1(blocks), stream, &desc, state->moe_received, stride, rows);
			else
				(void)D41SharedPartialsFusedLaunchC(8u, D41_HIDDEN_SLICE, D41Grid2(blocks, (rows + 7u) / 8u), stream, &desc, state->moe_received, stride, rows);
			return D41Launched();
		}
	}
	if ( any_dequant != 0u )
	{
		(void)D41SharedDequantAllLaunchC(D41Grid3(D41Blocks(D41_SHARED_SLICE_MAX / 8u), rows, count), stream, state->moe_received, state->shared_act, rows, stride, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE);
	}
	if ( any_dequant == 0u && count == 4u && (rows <= 16u || state->row_invariant != 0u) )
	{
		D41MxBatchDesc desc;
		memset(&desc, 0, sizeof(desc));
		uint32_t batch_ok = 1u;
		for ( uint32_t source = 0u; source < count; ++source )
		{
			uint32_t first, width;
			const uint8_t *codes = (const uint8_t *)(state->moe_received + (uint64_t)source * stride);
			uint16_t *partial = state->shared_out + (uint64_t)source * rows * D41_HIDDEN_SLICE;
			D41SharedSlice(source, &first, &width);
			const D41Mx sh_mx = { (uint8_t *)codes, (uint8_t *)codes + (uint64_t)rows * width, state->mx.grid };
			if ( D41MxSmallReady(&sh_mx, &layer->sh_w2_part[source], partial, rows, width, D41_HIDDEN_SLICE) == 0u )
				batch_ok = 0u;
			desc.act[source] = sh_mx.codes;
			desc.act_scale[source] = sh_mx.scales;
			desc.w[source] = layer->sh_w2_part[source].weight;
			desc.ws[source] = layer->sh_w2_part[source].scale;
			desc.out[source] = partial;
			desc.in_dim[source] = width;
			desc.out_dim[source] = D41_HIDDEN_SLICE;
			desc.out_stride[source] = D41_HIDDEN_SLICE;
		}
		if ( batch_ok != 0u )
		{
			for ( uint32_t source = 0u; source < count; ++source )
				LmWeightPrefetchNote(stream, layer->sh_w2_part[source].weight, (uint64_t)D41_HIDDEN_SLICE * desc.in_dim[source]);
			if ( D41LaunchMxBatch(desc, count, rows, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return D41Launched();
		}
	}
	for ( uint32_t source = 0u; source < count; ++source )
	{
		uint32_t first, width;
		const uint8_t *codes = (const uint8_t *)(state->moe_received + (uint64_t)source * stride);
		uint16_t *partial = state->shared_out + (uint64_t)source * rows * D41_HIDDEN_SLICE;
		int32_t launched;
		D41SharedSlice(source, &first, &width);
		if ( D41MxReady(&state->mx, rows, width, state->row_invariant) != 0u )
		{
			const D41Mx sh_mx = { (uint8_t *)codes, (uint8_t *)codes + (uint64_t)rows * width, state->mx.grid };
			launched = D41LinearMx(&layer->sh_w2_part[source], &sh_mx, partial, rows, width, D41_HIDDEN_SLICE, sms, stream);
		}
		else
			launched = D41Linear(&layer->sh_w2_part[source], state->shared_act + (uint64_t)first * rows, partial, rows, width, D41_HIDDEN_SLICE,
				sms, state->row_invariant, (const D41Mx *)0, stream);
		if ( launched != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return D41Launched();
}

static uint32_t D41Exchanges(const D41ModelState *state)
{
	return D41_ROWS && state->own_rows >= 64u && state->dump == 0 && state->row_invariant == 0u && state->exchange_totals_host != 0 &&
		state->counts_ready != 0 && state->owner_host != 0 ? 1u : 0u;
}

static int32_t D41SharedUp(D41ModelState *state, const D41Layer *layer, uint32_t rows, uint32_t sms, uint32_t use_mx, SparkGpuStream stream)
{
	if ( use_mx != 0u )
		return D41LinearPairMxEx(&layer->sh_w1, &layer->sh_w3, &state->mx, state->shared_gate, state->shared_up, rows, D41_HIDDEN, state->shared_width,
			state->shared_width, sms, stream, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant);
	const uint32_t own = state->own_rows;
	if ( own != 0u && D41MxReady(&state->mx, rows, D41_HIDDEN, state->row_invariant) != 0u )
	{
		const uint64_t segment = (uint64_t)own * D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t);
		for ( uint32_t source = 0u; source < D41_TP; ++source )
		{
			const uint8_t *codes = (const uint8_t *)state->moe_received + source * segment;
			const uint64_t first = (uint64_t)source * own * state->shared_width;
			if ( D41MxGemmDense(codes, codes + (uint64_t)own * D41_HIDDEN, layer->sh_w1.weight, layer->sh_w1.scale, state->shared_gate + first, own,
				D41_HIDDEN, state->shared_width, 0u, 0u, sms, stream) != LM_LAUNCH_OK ||
				D41MxGemmDense(codes, codes + (uint64_t)own * D41_HIDDEN, layer->sh_w3.weight, layer->sh_w3.scale, state->shared_up + first, own,
				D41_HIDDEN, state->shared_width, 0u, 0u, sms, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		return LM_LAUNCH_OK;
	}
	return D41LinearPair(&layer->sh_w1, &layer->sh_w3, state->xq, state->shared_gate, state->shared_up, rows, D41_HIDDEN, state->shared_width,
		state->shared_width, sms, state->row_invariant, &state->mx, stream);
}

static SparkStatus D41ExchangeReturn(D41ModelState *state, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t own = state->own_rows, first = state->own_first;
	const uint32_t live = first < step->rows ? (step->rows - first < own ? step->rows - first : own) : 0u;
	SparkStatus status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, state->exchange_rows, D41_HIDDEN,
		state->moe_final, state->partial);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->exchange_direct != 0u )
	{
		if ( SparkGpuStreamWaitEvent(stream, state->shared_join, 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41DirectFinishLaunchC(D41_TP, D41Grid2(D41Blocks(D41_HIDDEN / 8u), own), stream, state->partial, state->exchange_slot, state->shared_out, live, D41_HIDDEN, state->own_out);
		return D41Launched();
	}
	if ( state->moe_rows != 0u )
		(void)D41ShuffleSumLaunchC(D41_TP, D41Grid2(D41Blocks(D41_HIDDEN / 8u), state->moe_rows), stream, state->partial, state->exchange_slot, state->shuffle_received.first, state->shuffle_rows, D41_HIDDEN, state->moe_send);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, state->shuffle_rows, D41_HIDDEN, state->moe_send,
			state->moe_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkGpuStreamWaitEvent(stream, state->shared_join, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ShuffleFinishLaunchC(D41Grid2(D41Blocks(D41_HIDDEN / 8u), own), stream, state->moe_received, state->shared_out, live, first, D41_TP, state->shuffle_rows, D41_HIDDEN, state->own_out);
	return D41Launched();
}

static SparkStatus D41MoeExchanged(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t index = (uint32_t)(layer - state->layers), held = D41HasBackupLayer(index) != 0u && state->backup_cells != 0 ? 1u : 0u;
	const uint32_t copies = held != 0u ? D41BackupCopies(index) : 0u;
	const uint32_t groups = D41_LOCAL_EXPERTS + copies * D41_LOCAL_EXPERTS, rows = state->exchange_live, routes = rows * D41_TOPK;
	uint16_t *gate_up = state->expert_slice;
	uint8_t *codes = (uint8_t *)state->expert_act;
	if ( rows == 0u )
		return D41ExchangeReturn(state, step, stream);
	(void)D41RouteLocalLaunchC(D41Grid1((routes + 255u) / 256u), stream, state->route_expert, state->route_weight, state->route_global, routes,
		state->expert_group + (uint64_t)index * D41_EXPERTS, D41_LOCAL_EXPERTS, groups, D41_EXPERTS);
	if ( LmRouteBuildC(held != 0u ? D41_HELD_EXPERTS + 1u : D41_LOCAL_EXPERTS + 1u, state->route_expert, rows, routes, D41_TOPK, state->group_row_offset,
		state->route_packed_row, state->route_source_token, 2u * D41_MOE_INTER, D41_HIDDEN, D41_GEMM_TILE_N, D41_GEMM_TILE_N, state->tile_prefix_up, state->tile_prefix_down, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( LmPackedRouteWeightLaunch(state->route_packed_row, state->route_weight, state->packed_weight, routes, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41FinalizeMapLaunchC(D41_TP, D41Grid1((rows + 255u) / 256u), stream, state->route_expert, state->route_packed_row, state->exchange_received.first, state->exchange_rows, D41_TOPK, groups, rows, D41_CELL_MX_MAPPED, state->route_output_row);
	(void)D41RecordPlaceLaunchC(D41_TP, D41Grid1((routes + 255u) / 256u), stream, state->route_source_token, routes, state->exchange_received.first, state->exchange_rows);
	D41CellMxCodes received = D41CellMxPacked((const uint8_t *)state->moe_received, (const uint8_t *)state->moe_received + D41_HIDDEN, D41_HIDDEN);
	received.code_stride = (uint64_t)D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t);
	received.scale_stride = received.code_stride;
	D41CellMxCodes down = D41CellMxPacked(codes, codes + (uint64_t)routes * D41_MOE_INTER, D41_MOE_INTER);
	down.output_rows = state->route_output_row;
	down.mapped_output = state->moe_final;
	if ( D41Launched() != SPARK_STATUS_OK ||
		D41CellMxExpertsSplitC(layer->e_w13_cells, held != 0u ? layer->e_w13_backup : (const uint8_t *)0, held != 0u ? D41_LOCAL_EXPERTS : 0u,
		&received, gate_up, state->group_row_offset, state->route_source_token, groups, routes, 0u, D41_HIDDEN, 2u * D41_MOE_INTER, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExpertActLaunchC(D41Grid2(D41Blocks(D41_MOE_INTER / 8u), routes < D41_ACT_BLOCKS ? routes : D41_ACT_BLOCKS), stream, gate_up, state->packed_weight, state->group_row_offset, groups, codes, (uint16_t *)0, routes, D41_MOE_INTER, D41_SWIGLU_LIMIT);
	if ( D41Launched() != SPARK_STATUS_OK ||
		D41CellMxExpertsSplitC(layer->e_w2_cells, held != 0u ? layer->e_w2_backup : (const uint8_t *)0, held != 0u ? D41_LOCAL_EXPERTS : 0u, &down,
			state->expert_slice, state->group_row_offset, (const uint32_t *)0, groups, routes, 1u, D41_MOE_INTER, D41_HIDDEN, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExchangeFinalizeLaunchC(D41_TP, D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), stream, state->expert_slice, state->route_packed_row, state->route_expert, state->exchange_received.first, state->exchange_rows, D41_TOPK, groups, D41_HIDDEN, 1u, state->moe_final);
	const SparkStatus status = D41Launched();
	return status != SPARK_STATUS_OK ? status : D41ExchangeReturn(state, step, stream);
}

static uint32_t D41RoutesFuse(const D41ModelState *state, uint32_t rows)
{
	return state->own_rows == 0u && state->dump == 0 && rows >= 1u && rows <= D41FusedRouteRows ? 1u : 0u;
}

static int32_t D41FusedRoutes(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, uint32_t rows, SparkGpuStream stream)
{
	const D41FusedRouteArguments fused = { state->router_logits, layer->router_bias, state->expert_group + (uint64_t)(layer - state->layers) * D41_EXPERTS,
		state->route_expert, state->route_weight, state->route_global, state->group_row_offset, state->route_packed_row, state->route_source_token,
		state->tile_prefix_up, state->tile_prefix_down, state->packed_weight, step->route_fault, state->route_counters, 0u,
		(2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N };
	return D41FusedRouteLaunch(&fused, rows, stream);
}

#if D41_HELD_EXPERTS + 1u <= 96u
static SparkStatus D41LaunchFusedRouterBalance(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step,
	uint32_t index, uint32_t copies, uint32_t rows, uint32_t bal_row_inv, SparkGpuStream stream)
{
	const uint32_t max_r = rows == 1u ? 1u : rows <= 4u ? 4u : rows <= 8u ? 8u : 12u;
	LmWeightPrefetchNote(stream, layer->router, (uint64_t)D41_EXPERTS * D41_HIDDEN * sizeof(uint16_t));
	(void)D41FusedRouterBalanceLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, max_r,
		D41Grid1(D41_EXPERTS), stream, layer->router, state->x, state->router_logits, layer->router_bias, D41_ROUTE_SCALE, step->route_fault,
		state->route_expert, state->route_weight, state->route_global, rows, state->base.tp_rank, copies, bal_row_inv,
		state->expert_owner + (uint64_t)index * D41_EXPERTS, state->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS,
		state->expert_group + (uint64_t)index * D41_EXPERTS, state->group_row_offset, state->route_packed_row, state->route_source_token,
		(uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_HELD_EXPERTS + 1u), (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N,
		state->tile_prefix_up, (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, state->tile_prefix_down, state->packed_weight,
		state->route_counters, (const uint32_t *)0);
	return D41Launched();
}
#endif

static int32_t D41MoeWholeSplitW13(D41ModelState *state, const D41Layer *layer, uint16_t *gate_up, uint32_t balanced, uint32_t groups,
	uint32_t routes, uint32_t fast_direct, SparkGpuStream stream)
{
#if D41_ROWS
	if ( fast_direct != 0u )
	{
		const uint32_t max_active = routes < groups ? routes : groups;
		(void)D41CompactActiveExpertsLaunchC(D41_HELD_EXPERTS, D41Grid1(1u), stream, state->group_row_offset, state->tile_prefix_up, groups);
		return D41CellMxSplitW13DirectLaunchC(3u, D41_HELD_EXPERTS, D41_HIDDEN, 2u * D41_MOE_INTER,
			D41Grid1(max_active * ((2u * D41_MOE_INTER) / 128u)), stream, layer->e_w13_cells, balanced != 0u ? layer->e_w13_backup : (const uint8_t *)0,
			balanced != 0u ? D41_LOCAL_EXPERTS : 0u, state->mx.codes, state->mx.scales, gate_up, state->group_row_offset, state->route_source_token,
			state->tile_prefix_up, routes) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	(void)fast_direct;
	const uint32_t local_routes = (routes + D41_TP - 1u) / D41_TP;
	const D41CellMxCodes mx = D41CellMxPacked(state->mx.codes, state->mx.scales, D41_HIDDEN);
	return D41CellMxExpertsSplitC(layer->e_w13_cells, balanced != 0u ? layer->e_w13_backup : (const uint8_t *)0, balanced != 0u ? D41_LOCAL_EXPERTS : 0u,
		&mx, gate_up, state->group_row_offset, state->route_source_token, groups, local_routes, 0u,
		D41_HIDDEN, 2u * D41_MOE_INTER, stream);
}

static int32_t D41MoeWholeSplitW2(D41ModelState *state, const D41Layer *layer, const uint8_t *codes, uint32_t balanced, uint32_t groups,
	uint32_t routes, uint32_t fast_direct, SparkGpuStream stream)
{
#if D41_ROWS
	if ( fast_direct != 0u )
	{
		const uint32_t max_active = routes < groups ? routes : groups;
		return D41CellMxSplitW2DirectLaunchC(D41_HELD_EXPERTS, D41_MOE_INTER, D41_HIDDEN,
			D41Grid1(max_active * (D41_HIDDEN / 128u)), stream, layer->e_w2_cells, balanced != 0u ? layer->e_w2_backup : (const uint8_t *)0,
			balanced != 0u ? D41_LOCAL_EXPERTS : 0u, codes, codes + (uint64_t)routes * D41_MOE_INTER, state->expert_slice, state->group_row_offset,
			state->tile_prefix_up, routes) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	(void)fast_direct;
	const uint32_t local_routes = (routes + D41_TP - 1u) / D41_TP;
	const D41CellMxCodes mx = D41CellMxPacked(codes, codes + (uint64_t)routes * D41_MOE_INTER, D41_MOE_INTER);
	return D41CellMxExpertsSplitC(layer->e_w2_cells, balanced != 0u ? layer->e_w2_backup : (const uint8_t *)0, balanced != 0u ? D41_LOCAL_EXPERTS : 0u,
		&mx, state->expert_slice, state->group_row_offset,
		(const uint32_t *)0, groups, local_routes, 1u, D41_MOE_INTER, D41_HIDDEN, stream);
}

static SparkStatus D41LaunchFusedRouterPacked(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step,
	uint32_t rows, uint32_t *active_out, SparkGpuStream stream)
{
	const uint32_t max_r = rows == 1u ? 1u : rows <= 4u ? 4u : 8u;
	LmWeightPrefetchNote(stream, layer->router, (uint64_t)D41_EXPERTS * D41_HIDDEN * sizeof(uint16_t));
	(void)D41FusedRouterPackedLaunchC(max_r, D41Grid1(D41_EXPERTS), stream,
		layer->router, state->x, state->router_logits, layer->router_bias, D41_ROUTE_SCALE, step->route_fault, state->route_expert,
		state->route_weight, state->group_row_offset, state->route_packed_row, state->route_source_token,
		(uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_EXPERTS), (2u * D41_EXPERT_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N,
		state->tile_prefix_up, (D41_HIDDEN_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, state->tile_prefix_down, state->packed_weight,
		rows, state->route_counters, (const uint32_t *)0, active_out);
	return D41Launched();
}

static SparkStatus D41FillBackups(D41ModelState *state, const D41Layer *layer, SparkGpuStream stream);

static SparkStatus D41MoeWhole(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( D41Exchanges(state) != 0u )
		return D41MoeExchanged(state, layer, step, stream);
	const uint32_t rows = step->rows, sms = step->multiprocessors, routes = rows * D41_TOPK, index = (uint32_t)(layer - state->layers);
	if ( D41_ROWS && state->own_rows == 0u && state->dump == 0 && D41HasBackupLayer(index) != 0u && state->backup_cells != 0 &&
		((state->backup_filled >> index) & 1u) == 0u )
	{
		const uint64_t row_bytes = (uint64_t)D41_HIDDEN * sizeof(uint16_t);
		const uint64_t peer_bytes = (uint64_t)D41_BACKUP_PAIR * ((state->backup_group13 + state->backup_group2 + row_bytes - 1u) / row_bytes) * row_bytes;
		SparkGpuCaptureStatus capturing = SPARK_GPU_CAPTURE_STATUS_NONE;
		if ( peer_bytes <= (uint64_t)state->base.max_rows * D41_MOE_ROW_ELEMENTS * sizeof(uint16_t) &&
			SparkGpuStreamIsCapturing(stream, &capturing) == SPARK_GPU_SUCCESS && capturing == SPARK_GPU_CAPTURE_STATUS_NONE )
		{
			const SparkStatus filled = D41FillBackups(state, layer, stream);
			if ( filled != SPARK_STATUS_OK )
				return filled;
		}
	}
	const uint32_t in_mx = state->mx_valid, mx_down = state->dump == 0 && rows > D41_SKINNY_EXPERT_ROWS ? 1u : 0u;
	const uint32_t split = D41SharedSplitStep(state, rows);
	const uint32_t shared_block = D41_ROWS ? (rows + D41_TP - 1u) / D41_TP : rows, shared_first = D41_ROWS ? state->base.tp_rank * shared_block : 0u;
	const uint32_t shared_rows = split == 0u && shared_first < rows ? (rows - shared_first < shared_block ? rows - shared_first : shared_block) : 0u;
	const uint32_t balanced = D41_ROWS && state->own_rows == 0u && state->dump == 0 && D41HasBackupLayer(index) != 0u &&
		((state->backup_filled >> index) & 1u) != 0u && (rows <= D41_SKINNY_EXPERT_ROWS || state->row_invariant != 0u || (in_mx != 0u && mx_down != 0u)) ? 1u : 0u;
	const uint32_t copies = balanced != 0u ? D41BackupCopies(index) : 0u, groups = D41_LOCAL_EXPERTS + copies * D41_LOCAL_EXPERTS;
	uint32_t split_first = 0u, split_width = 0u;
	uint16_t *gate_up = state->expert_slice;
	uint8_t *codes = (uint8_t *)state->expert_act;
	SparkStatus status;
	state->mx_valid = 0u;
	if ( split != 0u )
		D41SharedPart(state->base.tp_rank, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, &split_first, &split_width);
	if ( D41_ROWS && split == 0u )
	{
		const uint64_t zero_bytes = (uint64_t)rows * D41_HIDDEN * sizeof(uint16_t);
		if ( SparkGpuMemsetAsync(state->shared_out, 0, zero_bytes, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t routed = balanced == 0u ? D41RoutesFuse(state, rows) : 0u;
	const uint32_t bal_row_inv = state->row_invariant != 0u || rows <= D41_VERIFY_INVARIANT_SEQS ? 1u : 0u;
	const uint32_t fused_bal = balanced != 0u && state->own_rows == 0u && state->dump == 0 && rows <= 256u && D41_HELD_EXPERTS + 1u <= 96u ? 1u : 0u;
	const uint32_t fused_router_bal = fused_bal != 0u && (rows <= D41_VERIFY_INVARIANT_SEQS || (state->row_invariant != 0u && rows <= 12u)) &&
		(((uintptr_t)layer->router | (uintptr_t)state->x) & 15u) == 0u ? 1u : 0u;
	const uint32_t fused_bal_topk = fused_bal != 0u && rows <= 8u ? 1u : 0u;
	if ( fused_router_bal != 0u )
	{
#if D41_HELD_EXPERTS + 1u <= 96u
		if ( D41LaunchFusedRouterBalance(state, layer, step, index, copies, rows, bal_row_inv, stream) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
#endif
	}
	else if ( state->own_rows == 0u &&
		(D41Project(layer->router, state->x, 0, state->router_logits, rows, D41_HIDDEN, D41_EXPERTS, sms, state->row_invariant, stream) != LM_LAUNCH_OK ||
		(fused_bal_topk != 0u ? 0 : routed != 0u ? D41FusedRoutes(state, layer, step, rows, stream) != LM_LAUNCH_OK :
		LmTopkRouteLaunchC(rows, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, state->router_logits, D41_EXPERTS, state->route_expert,
			state->route_weight, layer->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS)) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->dump != 0 )
	{
		const size_t route_bytes = (size_t)routes * sizeof(uint32_t), weight_bytes = (size_t)routes * sizeof(float);
		if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(state->dump_routes, state->route_expert, route_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(state->dump_weights, state->route_weight, weight_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( fused_router_bal != 0u )
		;
	else if ( fused_bal != 0u )
	{
#if D41_HELD_EXPERTS + 1u <= 96u
		(void)D41TopkBalanceRouteLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, fused_bal_topk,
			D41Grid1(1u), stream, state->router_logits, layer->router_bias, D41_ROUTE_SCALE, step->route_fault, state->route_expert, state->route_weight,
			state->route_global, rows, state->base.tp_rank, copies, bal_row_inv, state->expert_owner + (uint64_t)index * D41_EXPERTS,
			state->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS, state->expert_group + (uint64_t)index * D41_EXPERTS,
			state->group_row_offset, state->route_packed_row, state->route_source_token,
			(uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_HELD_EXPERTS + 1u), (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N,
			state->tile_prefix_up, (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, state->tile_prefix_down, state->packed_weight);
#endif
	}
	else if ( balanced != 0u )
		(void)D41BalanceRouteLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, D41Grid1(1u), stream,
			state->route_expert, state->route_weight, state->route_global, rows, D41_TOPK, state->base.tp_rank, copies, bal_row_inv,
			state->expert_owner + (uint64_t)index * D41_EXPERTS, state->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS,
			state->expert_group + (uint64_t)index * D41_EXPERTS, state->group_row_offset, state->route_packed_row, state->route_source_token,
			(uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_HELD_EXPERTS + 1u), (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N,
			state->tile_prefix_up, (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, state->tile_prefix_down, state->packed_weight);
	else if ( routed == 0u )
	{
		(void)D41RouteLocalLaunchC(D41Grid1((routes + 255u) / 256u), stream, state->route_expert, state->route_weight, state->route_global, routes,
			state->expert_group + (uint64_t)index * D41_EXPERTS, D41_LOCAL_EXPERTS, D41_LOCAL_EXPERTS, D41_EXPERTS);
		if ( LmRouteBuildC(D41_LOCAL_EXPERTS + 1u, state->route_expert, rows, routes, D41_TOPK, state->group_row_offset,
			state->route_packed_row, state->route_source_token, 2u * D41_MOE_INTER, D41_HIDDEN, D41_GEMM_TILE_N, D41_GEMM_TILE_N, state->tile_prefix_up,
			state->tile_prefix_down, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LmPackedRouteWeightLaunch(state->route_packed_row, state->route_weight, state->packed_weight, routes, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t fast_r16_moe = D41_ROWS && state->dump == 0 && (rows <= 12u || state->row_invariant != 0u) ? 1u : 0u;
	const uint32_t split_mx = split != 0u && in_mx != 0u && D41MxReady(&state->mx, rows, split_width, state->row_invariant) != 0u ? 1u : 0u;
	const uint32_t sh_mx = shared_rows != 0u && D41MxReady(&state->mx, shared_rows, state->shared_width, state->row_invariant) != 0u ? 1u : 0u;
	D41Mx sh_in = { state->mx.codes + (uint64_t)shared_first * D41_HIDDEN, state->mx.scales + (uint64_t)shared_first * (D41_HIDDEN / D41_FP8_BLOCK), state->mx.grid };
	if ( (in_mx != 0u && mx_down != 0u ?
		D41MoeWholeSplitW13(state, layer, gate_up, balanced, groups, routes, fast_r16_moe, stream) :
		D41ExpertsSplit(layer->e_w13_cells, state->xq, gate_up, state, rows, routes, 0u, D41_HIDDEN, 2u * D41_MOE_INTER, groups, stream,
			balanced != 0u ? layer->e_w13_backup : (const uint8_t *)0, D41_LOCAL_EXPERTS)) != LM_LAUNCH_OK ||
		(split != 0u ? (split_mx != 0u ?
			D41LinearPairMxEx(&layer->sh_w1_split, &layer->sh_w3_split, &state->mx, state->shared_gate, state->shared_up, rows, D41_HIDDEN, split_width, split_width, sms, stream,
				(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
			D41LinearPair(&layer->sh_w1_split, &layer->sh_w3_split, state->xq, state->shared_gate, state->shared_up, rows, D41_HIDDEN,
			split_width, split_width, sms, state->row_invariant, (const D41Mx *)0, stream)) != LM_LAUNCH_OK :
		D41_ROWS ? shared_rows != 0u && (in_mx != 0u ?
			D41LinearPairMxEx(&layer->sh_w1, &layer->sh_w3, &sh_in, state->shared_gate, state->shared_up, shared_rows, D41_HIDDEN, state->shared_width, state->shared_width, sms, stream,
				(const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
			D41LinearPair(&layer->sh_w1, &layer->sh_w3, state->xq + (uint64_t)shared_first * D41_HIDDEN, state->shared_gate,
			state->shared_up, shared_rows, D41_HIDDEN, state->shared_width, state->shared_width, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK :
			D41SharedUp(state, layer, rows, sms, in_mx, stream) != LM_LAUNCH_OK) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExpertActLaunchC(D41Grid2(D41Blocks(D41_MOE_INTER / 8u), routes < D41_ACT_BLOCKS ? routes : D41_ACT_BLOCKS), stream, gate_up, state->packed_weight, state->group_row_offset, groups, codes, mx_down != 0u ? (uint16_t *)0 : state->expert_act, routes, D41_MOE_INTER, D41_SWIGLU_LIMIT);
	if ( split_mx != 0u )
		(void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(split_width / 8u), rows), stream, state->shared_gate, state->shared_up, state->mx.codes, state->mx.scales, split_width, D41_SWIGLU_LIMIT);
	else if ( split != 0u )
		(void)D41SwigluQdqRowsLaunchC(D41Grid2(D41Blocks(split_width / 8u), rows), stream, state->shared_gate, state->shared_up, state->shared_act, split_width, D41_SWIGLU_LIMIT);
	else if ( shared_rows != 0u && sh_mx != 0u )
		(void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(state->shared_width / 8u), shared_rows), stream, state->shared_gate, state->shared_up, state->mx.codes, state->mx.scales, state->shared_width, D41_SWIGLU_LIMIT);
	else if ( shared_rows != 0u )
		(void)D41SwigluRowsLaunchC(D41Grid2(D41Blocks(state->shared_width), shared_rows), stream, state->shared_gate, state->shared_up, state->shared_act, state->shared_width, D41_SWIGLU_LIMIT);
	status = D41Launched();
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( split != 0u )
	{
		if ( (split_mx != 0u ? D41LinearMxF32(&layer->sh_w2_split, &state->mx, (float *)state->shared_out, rows, split_width, D41_HIDDEN, stream, state->row_invariant) :
			D41LinearF32(&layer->sh_w2_split, state->shared_act, (float *)state->shared_out, rows, split_width, D41_HIDDEN, state->row_invariant,
			stream)) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( (shared_rows != 0u && (sh_mx != 0u ?
		D41LinearMxEx(&layer->sh_w2, &state->mx, state->shared_out + (uint64_t)shared_first * D41_HIDDEN, shared_rows, state->shared_width, D41_HIDDEN, sms, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) :
		D41QdqLinear(&layer->sh_w2, state->shared_act, state->shared_out + (uint64_t)shared_first * D41_HIDDEN, shared_rows,
		state->shared_width, D41_HIDDEN, sms, state->row_invariant, &state->mx, stream)) != LM_LAUNCH_OK) ||
		(mx_down != 0u ?
		D41MoeWholeSplitW2(state, layer, codes, balanced, groups, routes, in_mx != 0u ? fast_r16_moe : 0u, stream) :
		D41ExpertsSplit(layer->e_w2_cells, state->expert_act, state->expert_slice, state, rows, routes, 1u, D41_MOE_INTER, D41_HIDDEN, groups, stream,
			balanced != 0u ? layer->e_w2_backup : (const uint8_t *)0, D41_LOCAL_EXPERTS)) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( split != 0u )
	{
		if ( D41_TP >= 8u && state->dump == 0 )
		{
			(void)D41MoeFinalizeF32ToBf16LaunchC(D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), stream, state->expert_slice, state->route_packed_row, state->route_expert, (const float *)state->shared_out, state->moe_final, D41_TOPK, groups, D41_HIDDEN);
			status = D41Launched();
			if ( status != SPARK_STATUS_OK )
				return status;
			return D41HcRoundEx(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, state->moe_final, state->partial, 1u, 0u);
		}
		float *partial = (float *)state->moe_final;
		(void)D41MoeFinalizeF32LaunchC(D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), stream, state->expert_slice, state->route_packed_row, state->route_expert, (const float *)state->shared_out, partial, D41_TOPK, groups, D41_HIDDEN);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 2u * rows, D41_HIDDEN, partial, state->moe_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( state->dump == 0 )
		{
			state->post_mode = 2u;
			return SPARK_STATUS_OK;
		}
		(void)D41SumSourcesF32LaunchC(D41Grid1(D41Blocks((uint64_t)rows * D41_HIDDEN / 8u)), stream, (const float *)state->moe_gathered, state->partial, (uint64_t)rows * D41_HIDDEN, D41_TP);
		return D41Launched();
	}
	if ( LmMoeLocalFinalizeLaunch(state->expert_slice, state->route_packed_row, state->route_expert, state->shared_out, state->moe_final, rows, D41_TOPK, groups, D41_HIDDEN, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = D41Launched();
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->own_rows != 0u )
	{
		if ( state->own_pad != 0u )
		{
			const uint64_t pad_bytes = (uint64_t)state->own_pad * D41_HIDDEN * sizeof(uint16_t);
			(void)SparkGpuMemsetAsync(state->moe_final + (uint64_t)rows * D41_HIDDEN, 0, pad_bytes, stream);
		}
		return CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16, state->own_rows * D41_TP, 0u,
			state->moe_final, state->own_out);
	}
	if ( rows > D41_OWN_ROWS_MIN || (D41_TP >= 8u && rows > D41_VERIFY_INVARIANT_SEQS) )
		return D41HcRoundEx(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, state->moe_final, state->partial, 1u, 0u);
	status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, D41_HIDDEN, state->moe_final, state->moe_gathered);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->dump == 0 )
	{
		state->post_mode = 3u;
		return SPARK_STATUS_OK;
	}
	(void)D41SumGatheredLaunchC(D41Grid1(D41Blocks((uint64_t)rows * D41_HIDDEN / 8u)), stream, state->moe_gathered, state->partial, (uint64_t)rows * D41_HIDDEN, D41_TP);
	return D41Launched();
}

static SparkStatus D41Moe(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows, sms = step->multiprocessors, routes = rows * D41_TOPK;
	const uint64_t stride = (uint64_t)rows * D41_MOE_ROW_ELEMENTS, shared_offset = (uint64_t)routes * D41_MOE_ROUTE_ELEMENTS;
	const uint64_t route_base = (uint64_t)rows * D41_MOE_SHARED_ELEMENTS;
	SparkStatus status;
	if ( state->moe_whole != 0u )
		return D41MoeWhole(state, layer, step, stream);
#if D41_TP == 4u && D41_MOE_CODES != 0u && D41_SHARED_ROUTED != 0u
	const uint32_t fast_tp4_w13 = state->dump == 0 && (2u * D41_EXPERT_SLICE) % 128u == 0u && D41_HIDDEN % 128u == 0u &&
		(rows <= 12u || state->row_invariant != 0u) ? 1u : 0u;
	const uint32_t fast_tp4_w2 = state->dump == 0 && D41_HIDDEN_SLICE % 128u == 0u && D41_MOE_INTER % 128u == 0u &&
		(rows <= 12u || state->row_invariant != 0u) ? 1u : 0u;
#else
	const uint32_t fast_tp4_w13 = 0u;
	const uint32_t fast_tp4_w2 = 0u;
#endif
	const uint32_t need_active = fast_tp4_w13 != 0u || fast_tp4_w2 != 0u ? 1u : 0u;
	const uint32_t fused_tp4_route = state->own_rows == 0u && state->dump == 0 && rows <= 16u && D41_EXPERTS <= 512u ? 1u : 0u;
	const uint32_t fused_tp4_router = fused_tp4_route != 0u && rows <= 8u &&
		(((uintptr_t)layer->router | (uintptr_t)state->x) & 15u) == 0u ? 1u : 0u;
	if ( fused_tp4_router != 0u )
	{
		if ( D41LaunchFusedRouterPacked(state, layer, step, rows, need_active != 0u ? state->tile_prefix_up : (uint32_t *)0, stream) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( state->own_rows == 0u &&
		D41Project(layer->router, state->x, 0, state->router_logits, rows, D41_HIDDEN, D41_EXPERTS, sms, state->row_invariant, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( fused_tp4_router != 0u )
		;
	else if ( fused_tp4_route != 0u )
	{
		(void)D41TopkRoutePackedLaunchC(D41Grid1(1u), stream, state->router_logits, layer->router_bias,
			D41_ROUTE_SCALE, step->route_fault, state->route_expert, state->route_weight, state->group_row_offset, state->route_packed_row,
			state->route_source_token, (uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_EXPERTS),
			(2u * D41_EXPERT_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, state->tile_prefix_up,
			(D41_HIDDEN_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, state->tile_prefix_down, state->packed_weight, rows, (const uint32_t *)0,
			need_active != 0u ? state->tile_prefix_up : (uint32_t *)0);
		if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		if ( state->own_rows == 0u &&
			LmTopkRouteLaunchC(rows, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, state->router_logits, D41_EXPERTS, state->route_expert,
				state->route_weight, layer->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( state->dump != 0 )
		{
			const size_t route_bytes = (size_t)routes * sizeof(uint32_t), weight_bytes = (size_t)routes * sizeof(float);
			if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpy(state->dump_routes, state->route_expert, route_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpy(state->dump_weights, state->route_weight, weight_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		if ( LmRouteBuildC(D41_EXPERTS, state->route_expert, rows, routes, D41_TOPK, state->group_row_offset, state->route_packed_row,
			state->route_source_token, 2u * D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_GEMM_TILE_N, D41_GEMM_TILE_N, state->tile_prefix_up, state->tile_prefix_down,
			stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( LmPackedRouteWeightLaunch(state->route_packed_row, state->route_weight, state->packed_weight, routes, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint32_t in_mx = state->mx_valid, mx_up = in_mx != 0u && state->dump == 0 && rows > D41_SKINNY_EXPERT_ROWS ? 1u : 0u;
	state->mx_valid = 0u;
	if ( need_active != 0u && fused_tp4_route == 0u )
		(void)D41CompactActiveExpertsLaunchC(D41_EXPERTS, D41Grid1(1u), stream, state->group_row_offset, state->tile_prefix_up, D41_EXPERTS);
	if ( fast_tp4_w13 != 0u && mx_up != 0u )
	{
#if D41_TP == 4u && D41_MOE_CODES != 0u && D41_SHARED_ROUTED != 0u
		const uint32_t max_active = routes < D41_EXPERTS ? routes : D41_EXPERTS;
		if ( D41CellMxW13DirectLaunchC(3u, D41_EXPERTS, D41_HIDDEN, 2u * D41_EXPERT_SLICE,
			D41Grid1(max_active * ((2u * D41_EXPERT_SLICE) / 128u)), stream, layer->e_w13_cells, state->mx.codes, state->mx.scales,
			state->expert_gate_up, state->group_row_offset, state->route_source_token, state->tile_prefix_up, routes) != SPARK_GPU_SUCCESS ||
			D41SharedUp(state, layer, rows, sms, in_mx, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
#endif
	}
	else if ( (mx_up != 0u ?
		D41CellMxExperts(layer->e_w13_cells, state->mx.codes, state->mx.scales, state->expert_gate_up, state->group_row_offset,
			state->route_source_token, D41_EXPERTS, routes, 0u, D41_HIDDEN, 2u * D41_EXPERT_SLICE, stream) :
		D41ExpertsSplit(layer->e_w13_cells, state->xq, state->expert_gate_up, state, rows, routes, 0u, D41_HIDDEN, 2u * D41_EXPERT_SLICE, D41_EXPERTS, stream, 0, 0u)) !=
		LM_LAUNCH_OK ||
		D41SharedUp(state, layer, rows, sms, in_mx, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( D41_SHARED_ROUTED != 0u )
		(void)D41SharedSendLaunchC(D41Grid2(D41Blocks(state->shared_width / 8u), rows), stream, state->shared_gate, state->shared_up, state->moe_send, rows, state->shared_width, D41_TP, stride, D41_SWIGLU_LIMIT);
	else if ( D41MxReady(&state->mx, rows, state->shared_width, state->row_invariant) != 0u )
	{
		(void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(state->shared_width / 8u), rows), stream, state->shared_gate, state->shared_up, state->mx.codes, state->mx.scales, state->shared_width, D41_SWIGLU_LIMIT);
		if ( D41LinearMxEx(&layer->sh_w2, &state->mx, state->shared_out, rows, state->shared_width, D41_HIDDEN, sms, stream,
			0u, 0u, (const uint32_t *)0, (const uint32_t *)0, (const uint32_t *)0, 0u, state->row_invariant) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		(void)D41SwigluRowsLaunchC(D41Grid2(D41Blocks(state->shared_width), rows), stream, state->shared_gate, state->shared_up, state->shared_act, state->shared_width, D41_SWIGLU_LIMIT);
		if ( D41QdqLinear(&layer->sh_w2, state->shared_act, state->shared_out, rows, state->shared_width, D41_HIDDEN, sms, state->row_invariant, &state->mx,
			stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( D41_SHARED_ROUTED != 0u || routes >= 48u )
		(void)D41MoeSendVecLaunchC(D41ItemGridC(D41Blocks((D41_SHARED_ROUTED != 0u ? D41_EXPERT_SLICE : D41_HIDDEN) / 8u), routes + (D41_SHARED_ROUTED != 0u ? 0u : rows)), stream, state->expert_gate_up, state->packed_weight, state->shared_out, state->moe_send + route_base, routes, D41_SHARED_ROUTED != 0u ? 0u : rows, D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_TP, stride, D41_SWIGLU_LIMIT, D41_MOE_ROUTE_ELEMENTS, D41_MOE_CODES);
	else
		(void)D41MoeSendLaunchC(D41ItemGridC(D41Blocks(D41_SHARED_ROUTED != 0u ? D41_EXPERT_SLICE : D41_HIDDEN), routes + (D41_SHARED_ROUTED != 0u ? 0u : rows)), stream, state->expert_gate_up, state->packed_weight, state->shared_out, state->moe_send + route_base, routes, D41_SHARED_ROUTED != 0u ? 0u : rows, D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_TP, stride, D41_SWIGLU_LIMIT, D41_MOE_ROUTE_ELEMENTS, D41_MOE_CODES);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, rows, D41_MOE_ROW_ELEMENTS, state->moe_send,
			state->moe_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint32_t mx_down = state->dump == 0 && rows > D41_SKINNY_EXPERT_ROWS ? 1u : 0u;
	const uint8_t *down_codes = (const uint8_t *)state->expert_act;
	if ( fast_tp4_w2 != 0u )
	{
#if D41_TP == 4u && D41_MOE_CODES != 0u && D41_SHARED_ROUTED != 0u
		const uint32_t max_active = routes < D41_EXPERTS ? routes : D41_EXPERTS;
		if ( D41CellMxW2DirectLaunchC(3u, D41_EXPERTS, D41_EXPERT_SLICE, D41_MOE_INTER, D41_HIDDEN_SLICE,
			D41Grid1(max_active * (D41_HIDDEN_SLICE / 128u)), stream, layer->e_w2_cells, state->moe_received + route_base,
			state->expert_slice, state->group_row_offset, state->tile_prefix_up, routes, stride) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
#endif
	}
	else
	{
		if ( mx_down != 0u && D41_MOE_CODES != 0u )
			(void)D41ActAssembleCodesLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 16u + D41_MOE_INTER / (2u * D41_FP8_BLOCK)), routes), stream, state->moe_received + route_base, (uint8_t *)state->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes);
		else if ( mx_down != 0u )
			(void)D41ActAssembleMxLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 8u), routes), stream, state->moe_received + route_base, (uint8_t *)state->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes);
		else if ( routes >= 48u )
			(void)D41ActAssembleQdqVecLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 8u), routes), stream, state->moe_received + route_base, state->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes, D41_MOE_CODES);
		else
			(void)D41ActAssembleQdqLaunchC(D41ItemGridC(D41_MOE_INTER / D41_THREADS, routes), stream, state->moe_received + route_base, state->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes, D41_MOE_CODES);
		if ( (mx_down != 0u ?
			D41CellMxExperts(layer->e_w2_cells, down_codes, down_codes + (uint64_t)routes * D41_MOE_INTER, state->expert_slice, state->group_row_offset,
				(const uint32_t *)0, D41_EXPERTS, routes, 1u, D41_MOE_INTER, D41_HIDDEN_SLICE, stream) :
			D41ExpertsSplit(layer->e_w2_cells, state->expert_act, state->expert_slice, state, rows, routes, 1u, D41_MOE_INTER, D41_HIDDEN_SLICE, D41_EXPERTS, stream, 0, 0u)) !=
			LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( D41_SHARED_ROUTED != 0u )
	{
		status = D41SharedPartials(state, layer, rows, stride, sms, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	(void)D41FinalizeSliceLaunchC(D41Grid2(D41Blocks(D41_HIDDEN_SLICE / 8u), rows), stream, state->expert_slice, state->moe_received, state->route_expert, state->route_packed_row, state->moe_final, D41_TOPK, D41_LOCAL_EXPERTS, D41_TP, D41_HIDDEN_SLICE, stride, shared_offset, D41_SHARED_ROUTED != 0u ? state->shared_out : (const uint16_t *)0);
	status = D41Launched();
	if ( state->dump != 0 && step->rows < 64u && status == SPARK_STATUS_OK )
	{
		status = D41DumpRows(state, 99u, 8u, state->expert_gate_up, routes, 2u * D41_EXPERT_SLICE, stream);
		if ( status == SPARK_STATUS_OK )
			status = D41DumpRows(state, 99u, 10u, state->expert_act, routes, D41_MOE_INTER, stream);
		if ( status == SPARK_STATUS_OK )
			status = D41DumpRows(state, 99u, 6u, state->expert_slice, routes, D41_HIDDEN_SLICE, stream);
		if ( status == SPARK_STATUS_OK )
			status = D41DumpRows(state, 99u, 11u, (const uint16_t *)state->route_packed_row, 1u, 2u * routes, stream);
		if ( status == SPARK_STATUS_OK )
			status = D41DumpRows(state, 99u, 12u, (const uint16_t *)state->route_expert, 1u, 2u * routes, stream);
		if ( status == SPARK_STATUS_OK )
			status = D41DumpRows(state, 99u, 13u, (const uint16_t *)state->packed_weight, 1u, 2u * routes, stream);
	}
	if ( status == SPARK_STATUS_OK && state->own_rows != 0u )
	{
		if ( state->own_pad != 0u )
		{
			const uint64_t pad_bytes = (uint64_t)state->own_pad * D41_HIDDEN_SLICE * sizeof(uint16_t);
			(void)SparkGpuMemsetAsync(state->moe_final + (uint64_t)rows * D41_HIDDEN_SLICE, 0, pad_bytes, stream);
		}
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, state->own_rows, D41_HIDDEN_SLICE, state->moe_final,
			state->moe_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( state->dump == 0 )
		{
			state->post_mode = 1u;
			return SPARK_STATUS_OK;
		}
		(void)NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_HIDDEN / 8u), state->own_rows, 1u, 0u, 1u, stream, state->moe_gathered,
			state->own_out, state->own_rows, D41_HIDDEN_SLICE, D41_TP, 0u);
		return D41Launched();
	}
	if ( status == SPARK_STATUS_OK )
		status = D41HcRoundEx(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, D41_HIDDEN_SLICE, state->moe_final,
			rows == 1u ? state->partial : state->moe_gathered, 1u, state->dump == 0 && rows > 1u ? 1u : 0u);
	if ( status != SPARK_STATUS_OK || rows == 1u || state->post_mode == 1u || state->post_mode == 4u )
		return status;
	(void)NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_HIDDEN / 8u), rows, 1u, 0u, 1u, stream, state->moe_gathered, state->partial, rows,
		D41_HIDDEN_SLICE, D41_TP, 0u);
	return D41Launched();
}

static SparkStatus D41FfnGather(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, uint32_t pre_coded, SparkGpuStream stream)
{
	const uint32_t own = state->own_rows, rows = step->rows, first = state->own_first;
	const uint32_t routed = first + own <= rows ? own : rows > first ? rows - first : 0u;
	const uint32_t to_mx = state->dump == 0 && state->row_invariant == 0u && rows > D41_SKINNY_EXPERT_ROWS &&
		D41MxReady(&state->mx, rows, D41_HIDDEN, state->row_invariant) != 0u ? 1u : 0u;
	uint8_t *block = (uint8_t *)state->moe_send;
	SparkStatus status;
	if ( routed != 0u &&
		(D41Project(layer->router, state->own_x, 0, state->router_logits, routed, D41_HIDDEN, D41_EXPERTS, step->multiprocessors, state->row_invariant,
		stream) != LM_LAUNCH_OK ||
		LmTopkRouteLaunchC(routed, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, state->router_logits, D41_EXPERTS,
			state->route_expert + (uint64_t)first * D41_TOPK, state->route_weight + (uint64_t)first * D41_TOPK, layer->router_bias, 0, D41_ROUTE_SCALE,
			step->route_fault, stream) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( pre_coded == 0u && D41MxQuantize(state->own_x, block, block + (uint64_t)own * D41_HIDDEN, (uint64_t)own * D41_HIDDEN, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routed != 0u )
		(void)D41FfnPackLaunchC(D41Grid1((routed * D41_TOPK + D41_THREADS - 1u) / D41_THREADS), stream, state->route_expert + (uint64_t)first * D41_TOPK, state->route_weight + (uint64_t)first * D41_TOPK, block, own, routed, D41_HIDDEN, D41_TOPK);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_FFN_GATHER_ELEMENTS, state->moe_send,
			state->moe_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41FfnUnpackLaunchC(D41Grid2(D41Blocks(to_mx != 0u ? D41_HIDDEN / 16u : D41_HIDDEN / 8u), rows), stream, (const uint8_t *)state->moe_received, to_mx != 0u ? (uint16_t *)0 : state->xq, to_mx != 0u ? state->mx.codes : (uint8_t *)0, to_mx != 0u ? state->mx.scales : (uint8_t *)0, state->route_expert, state->route_weight, own, D41_HIDDEN, D41_TOPK, (uint64_t)own * D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t));
	state->mx_valid = to_mx;
	return D41Launched();
}

static SparkStatus D41FillBackupPass(D41ModelState *state, const D41Layer *layer, uint32_t copy, uint32_t first_slot, uint32_t end_slot,
	SparkGpuStream stream)
{
	const uint32_t index = (uint32_t)(layer - state->layers), me = state->base.tp_rank;
	const uint64_t g13 = state->backup_group13, g2 = state->backup_group2, row_bytes = (uint64_t)D41_HIDDEN * sizeof(uint16_t);
	const uint32_t expert_rows = (uint32_t)((g13 + g2 + row_bytes - 1u) / row_bytes), peer_rows = D41_BACKUP_PAIR * expert_rows;
	const uint64_t expert_bytes = (uint64_t)expert_rows * row_bytes, peer_bytes = (uint64_t)peer_rows * row_bytes;
	const uint8_t *owner = state->owner_host + (uint64_t)index * D41_EXPERTS;
	const uint8_t *backup = state->backup_host + ((uint64_t)index * D41_BACKUP_COPIES + copy) * D41_EXPERTS;
	const uint8_t *group = state->group_host + (uint64_t)index * D41_EXPERTS;
	const uint16_t *at = state->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
	const uint32_t low = D41_LOCAL_EXPERTS + copy * D41_LOCAL_EXPERTS, high = low + D41_LOCAL_EXPERTS;
	uint8_t *send = (uint8_t *)state->moe_send, *received = (uint8_t *)state->moe_received;
	uint32_t sent[D41_TP] = {0}, got[D41_TP] = {0};
	SparkStatus status;
	if ( (uint64_t)D41_TP * peer_bytes > (uint64_t)D41_TP * state->base.max_rows * D41_MOE_ROW_ELEMENTS * sizeof(uint16_t) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t slot = first_slot; slot < end_slot; ++slot )
	{
		const uint32_t expert = at[me * D41_LOCAL_EXPERTS + slot], target = backup[expert];
		uint8_t *record = send + target * peer_bytes + (uint64_t)sent[target] * expert_bytes;
		if ( target >= D41_TP || ++sent[target] > D41_BACKUP_PAIR ||
			SparkGpuMemcpyAsync(record, layer->e_w13_cells + slot * g13, g13, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(record + g13, layer->e_w2_cells + slot * g2, g2, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, peer_rows, D41_HIDDEN, state->moe_send, state->moe_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( uint32_t home = 0u; home < D41_TP; ++home )
		for ( uint32_t slot = first_slot; slot < end_slot; ++slot )
		{
			const uint32_t expert = at[home * D41_LOCAL_EXPERTS + slot];
			if ( owner[expert] != home || backup[expert] != me )
				continue;
			const uint8_t *record = received + home * peer_bytes + (uint64_t)got[home]++ * expert_bytes;
			const uint64_t place = (uint64_t)group[expert] - D41_LOCAL_EXPERTS;
			if ( group[expert] < low || group[expert] >= high ||
				SparkGpuMemcpyAsync((uint8_t *)layer->e_w13_backup + place * g13, record, g13, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync((uint8_t *)layer->e_w2_backup + place * g2, record + g13, g2, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	return D41Launched();
}

static SparkStatus D41FillBackups(D41ModelState *state, const D41Layer *layer, SparkGpuStream stream)
{
	const uint32_t index = (uint32_t)(layer - state->layers), copies = D41BackupCopies(index);
	for ( uint32_t copy = 0u; copy < copies; ++copy )
		for ( uint32_t first = 0u; first < D41_LOCAL_EXPERTS; first += D41_BACKUP_PASS )
		{
			const SparkStatus status = D41FillBackupPass(state, layer, copy, first, first + D41_BACKUP_PASS < D41_LOCAL_EXPERTS ? first + D41_BACKUP_PASS :
				D41_LOCAL_EXPERTS, stream);
			if ( status != SPARK_STATUS_OK )
				return status;
		}
	state->backup_filled |= 1ull << index;
	return SPARK_STATUS_OK;
}

static SparkStatus D41FfnExchange(D41ModelState *state, const D41Layer *layer, const SparkStageRunnerStep *step, uint32_t pre_coded, SparkGpuStream stream)
{
	const uint32_t own = state->own_rows, rows = step->rows, first = state->own_first, sms = step->multiprocessors;
	const uint32_t routed = first + own <= rows ? own : rows > first ? rows - first : 0u, shuffle = (own + D41_TP - 1u) / D41_TP;
	const uint32_t index = (uint32_t)(layer - state->layers), max_cap = state->base.max_rows / D41_TP;
	const uint32_t held = D41HasBackupLayer(index) != 0u && state->backup_cells != 0 && shuffle <= UINT8_MAX ? 1u : 0u;
	const uint64_t record_bytes = (uint64_t)D41_FFN_GATHER_ELEMENTS * sizeof(uint16_t);
	const uint64_t counts_bytes = held != 0u ? sizeof(D41Counts) : offsetof(D41Counts, routes);
	const uint64_t totals_bytes = held != 0u ? sizeof(D41Totals) : offsetof(D41Totals, routes);
	const uint8_t *owner = state->expert_owner + (uint64_t)index * D41_EXPERTS;
	uint8_t *codes = (uint8_t *)state->attn_merged, *scales = codes + (uint64_t)own * D41_HIDDEN;
	uint8_t *moe_codes = codes, *moe_scales = codes + (uint64_t)D41_TP * shuffle * D41_HIDDEN;
	uint32_t pair[D41_TP * D41_TP], direct_pair[D41_TP * D41_TP], capacity = 0u, direct_cap = 0u, shuffle_cap = 0u, offload = 0u, direct_offload = 0u;
	uint16_t direct_quota[D41_BACKUP_COPIES * D41_TP * D41_EXPERTS];
	D41Mx side = state->mx;
	SparkStatus status = held != 0u && ((state->backup_filled >> index) & 1u) == 0u ? D41FillBackups(state, layer, stream) : SPARK_STATUS_OK;
	side.grid = UINT32_MAX;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( routed != 0u &&
		(D41Project(layer->router, state->own_x, 0, state->router_logits, routed, D41_HIDDEN, D41_EXPERTS, sms, state->row_invariant, stream) != LM_LAUNCH_OK ||
		LmTopkRouteLaunchC(routed, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, state->router_logits, D41_EXPERTS, state->route_expert,
			state->route_weight, layer->router_bias, 0, D41_ROUTE_SCALE, step->route_fault, stream) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (pre_coded == 0u && D41MxQuantize(state->own_x, codes, scales, (uint64_t)own * D41_HIDDEN, stream) != LM_LAUNCH_OK) ||
		SparkGpuEventRecord(state->shared_fork, stream) != SPARK_GPU_SUCCESS || SparkGpuStreamWaitEvent(state->shared_stream, state->shared_fork, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( routed != 0u &&
		(D41LinearPair(&layer->sh_w1, &layer->sh_w3, state->own_x, state->shared_gate, state->shared_up, routed, D41_HIDDEN, state->shared_width,
			state->shared_width, sms, state->row_invariant, &side, state->shared_stream) != LM_LAUNCH_OK) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t sh_mx = routed != 0u && D41MxReady(&side, routed, state->shared_width, state->row_invariant) != 0u ? 1u : 0u;
	if ( routed != 0u && sh_mx != 0u )
		(void)D41SwigluMxLaunchC(D41Grid2(D41Blocks(state->shared_width / 8u), routed), state->shared_stream, state->shared_gate, state->shared_up, side.codes, side.scales, state->shared_width, D41_SWIGLU_LIMIT);
	else if ( routed != 0u )
		(void)D41SwigluRowsLaunchC(D41Grid2(D41Blocks(state->shared_width), routed), state->shared_stream, state->shared_gate, state->shared_up, state->shared_act, state->shared_width, D41_SWIGLU_LIMIT);
	if ( (routed != 0u && (sh_mx != 0u ? D41LinearMx(&layer->sh_w2, &side, state->shared_out, routed, state->shared_width, D41_HIDDEN, sms, state->shared_stream) :
		D41QdqLinear(&layer->sh_w2, state->shared_act, state->shared_out, routed, state->shared_width, D41_HIDDEN, sms,
		state->row_invariant, &side, state->shared_stream)) != LM_LAUNCH_OK) || SparkGpuEventRecord(state->shared_join, state->shared_stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41ExchangeCountsLaunchC(D41_TP, D41Grid1(1u), stream, state->route_expert, routed, first, D41_TOPK, owner, held, state->exchange_count);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)(counts_bytes / sizeof(uint16_t)),
			state->exchange_count, state->exchange_counts);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41ExchangeTotalsLaunchC(D41_TP, D41Grid1(held != 0u ? 7u : 1u), stream, (const uint8_t *)state->exchange_counts, counts_bytes, held, state->exchange_totals);
	if ( D41Launched() != SPARK_STATUS_OK ||
		SparkGpuMemcpyAsync(state->exchange_totals_host, state->exchange_totals, totals_bytes,
			SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS || SparkGpuEventRecord(state->counts_ready, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuEventSynchronize(state->counts_ready) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( held != 0u )
	{
		const uint8_t *owner_h = state->owner_host + (uint64_t)index * D41_EXPERTS;
		const uint8_t *backup_h = state->backup_host + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS;
		const uint16_t *at_h = state->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
		offload = D41BackupPlanForC(D41_TP, D41_EXPERTS, D41_LOCAL_EXPERTS, D41_BACKUP_COPIES, state->exchange_totals_host->pair,
			state->exchange_totals_host->routes, state->exchange_totals_host->sole, owner_h, backup_h, at_h, D41_TP * shuffle, state->exchange_quota_host, pair);
		direct_offload = D41BackupPlanForC(D41_TP, D41_EXPERTS, D41_LOCAL_EXPERTS, D41_BACKUP_COPIES, state->exchange_totals_host->direct_pair,
			state->exchange_totals_host->routes, state->exchange_totals_host->direct_sole, owner_h, backup_h, at_h, max_cap, direct_quota, direct_pair);
	}
	else
	{
		memcpy(pair, state->exchange_totals_host->pair, sizeof(pair));
		memcpy(direct_pair, state->exchange_totals_host->direct_pair, sizeof(direct_pair));
	}
	for ( uint32_t i = 0u; i < D41_TP * D41_TP; ++i )
	{
		shuffle_cap = pair[i] > shuffle_cap ? pair[i] : shuffle_cap;
		direct_cap = direct_pair[i] > direct_cap ? direct_pair[i] : direct_cap;
	}
	shuffle_cap = shuffle_cap != 0u ? (shuffle_cap + 7u) / 8u * 8u : 8u;
	direct_cap = direct_cap != 0u ? (direct_cap + 7u) / 8u * 8u : 8u;
	const uint32_t direct = direct_cap <= shuffle_cap + shuffle && direct_cap <= max_cap ? 1u : 0u;
	state->exchange_direct = direct;
	if ( direct != 0u )
	{
		memcpy(pair, direct_pair, sizeof(pair));
		if ( direct_offload != 0u )
			memcpy(state->exchange_quota_host, direct_quota, sizeof(direct_quota));
		offload = direct_offload;
		capacity = direct_cap;
	}
	else
		capacity = shuffle_cap;
	if ( capacity > (direct != 0u ? max_cap : D41_TP * shuffle) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	state->shuffle_rows = shuffle;
	state->shuffle_received.first[0] = 0u;
	state->exchange_received.first[0] = 0u;
	for ( uint32_t source = 0u; source < D41_TP; ++source )
	{
		state->shuffle_received.first[source + 1u] = state->shuffle_received.first[source] + D41ShuffleCount(source, state->base.tp_rank, rows, own, D41_TP);
		state->exchange_received.first[source + 1u] = state->exchange_received.first[source] + pair[source * D41_TP + state->base.tp_rank];
	}
	state->exchange_rows = capacity;
	state->moe_rows = direct != 0u ? routed : state->shuffle_received.first[D41_TP];
	state->exchange_live = state->exchange_received.first[D41_TP];
	if ( direct == 0u )
	{
		if ( routed != 0u )
			(void)D41ShufflePackLaunchC(D41Grid1(routed), stream, codes, scales, state->route_expert, state->route_weight, first, D41_TP, shuffle, D41_HIDDEN, D41_TOPK, record_bytes, (uint8_t *)state->moe_send);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, shuffle, D41_FFN_GATHER_ELEMENTS, state->moe_send,
				state->moe_received);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( state->moe_rows != 0u )
			(void)D41ShuffleUnpackLaunchC(D41_TP, D41Grid2(2u, state->moe_rows), stream, (const uint8_t *)state->moe_received, state->shuffle_received.first, shuffle, D41_HIDDEN, D41_TOPK, record_bytes, moe_codes, moe_scales, state->route_expert, state->route_weight);
	}
	if ( offload != 0u )
	{
		const size_t quota_row = D41_EXPERTS * sizeof(uint16_t);
		const size_t quota_pitch = (size_t)D41_TP * quota_row;
		if ( SparkGpuMemcpy2DAsync(state->exchange_quota, quota_row,
			state->exchange_quota_host + (uint64_t)state->base.tp_rank * D41_EXPERTS, quota_pitch, quota_row,
			D41_BACKUP_COPIES, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)D41ExchangeSlotsLaunchC(D41_TP, D41_BACKUP_COPIES, D41Grid1(1u), stream, state->route_expert, state->moe_rows,
		owner, state->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS, offload != 0u ? state->exchange_quota : (const uint16_t *)0, capacity,
		state->exchange_slot, state->exchange_slot_count);
	if ( state->moe_rows != 0u )
		(void)D41ExchangePackLaunchC(D41Grid2(state->moe_rows, D41_TP), stream, direct != 0u ? codes : moe_codes, direct != 0u ? scales : moe_scales, state->route_expert, state->route_weight, state->exchange_slot, owner, D41_TP, capacity, D41_HIDDEN, D41_TOPK, D41_EXPERTS, record_bytes, (uint8_t *)state->moe_send);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, capacity, D41_FFN_GATHER_ELEMENTS, state->moe_send,
			state->moe_received);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->exchange_live != 0u )
		(void)D41ExchangeUnpackLaunchC(D41_TP, D41Grid2(1u, state->exchange_live), stream, (const uint8_t *)state->moe_received, state->exchange_received.first, capacity, D41_HIDDEN, D41_TOPK, record_bytes, (uint8_t *)0, (uint8_t *)0, state->route_expert, state->route_weight);
	return D41Launched();
}

static SparkStatus D41DumpRows(D41ModelState *state, uint32_t layer, uint32_t kind, const uint16_t *rows_bf16, uint32_t rows,
	uint32_t width, SparkGpuStream stream)
{
	const uint32_t header[5] = { 0x58344c44u, layer, rows, kind, width };
	const size_t copy_bytes = (size_t)rows * width * sizeof(uint16_t);
	if ( state->dump == 0 )
		return SPARK_STATUS_OK;
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->dump_streams, rows_bf16, copy_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	fwrite(header, sizeof(header), 1u, state->dump);
	fwrite(state->dump_streams, sizeof(uint16_t), (size_t)rows * width, state->dump);
	fflush(state->dump);
	return SPARK_STATUS_OK;
}

static SparkStatus D41DumpStep(D41ModelState *state, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t header[3] = { 0x53344c44u, step->rows, step->sequences };
	const uint64_t words = 3u * (uint64_t)step->rows + step->sequences + 1u + step->sequences;
	const size_t row_bytes = (size_t)step->rows * sizeof(uint32_t);
	const size_t begin_bytes = (size_t)(step->sequences + 1u) * sizeof(uint32_t);
	const size_t seq_bytes = (size_t)step->sequences * sizeof(uint32_t);
	uint32_t *host = (uint32_t *)malloc((size_t)words * sizeof(uint32_t));
	uint32_t *cursor = host;
	SparkGpuError error = host == 0 ? SPARK_GPU_ERROR_MEMORY_ALLOCATION : SparkGpuStreamSynchronize(stream);
	if ( error == SPARK_GPU_SUCCESS )
		error = SparkGpuMemcpy(cursor, step->positions, row_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cursor += step->rows;
	if ( error == SPARK_GPU_SUCCESS )
		error = SparkGpuMemcpy(cursor, step->sequence_of_row, row_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cursor += step->rows;
	if ( error == SPARK_GPU_SUCCESS )
		error = SparkGpuMemcpy(cursor, step->sequence_row_indices, row_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cursor += step->rows;
	if ( error == SPARK_GPU_SUCCESS )
		error = SparkGpuMemcpy(cursor, step->sequence_row_begin, begin_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST);
	cursor += step->sequences + 1u;
	if ( error == SPARK_GPU_SUCCESS )
		error = SparkGpuMemcpy(cursor, step->recurrent_index, seq_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST);
	if ( error == SPARK_GPU_SUCCESS )
	{
		fwrite(header, sizeof(header), 1u, state->dump);
		fwrite(host, sizeof(uint32_t), (size_t)words, state->dump);
		fflush(state->dump);
	}
	free(host);
	return error == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static uint32_t D41PlanLanding(D41ModelState *state, uint32_t landing, uint32_t ratio, uint32_t caches, uint64_t layer_rows, uint32_t reach)
{
	const uint64_t keys = SPARK_DSV41_FLASH_STAGE_LANDING_KEYS(reach, ratio), landing_rows = SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(reach, ratio);
	const uint64_t row_bytes = (uint64_t)D41_HIDDEN * sizeof(uint16_t), peers = D41_TP - 1u;
	const uint64_t send_bytes = (uint64_t)D41_TP * state->base.max_rows * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) * sizeof(uint16_t);
	const uint64_t gathered = peers * row_bytes * (caches * landing_rows + D41_RING_LANDING_ROWS);
	const uint64_t scattered = peers * layer_rows * ((uint64_t)D41_RECORD_ROW_ELEMENTS + D41_LOCAL_HEADS * D41_HEAD_DIM) * sizeof(uint16_t);
	if ( landing_rows > SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(SPARK_DSV41_FLASH_STAGE_MAX_POSITIONS, 1u) ||
		landing_rows > SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(state->max_positions, 1u) || keys * D41_SLOT_BYTES > send_bytes || gathered >= scattered )
		return 0u;
	state->landing_keys[landing] = (uint32_t)keys;
	state->landing_rows[landing] = (uint32_t)landing_rows;
	state->landing_stride[landing] = landing_rows * row_bytes;
	return 1u;
}

static uint32_t D41TailFirstRow(const D41ModelState *state, uint32_t index, uint32_t rows);

static void D41PlanLocalAttention(D41ModelState *state, uint32_t rows, uint32_t reach)
{
	uint64_t upper_rows = 0u;
	for ( uint32_t index = D41_CANDIDATE_SOURCE; index < D41_LAYERS; ++index )
		upper_rows += rows - D41TailFirstRow(state, index, rows);
	state->local_attention = D41PlanLanding(state, 0u, 2u, SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES, (uint64_t)rows * D41_CANDIDATE_SOURCE, reach);
	state->local_upper = upper_rows != 0u ? D41PlanLanding(state, 1u, 1u, SPARK_DSV41_FLASH_STAGE_RATIO1_CACHES, upper_rows, reach) : 0u;
}

static SparkStatus D41StepReach(D41ModelState *state, const SparkStageRunnerStep *step)
{
	const uint32_t uncaptured = step->commit != 0u && step->rows > step->sequences && step->host_positions != 0 ? 1u : 0u;
	uint32_t reach = state->max_positions, row, contiguous = 1u;
	state->tail_target = 0u;
	state->local_attention = 0u;
	state->local_upper = 0u;
	if ( uncaptured != 0u )
		for ( row = 0u, reach = 0u; row < step->rows; ++row )
		{
			reach = step->host_positions[row] + 1u > reach ? step->host_positions[row] + 1u : reach;
			contiguous &= step->host_positions[row] == step->host_positions[0] + row ? 1u : 0u;
		}
	if ( reach > state->max_positions )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->step_reach = uncaptured != 0u ? reach : state->max_positions;
	state->step_score_stride = ((SparkKvShardGatherKeys(state->shard, reach) + 63u) / 64u) * 64u;
	state->step_score_stride = state->step_score_stride < state->local_score_stride ? state->step_score_stride : state->local_score_stride;
	state->step_ratio2_stride = ((SparkKvShardGatherKeys(state->shard, reach / 2u) + 63u) / 64u) * 64u;
	state->step_ratio2_stride = state->step_ratio2_stride > D41_INDEX_TOPK ? state->step_ratio2_stride : D41_INDEX_TOPK;
	state->step_ratio2_stride = state->step_ratio2_stride < state->step_score_stride ? state->step_ratio2_stride : state->step_score_stride;
	state->step_blocks = state->candidate_blocks != 0u && reach > D41_CANDIDATE_ROWS ? 1u : 0u;
	if ( uncaptured != 0u && contiguous != 0u && step->sequences == 1u && step->rows > D41_TAIL_MIN_ROWS && step->last_rows_only != 0u &&
		step->every_row_hidden == 0u && step->host_state_target != 0 && step->host_state_target[0] >= reach )
	{
		state->tail_target = step->host_state_target[0];
		state->tail_first_position = step->host_positions[0];
	}
	if ( step->tree == 0u && !D41_WHOLE && step->host_positions != 0 && step->sequences == 1u && step->rows > SPARK_STAGE_RUNNER_GRAPH_ROWS &&
		step->rows > D41_PAIR_RECORD_ROWS )
	{
		uint32_t landing_reach = 0u;
		for ( row = 0u; row < step->rows; ++row )
			landing_reach = step->host_positions[row] + 1u > landing_reach ? step->host_positions[row] + 1u : landing_reach;
		if ( landing_reach <= state->max_positions )
			D41PlanLocalAttention(state, step->rows, landing_reach);
	}
	return SPARK_STATUS_OK;
}

static uint32_t D41TailReach(uint32_t index)
{
	return index >= D41_LAYERS ? 1u : D41_WINDOW + (D41_LAYERS - 1u - index) * (D41_WINDOW - 1u);
}

static uint32_t D41TailFirstRow(const D41ModelState *state, uint32_t index, uint32_t rows)
{
	const uint32_t reach = D41TailReach(index);
	const uint32_t first = state->tail_target > reach ? state->tail_target - reach : 0u;
	uint32_t skipped;
	if ( state->tail_target == 0u || index < D41_CANDIDATE_SOURCE || first <= state->tail_first_position )
		return 0u;
	skipped = first - state->tail_first_position < rows ? first - state->tail_first_position : rows;
	return skipped == rows || rows - skipped > D41_TAIL_MIN_ROWS ? skipped : rows - D41_TAIL_MIN_ROWS - 1u;
}

static void D41TailRebase(D41ModelState *state, uint32_t rows)
{
	state->streams += (uint64_t)rows * D41K_HC * D41_HIDDEN;
	state->pre_head += (uint64_t)rows * D41K_HC;
	state->selected += (uint64_t)rows * D41_INDEX_TOPK;
	state->rope_sc_full += (uint64_t)rows * D41K_ROPE_PAIRS;
	state->rope_sc_compress += (uint64_t)rows * D41K_ROPE_PAIRS;
	if ( state->block_mask != 0 )
		state->block_mask += (uint64_t)rows * state->local_block_stride;
}

static SparkStatus D41TailStep(D41ModelState *state, const SparkStageRunnerStep *step, uint32_t first, SparkStageRunnerStep *tail,
	SparkGpuStream stream)
{
	*tail = *step;
	tail->rows = step->rows - first;
	tail->hidden_bf16 = step->hidden_bf16 + (uint64_t)first * D41_HIDDEN;
	tail->positions = step->positions + first;
	tail->sequence_of_row = step->sequence_of_row + first;
	tail->sequence_row_begin = state->tail_row_begin;
	tail->token_ids = step->token_ids + first;
	tail->host_positions = step->host_positions + first;
	tail->host_sequence_of_row = step->host_sequence_of_row != 0 ? step->host_sequence_of_row + first : 0;
	if ( tail->rows == 0u )
		return SPARK_STATUS_OK;
	if ( LmDenseRowOffsetsLaunch(state->tail_row_begin, tail->rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((tail->rows + 255u) / 256u), stream, tail->positions, state->bound_ratio2, tail->rows, 2u);
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((tail->rows + 255u) / 256u), stream, tail->positions, state->bound_ratio1, tail->rows, 1u);
	(void)D41RowLanesLaunchC(D41Grid1(1u), stream, tail->sequence_row_begin, tail->sequence_row_indices, state->row_lane, state->row_ordinal);
	return D41Launched();
}

static uint32_t D41TailOwn(uint32_t tail_rows)
{
	return (tail_rows + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
}

static uint32_t D41TailOwnable(const D41ModelState *state, const SparkStageRunnerStep *step, uint32_t index, uint32_t first)
{
	const uint32_t tail_own = first < step->rows ? D41TailOwn(step->rows - first) : 0u;
	return D41_ROWS && index == D41_CANDIDATE_SOURCE && state->tail_target != 0u && state->own_rows != 0u && first != 0u && first < step->rows &&
		tail_own > LM_SKINNY_ROWS_WIDE && tail_own * D41_TP <= state->base.max_rows && D41Exchanges(state) != 0u &&
		(uint64_t)D41_TP * tail_own * (D41K_HC * D41_HIDDEN + 8u) <= (uint64_t)D41_TP * state->base.max_rows * D41_MOE_ROW_ELEMENTS ? 1u : 0u;
}

static SparkStatus D41TailCompress(D41ModelState *state, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const D41Layer *layer = &state->layers[D41_CANDIDATE_SOURCE];
	if ( LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), step->rows, stream, state->streams, state->pre_head, state->x, D41_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	D41RmsNorm(state->x, layer->attn_norm, state->x, step->rows, D41_HIDDEN, stream);
	return D41Compress(state, layer, D41_CANDIDATE_SOURCE, step, stream);
}

typedef struct D41Frame
{
	const SparkStageRunnerStep *root;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	SparkStageRunnerStep wave_step;
	SparkStageRunnerStep tail;
	const SparkStageRunnerStep *current;
	uint32_t shifted;
	uint32_t wave_split, wave_next, wave_first, wave_seq, wave_active;
	uint16_t *streams;
	float *pre_head;
	uint32_t *selected;
	uint8_t *block_mask;
	D41Float2 *rope_sc_full, *rope_sc_compress;
} D41Frame;

static SparkStatus D41StageCollapseNorm(void *model, void *frame_void, uint32_t index, D41Part part);

static uint32_t D41StageAccepts(const SparkStageRunnerConfiguration *configuration)
{
	return configuration->kv_pages_per_sequence != 0u && configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
}

static uint32_t D41StageRecurrentParts(const void *model, CudaStageRecurrent *parts)
{
	const D41ModelState *state = (const D41ModelState *)model;
	parts[0].pool = state->recurrent;
	parts[0].width = state->recurrent_bytes;
	parts[0].layers = 1u;
	return 1u;
}

static uint32_t D41StageReportFields(const void *model, CudaStageReportField *fields)
{
	const D41ModelState *state = (const D41ModelState *)model;
	const CudaStageReportField report[] =
	{
		{ "arena_bytes", state->base.arena_bytes }, { "fp8_side_bytes", state->fp8_side_bytes }, { "slots", state->base.slots },
		{ "rows", state->base.max_rows }, { "positions", state->max_positions }, { "recurrent_bytes", state->recurrent_bytes }
	};
	return CUDA_STAGE_REPORT_OUT(fields, report);
}

static SparkStatus D41StageCheckErrors(void *model)
{
	const D41ModelState *state = (const D41ModelState *)model;
	const volatile LmKvAccessError *error = state->host_error;
	if ( state->engram_failed != 0u )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: a row of the engram tables could not be read from %s\n", state->engram_path);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( error == 0 || error->error_code == 0u )
		return SPARK_STATUS_OK;
	fprintf(stderr, "sparkpipe_dsv41_flash: KV access error code=%u kind=%u row=%u sequence=%u position=%u page=%u\n", error->error_code,
		error->access_kind, error->row, error->sequence, error->position, error->page);
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static uint32_t D41ContiguousPrefillWaves(const SparkStageRunnerStep *step)
{
	uint32_t runs = 1u;
	if ( step->commit == 0u || step->tree != 0u || step->sequences <= 1u ||
		step->rows <= step->sequences || step->host_sequence_of_row == 0 )
		return 0u;
	for ( uint32_t row = 1u; row < step->rows; ++row )
		if ( step->host_sequence_of_row[row] != step->host_sequence_of_row[row - 1u] )
			runs++;
	return runs == step->sequences ? 1u : 0u;
}

static SparkStatus D41StageBegin(void *model, const SparkStageRunnerStep *step, void *stream_void, void *frame_void)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	if ( step->rows == 0u || step->rows > state->base.max_rows || step->sequences > state->base.slots || state->base.kv_attached == 0u || step->token_ids == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( step->tree != 0u && (step->commit != 0u || step->sequences != 1u || step->slots == 0 || step->fork_positions == 0 ||
		step->slot_offsets == 0 || step->parent_rows == 0) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	frame->root = step;
	frame->step = step;
	frame->stream = (SparkGpuStream)stream_void;
	frame->wave_split = D41ContiguousPrefillWaves(step);
	frame->wave_next = 0u;
	frame->wave_first = 0u;
	frame->wave_seq = 0u;
	frame->wave_active = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageBeginWave(D41ModelState *state, const SparkStageRunnerStep *step, D41Frame *frame)
{
	SparkGpuStream stream = frame->stream;
	const uint32_t rows = step->rows;
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->dump != 0 )
	{
		SparkGpuCaptureStatus capturing = SPARK_GPU_CAPTURE_STATUS_NONE;
		if ( SparkGpuStreamIsCapturing(stream, &capturing) != SPARK_GPU_SUCCESS || capturing != SPARK_GPU_CAPTURE_STATUS_NONE )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		status = D41DumpStep(state, step, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	state->row_invariant = step->commit == 0u && step->sequences < D41_VERIFY_INVARIANT_SEQS ? 1u : 0u;
	status = D41StepReach(state, step);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( frame->wave_split == 0u && state->tap_first_row != 0 && state->tail_target != 0u && state->tap_reach < state->tail_target )
	{
		const uint32_t first = state->tail_target - state->tap_reach;
		*state->tap_first_row = first <= state->tail_first_position ? 0u :
			first - state->tail_first_position < rows ? first - state->tail_first_position : rows;
	}
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((rows + 255u) / 256u), stream, step->positions, state->bound_ratio2, rows, 2u);
	(void)D41CompressedEmitPositionLaunchC(D41Grid1((rows + 255u) / 256u), stream, step->positions, state->bound_ratio1, rows, 1u);
	(void)D41RopeTableLaunchC(D41Grid1(rows), stream, step->positions, state->full_frequency, state->rope_sc_full, state->rope_sc_compress, rows);
	if ( step->tree != 0u )
		(void)D41CompressedTreeMapLaunchC(D41Grid1((rows + 255u) / 256u), stream, step->fork_positions, step->slot_offsets, state->fork_ratio2, state->offset_ratio2, rows, 2u);
	(void)D41RowLanesLaunchC(D41Grid1(step->sequences), stream, step->sequence_row_begin, step->sequence_row_indices, state->row_lane,
		state->row_ordinal);
	status = D41EngramAheadBegin(state, step, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41CompressedLengthLaunchC(D41Grid1((state->context_slots + 255u) / 256u), stream, step->context_length, state->length_ratio2, state->context_slots, 2u);
	(void)D41CompressedLengthLaunchC(D41Grid1((state->context_slots + 255u) / 256u), stream, step->context_length, state->length_ratio1, state->context_slots, 1u);
	(void)D41Skl2_hc_expand_streams_256(((D41_HIDDEN >> 3u) + D41_THREADS - 1u) / D41_THREADS, rows, 1u, 0u, 1u, stream,
		step->hidden_bf16, state->streams, (uint32_t)D41K_HC, (uint32_t)D41_HIDDEN, rows);
	state->own_rows = (rows + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	if ( step->commit == 0u || rows < D41_OWN_ROWS_MIN || state->own_rows * D41_TP > state->base.max_rows || state->dump != 0 )
		state->own_rows = 0u;
	state->own_first = state->base.tp_rank * state->own_rows;
	state->own_pad = state->own_rows != 0u ? state->own_rows * D41_TP - rows : 0u;
	state->tail_owned = 0u;
	state->mx_valid = 0u;
	state->post_mode = 0u;
	if ( state->own_rows != 0u && state->o_b_ready == 0u )
	{
		status = D41_ROWS ? SPARK_STATUS_OK : D41OwnerOutputWeights(state, stream);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	if ( state->own_pad != 0u )
	{
		const uint64_t pad_bytes = (uint64_t)state->own_pad * D41K_HC * D41_HIDDEN * sizeof(uint16_t);
		(void)SparkGpuMemsetAsync(state->streams + (uint64_t)rows * D41K_HC * D41_HIDDEN, 0, pad_bytes, stream);
	}
	if ( state->local_attention != 0u || state->local_upper != 0u )
	{
		(void)D41RingPackLaunchC(D41Grid1(D41_LAYERS), stream, (const uint16_t *)state->recurrent, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ELEMENTS, state->ring_send);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, D41_RING_LANDING_ROWS, D41_HIDDEN, state->ring_send,
				state->ring_landing);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	frame->step = step;
	frame->streams = state->streams;
	frame->pre_head = state->pre_head;
	frame->selected = state->selected;
	frame->block_mask = state->block_mask;
	frame->rope_sc_full = state->rope_sc_full;
	frame->rope_sc_compress = state->rope_sc_compress;
	frame->tail = *step;
	frame->current = step;
	frame->shifted = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageWave(void *model, void *frame_void, uint32_t *more)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	if ( frame->wave_split == 0u )
	{
		if ( frame->wave_seq != 0u )
		{
			*more = 0u;
			return SPARK_STATUS_OK;
		}
		frame->wave_seq = 1u;
		frame->wave_first = 0u;
		frame->wave_step = *frame->root;
	}
	else
	{
		if ( frame->wave_next >= frame->root->rows )
		{
			*more = 0u;
			return SPARK_STATUS_OK;
		}
		const uint32_t first = frame->wave_next, seq_idx = frame->wave_seq;
		uint32_t end = first + 1u;
		while ( end < frame->root->rows && frame->root->host_sequence_of_row[end] == frame->root->host_sequence_of_row[first] )
			++end;
		const uint32_t count = end - first;
		frame->wave_step = *frame->root;
		frame->wave_step.rows = count;
		frame->wave_step.sequences = 1u;
		frame->wave_step.hidden_bf16 = frame->root->hidden_bf16 + (uint64_t)first * D41_HIDDEN;
		frame->wave_step.positions = frame->root->positions + first;
		frame->wave_step.sequence_of_row = frame->root->sequence_of_row + first;
		frame->wave_step.sequence_row_begin = state->tail_row_begin;
		frame->wave_step.sequence_row_indices = state->wave_row_indices;
		frame->wave_step.recurrent_index = frame->root->sequence_of_row + first;
		frame->wave_step.token_ids = frame->root->token_ids + first;
		frame->wave_step.host_positions = frame->root->host_positions != 0 ? frame->root->host_positions + first : 0;
		frame->wave_step.host_sequence_of_row = frame->root->host_sequence_of_row + first;
		frame->wave_step.host_state_target = 0;
		frame->wave_step.slots = frame->wave_step.positions;
		frame->wave_step.host_slots = frame->wave_step.host_positions;
		frame->wave_step.dispatch_row_offset = frame->root->dispatch_row_offset + first;
		if ( LmDenseRowOffsetsLaunch(state->tail_row_begin, count, frame->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		(void)D41WaveRowIndicesLaunchC(D41Grid1((count + 255u) / 256u), frame->stream, state->wave_row_indices, count);
		frame->wave_first = first;
		frame->wave_next = end;
		frame->wave_seq = seq_idx + 1u;
	}
	*more = 1u;
	const SparkStatus status = D41StageBeginWave(state, &frame->wave_step, frame);
	if ( status == SPARK_STATUS_OK )
		frame->wave_active = 1u;
	return status;
}

static SparkStatus D41StageWholeRows(D41ModelState *state, SparkGpuStream stream)
{
	const uint32_t rows = state->own_rows;
	SparkStatus status;
	if ( rows == 0u )
		return SPARK_STATUS_OK;
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows * D41K_HC, D41_HIDDEN,
			state->streams + (uint64_t)state->own_first * D41K_HC * D41_HIDDEN, state->streams_whole);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, D41K_HC * 2u,
			state->pre_head + (uint64_t)state->own_first * D41K_HC, state->pre_whole);
	if ( status != SPARK_STATUS_OK )
		return status;
	state->streams = state->streams_whole;
	state->pre_head = state->pre_whole;
	state->own_rows = 0u;
	state->own_first = 0u;
	state->own_pad = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageTransferTail(D41ModelState *state, D41Frame *frame, uint32_t first, uint32_t index, uint32_t reown)
{
	const SparkStageRunnerStep *step = frame->step;
	const uint32_t rows = step->rows, own = state->own_rows, source_first = reown != 0u ? frame->shifted : 0u;
	const uint32_t tail_rows = rows - first, tail_own = D41TailOwn(tail_rows);
	const uint32_t width = D41K_HC * D41_HIDDEN, pad = tail_own * D41_TP - tail_rows;
	uint32_t capacity = 0u, low;
	SparkStatus status;
	for ( uint32_t source = 0u; source < D41_TP; ++source )
		for ( uint32_t target = 0u; target < D41_TP; ++target )
		{
			const uint32_t count = D41TailSpan(source, target, rows, source_first, own, first, tail_own, &low);
			capacity = count > capacity ? count : capacity;
		}
	if ( capacity == 0u )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( reown == 0u )
	{
		status = D41StageCollapseNorm(state, frame, index, D41_ATTENTION_PART);
		if ( status == SPARK_STATUS_OK )
			status = D41Compress(state, &state->layers[index], index, step, frame->stream);
		state->mx_valid = 0u;
		state->compress_done = 1u;
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	uint16_t *send_pre = state->moe_send + (uint64_t)D41_TP * capacity * width, *received_pre = state->moe_received + (uint64_t)D41_TP * capacity * width;
	(void)D41TailPackLaunchC(D41Grid3(8u, capacity, D41_TP), frame->stream, state->streams, state->pre_head, state->base.tp_rank, rows, source_first, own, first, tail_own, capacity, width, (D41U32x4 *)state->moe_send, (D41U32x4 *)send_pre);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, capacity * D41K_HC, D41_HIDDEN, state->moe_send,
			state->moe_received);
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, capacity, 8u, send_pre, received_pre);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)D41TailUnpackLaunchC(D41Grid3(8u, capacity, D41_TP), frame->stream, (const D41U32x4 *)state->moe_received, (const D41U32x4 *)received_pre, state->base.tp_rank, rows, source_first, own, first, tail_own, capacity, width, state->streams_whole, state->pre_whole);
	if ( pad != 0u )
	{
		const uint64_t stream_pad_bytes = (uint64_t)pad * width * sizeof(uint16_t);
		const uint64_t pre_pad_bytes = (uint64_t)pad * D41K_HC * sizeof(float);
		if ( SparkGpuMemsetAsync(state->streams_whole + (uint64_t)tail_rows * width, 0, stream_pad_bytes, frame->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemsetAsync(state->pre_whole + (uint64_t)tail_rows * D41K_HC, 0, pre_pad_bytes, frame->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( reown != 0u && state->step_blocks != 0u && state->block_mask != 0 )
	{
		const uint32_t part_bytes = D41_HIDDEN * (uint32_t)sizeof(uint16_t), parts = (state->local_block_stride + part_bytes - 1u) / part_bytes;
		const uint32_t mask_vectors = state->local_block_stride / 16u, record_vectors = parts * part_bytes / 16u;
		D41U32x4 *mask_rows = (D41U32x4 *)(state->block_mask - (uint64_t)source_first * state->local_block_stride);
		(void)D41TailRowsPackLaunchC(D41Grid3(1u, capacity, D41_TP), frame->stream, mask_rows, mask_vectors, record_vectors, state->base.tp_rank, rows, source_first, own, first, tail_own, capacity, (D41U32x4 *)state->moe_send);
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, capacity * parts, D41_HIDDEN, state->moe_send,
				state->moe_received);
		if ( status != SPARK_STATUS_OK )
			return status;
		(void)D41TailRowsUnpackLaunchC(D41Grid3(1u, capacity, D41_TP), frame->stream, (const D41U32x4 *)state->moe_received, mask_vectors, record_vectors, state->base.tp_rank, rows, source_first, own, first, tail_own, capacity, mask_rows);
	}
	if ( reown == 0u )
	{
		state->streams = state->streams_whole;
		state->pre_head = state->pre_whole;
		state->tail_owned = 1u;
	}
	const uint64_t delta = first - source_first;
	state->selected += delta * D41_INDEX_TOPK;
	state->rope_sc_full += delta * D41K_ROPE_PAIRS;
	state->rope_sc_compress += delta * D41K_ROPE_PAIRS;
	if ( state->block_mask != 0 )
		state->block_mask += delta * state->local_block_stride;
	state->own_rows = tail_own;
	state->own_first = state->base.tp_rank * tail_own;
	state->own_pad = pad;
	frame->shifted = first;
	status = D41TailStep(state, step, first, &frame->tail, frame->stream);
	frame->current = &frame->tail;
	return status;
}

static SparkStatus D41StageLayerRows(void *model, void *frame_void, uint32_t index)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const uint32_t first = D41TailFirstRow(state, index, frame->step->rows);
	if ( state->tail_owned != 0u )
		return D41IndexSource(index) && index > D41_CANDIDATE_SOURCE && first > frame->shifted && D41TailOwn(frame->step->rows - first) < state->own_rows ?
			D41StageTransferTail(state, frame, first, index, 1u) : SPARK_STATUS_OK;
	if ( D41TailOwnable(state, frame->step, index, first) != 0u )
		return D41StageTransferTail(state, frame, first, index, 0u);
	const uint32_t handoff = state->tail_target != 0u && index == D41_CANDIDATE_SOURCE && first == frame->step->rows && state->own_rows != 0u ? 1u : 0u;
	SparkStatus status = state->tail_target != 0u && index >= D41_CANDIDATE_SOURCE && handoff == 0u ? D41StageWholeRows(state, frame->stream) : SPARK_STATUS_OK;
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( handoff != 0u )
	{
		status = D41StageCollapseNorm(state, frame, index, D41_ATTENTION_PART);
		if ( status == SPARK_STATUS_OK )
			status = D41Compress(state, &state->layers[index], index, frame->step, frame->stream);
		state->mx_valid = 0u;
		state->compress_done = 1u;
		state->own_rows = 0u;
		state->own_first = 0u;
		state->own_pad = 0u;
	}
	else if ( index == D41_CANDIDATE_SOURCE && first != 0u )
	{
		status = D41TailCompress(state, frame->step, frame->stream);
		state->compress_done = 1u;
	}
	if ( status == SPARK_STATUS_OK && first != frame->shifted )
	{
		D41TailRebase(state, first - frame->shifted);
		frame->shifted = first;
		status = D41TailStep(state, frame->step, first, &frame->tail, frame->stream);
		frame->current = &frame->tail;
	}
	return status;
}

static uint32_t D41StageHasRows(const void *frame_void)
{
	const D41Frame *frame = (const D41Frame *)frame_void;
	return frame->current->rows != 0u ? 1u : 0u;
}

static void D41StageLayerEnd(void *model, void *frame_void, uint32_t index, SparkStatus status)
{
	D41ModelState *state = (D41ModelState *)model;
	const D41Frame *frame = (const D41Frame *)frame_void;
	state->compress_done = 0u;
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr, "sparkpipe_dsv41_flash: layer %u failed status=%d rows=%u sequences=%u tail_rows=%u\n", index, (int)status, frame->step->rows,
			frame->step->sequences, frame->current->rows);
	else if ( state->base.services->layer_done != 0 )
		state->base.services->layer_done(state->base.services->context, index);
}

static SparkStatus D41StageEndWave(D41ModelState *state, D41Frame *frame, SparkStatus status)
{
	const SparkStageRunnerStep *step = frame->step;
	SparkGpuStream stream = frame->stream;
	const uint32_t own = state->own_rows;
	if ( status == SPARK_STATUS_OK && own != 0u )
	{
		const uint64_t copy_bytes = (uint64_t)frame->current->rows * D41_HIDDEN * sizeof(uint16_t);
		if ( LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), own, stream,
				state->streams + (uint64_t)state->own_first * D41K_HC * D41_HIDDEN, state->pre_head + (uint64_t)state->own_first * D41K_HC, state->own_x,
				D41_HIDDEN) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = CudaStageRound(&state->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, state->own_x, state->x);
		if ( status == SPARK_STATUS_OK && SparkGpuMemcpyAsync(frame->current->hidden_bf16, state->x,
				copy_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	}
	else if ( status == SPARK_STATUS_OK && frame->current->rows != 0u )
		if ( LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), frame->current->rows, stream, state->streams, state->pre_head,
				frame->current->hidden_bf16, D41_HIDDEN) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	state->own_rows = 0u;
	state->own_first = 0u;
	state->own_pad = 0u;
	state->tail_owned = 0u;
	state->streams = frame->streams;
	state->pre_head = frame->pre_head;
	state->selected = frame->selected;
	state->block_mask = frame->block_mask;
	state->rope_sc_full = frame->rope_sc_full;
	state->rope_sc_compress = frame->rope_sc_compress;
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	if ( D41_ENGRAM_DISK )
		D41NgramHistory(state, step, stream);
	return D41Launched();
}

static SparkStatus D41StageWaveEnd(void *model, void *frame_void)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	frame->wave_active = 0u;
	return D41StageEndWave(state, frame, SPARK_STATUS_OK);
}

static SparkStatus D41StageEnd(void *model, void *frame_void, SparkStatus status)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	if ( frame->wave_active != 0u )
	{
		frame->wave_active = 0u;
		return D41StageEndWave(state, frame, status);
	}
	return status;
}

static SparkStatus D41StageEngram(void *model, void *frame_void, uint32_t which)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	return D41EngramApply(state, which, frame->current, frame->stream);
}

static uint32_t D41CollapseUsesMx(const D41ModelState *state, const SparkStageRunnerStep *step, D41Part part)
{
	const uint32_t rows = step->rows, own = state->own_rows, n = own != 0u ? own : rows;
	const uint32_t ffn = part == D41_FFN_PART ? 1u : 0u;
	if ( state->dump != 0 || (ffn != 0u && own != 0u) )
		return 0u;
	return (ffn != 0u ? (rows > D41_SKINNY_EXPERT_ROWS) : (own != 0u || D41AttentionSplitOwn(state, step) == 0u)) &&
		D41MxReady(&state->mx, n, D41_HIDDEN, state->row_invariant) != 0u ? 1u : 0u;
}

static SparkStatus D41StageHyperMix(void *model, void *frame_void, uint32_t index, D41Part part)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const D41Layer *layer = &state->layers[index];
	const uint64_t first = state->own_first;
	const uint32_t own = state->own_rows, rows = own != 0u ? own : frame->current->rows;
	const uint16_t *streams = state->streams + first * D41K_HC * D41_HIDDEN;
	if ( state->dump == 0 && rows >= 1u && rows <= 256u )
	{
		const uint32_t ffn = part == D41_FFN_PART ? 1u : 0u;
		const uint32_t use_mx = D41CollapseUsesMx(state, frame->current, part);
		const float *fn = ffn != 0u ? layer->hc_ffn_fn : layer->hc_attn_fn;
		const float *sc = ffn != 0u ? layer->hc_ffn_scale : layer->hc_attn_scale;
		const float *bs = ffn != 0u ? layer->hc_ffn_base : layer->hc_attn_base;
		float *pre_out = (ffn != 0u ? state->pre_head : state->pre_attn) + first * D41K_HC;
		float *post_out = (ffn != 0u ? state->post_ffn : state->post_attn) + first * D41K_HC;
		float *comb_out = (ffn != 0u ? state->comb_ffn : state->comb_attn) + first * D41K_HC * D41K_HC;
		const float *cpre = D41CollapsePre(state, index, part) + first * D41K_HC;
		const uint16_t *nw = ffn != 0u ? layer->ffn_norm : layer->attn_norm;
		uint16_t *x_out = own != 0u ? state->own_x : state->x;
		uint16_t *xq_out = 0;
		uint8_t *mc = 0, *ms = 0;
		if ( ffn != 0u && own != 0u )
		{
			mc = D41Exchanges(state) != 0u ? (uint8_t *)state->attn_merged : (uint8_t *)state->moe_send;
			ms = mc + (uint64_t)own * D41_HIDDEN;
			state->mix_collapsed = 2u;
			state->mx_valid = 0u;
		}
		else if ( use_mx != 0u )
		{
			mc = state->mx.codes;
			ms = state->mx.scales;
			state->mix_collapsed = 1u;
			state->mx_valid = 1u;
		}
		else
		{
			xq_out = own != 0u ? state->own_out : state->xq;
			state->mix_collapsed = 1u;
			state->mx_valid = 0u;
		}
		const uint32_t mix_tasks = LM_HC_SINKHORN_TASKS(D41K_HC);
		LmWeightPrefetchNote(frame->stream, fn, (uint64_t)LM_HC_SINKHORN_MIX(D41K_HC) * D41K_HC * D41_HIDDEN * sizeof(float));
		const uint32_t k40_ok = rows <= 64u ? 1u : 0u;
		const uint32_t k32_ok = state->row_invariant == 0u && 4u * rows <= state->base.max_rows ? 1u : 0u;
		if ( k40_ok != 0u && rows == 1u )
			(void)D41HcMixNormKSplitLaunchC(1u, D41Grid1(41u), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 40u);
		else if ( k40_ok != 0u && rows <= 4u )
			(void)D41HcMixNormKSplitLaunchC(4u, D41Grid1(40u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 40u);
		else if ( k40_ok != 0u && rows <= 8u )
			(void)D41HcMixNormKSplitLaunchC(8u, D41Grid1(40u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 40u);
		else if ( k40_ok != 0u && rows <= 64u )
			(void)D41HcMixNormKSplitLaunchC(16u, D41Grid1(((rows + 15u) / 16u) * 40u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 40u);
		else if ( k32_ok != 0u && rows <= 4u )
			(void)D41HcMixNormKSplitLaunchC(4u, D41Grid1(32u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 32u);
		else if ( k32_ok != 0u && rows <= 8u )
			(void)D41HcMixNormKSplitLaunchC(8u, D41Grid1(32u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 32u);
		else if ( k32_ok != 0u && rows <= 64u )
			(void)D41HcMixNormKSplitLaunchC(16u, D41Grid1(((rows + 15u) / 16u) * 32u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS, 32u);
		else if ( rows <= 8u )
			(void)D41HcMixNormLaunchC(8u, D41Grid1(2u * mix_tasks + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS);
		else
			(void)D41HcMixNormStagedLaunchC(16u, D41Grid1(((rows + 15u) / 16u) * 8u + rows), frame->stream, streams, fn, sc, bs, state->mixes,
				pre_out, post_out, comb_out, state->mix_counters, cpre, nw, x_out, xq_out, mc, ms, rows, D41_EPS, D41_HC_ITERATIONS, D41_HC_EPS);
		return D41Launched();
	}
	if ( part == D41_FFN_PART )
		return D41HcMixes(state, streams, layer->hc_ffn_fn, layer->hc_ffn_base, layer->hc_ffn_scale, state->pre_head + first * D41K_HC,
			state->post_ffn + first * D41K_HC, state->comb_ffn + first * D41K_HC * D41K_HC, rows, frame->stream);
	return D41HcMixes(state, streams, layer->hc_attn_fn, layer->hc_attn_base, layer->hc_attn_scale, state->pre_attn + first * D41K_HC,
		state->post_attn + first * D41K_HC, state->comb_attn + first * D41K_HC * D41K_HC, rows, frame->stream);
}

static SparkStatus D41StageCollapseNorm(void *model, void *frame_void, uint32_t index, D41Part part)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const D41Layer *layer = &state->layers[index];
	const uint32_t rows = frame->current->rows, own = state->own_rows, n = own != 0u ? own : rows;
	const uint64_t first = state->own_first;
	const float *pre = D41CollapsePre(state, index, part);
	const uint32_t ffn = part == D41_FFN_PART ? 1u : 0u;
	uint32_t pre_coded = 0u;
	SparkStatus status;
	if ( state->mix_collapsed != 0u )
	{
		pre_coded = state->mix_collapsed == 2u ? 1u : 0u;
		state->mix_collapsed = 0u;
	}
	else
	{
		state->mx_valid = 0u;
		uint8_t *mx_c = 0, *mx_s = 0;
		if ( state->dump == 0 )
		{
			if ( ffn != 0u && own != 0u )
			{
				mx_c = D41Exchanges(state) != 0u ? (uint8_t *)state->attn_merged : (uint8_t *)state->moe_send;
				mx_s = mx_c + (uint64_t)own * D41_HIDDEN;
				pre_coded = 1u;
			}
			else if ( D41CollapseUsesMx(state, frame->current, part) != 0u )
			{
				mx_c = state->mx.codes;
				mx_s = state->mx.scales;
				state->mx_valid = 1u;
			}
		}
		D41CollapseNormQdq(state->streams + first * D41K_HC * D41_HIDDEN, pre + first * D41K_HC, ffn != 0u ? layer->ffn_norm : layer->attn_norm,
			own != 0u ? state->own_x : state->x, mx_c != 0 ? (uint16_t *)0 : (own != 0u ? state->own_out : state->xq), n, frame->stream, mx_c, mx_s);
	}
	const uint32_t gather_x = own != 0u && ffn == 0u && D41RowsAttention(state) == 0u &&
		((D41KvSource(index) && state->compress_done == 0u) || (D41Ratio(index) > 0u && D41IndexSource(index))) ? 1u : 0u;
	if ( ffn == 0u )
		state->x_complete = own == 0u || gather_x != 0u ? 1u : 0u;
	if ( own != 0u && (ffn != 0u || gather_x != 0u) )
	{
		status = D41Launched();
		if ( status == SPARK_STATUS_OK )
			status = ffn != 0u ? (D41Exchanges(state) != 0u ? D41FfnExchange(state, layer, frame->current, pre_coded, frame->stream) :
				D41FfnGather(state, layer, frame->current, pre_coded, frame->stream)) :
				CudaStageRound(&state->base, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, state->own_x, state->x);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	return index < 2u ? D41DumpRows(state, index, ffn != 0u ? 4u : 3u, ffn != 0u && own != 0u ? state->xq : state->x, rows, D41_HIDDEN, frame->stream) : SPARK_STATUS_OK;
}

static SparkStatus D41StageAttention(void *model, void *frame_void, uint32_t index)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	return D41Attention(state, &state->layers[index], index, frame->current, frame->stream);
}

static SparkStatus D41StageAttentionReduce(void *model, void *frame_void, uint32_t index)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const uint32_t rows = frame->current->rows;
	if ( state->owner_reduced != 0u )
	{
		state->owner_reduced = 0u;
		return SPARK_STATUS_OK;
	}
	if ( state->own_pad != 0u )
	{
		const uint64_t pad_bytes = (uint64_t)state->own_pad * D41_HIDDEN * sizeof(uint16_t);
		(void)SparkGpuMemsetAsync(state->partial + (uint64_t)rows * D41_HIDDEN, 0, pad_bytes, frame->stream);
	}
	SparkStatus status = state->own_rows != 0u ?
		CudaStageRound(&state->base, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16, state->own_rows * D41_TP, 0u, state->partial,
			state->own_out) :
		D41HcRoundEx(state, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, state->partial, state->partial, 0u, 0u);
	if ( status == SPARK_STATUS_OK && index < 2u )
		status = D41DumpRows(state, index, 1u, state->partial, rows, D41_HIDDEN, frame->stream);
	return status;
}

static SparkStatus D41StageHyperPost(void *model, void *frame_void, D41Part part)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const uint32_t ffn = part == D41_FFN_PART ? 1u : 0u;
	const uint64_t first = state->own_first;
	const uint32_t own = state->own_rows, rows = own != 0u ? own : frame->current->rows, mode = state->post_mode;
	const float *post_p = (ffn != 0u ? state->post_ffn : state->post_attn) + first * D41K_HC;
	const float *comb_p = (ffn != 0u ? state->comb_ffn : state->comb_attn) + first * D41K_HC * D41K_HC;
	uint16_t *st = state->streams + first * D41K_HC * D41_HIDDEN;
	state->post_mode = 0u;
	if ( mode == 4u )
		return SPARK_STATUS_OK;
	if ( mode == 1u )
		(void)D41HcPostFusedLaunchC(1u, D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), frame->stream, state->moe_gathered, post_p, comb_p, st, rows, D41_HIDDEN, D41_TP, D41_HIDDEN / D41_TP);
	else if ( mode == 2u )
		(void)D41HcPostFusedLaunchC(2u, D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), frame->stream, state->moe_gathered, post_p, comb_p, st, rows, D41_HIDDEN, D41_TP, 0u);
	else if ( mode == 3u )
		(void)D41HcPostFusedLaunchC(3u, D41Grid2(D41Blocks(D41_HIDDEN / 8u), rows), frame->stream, state->moe_gathered, post_p, comb_p, st, rows, D41_HIDDEN, D41_TP, 0u);
	else if ( LmHcPostF32SourceMajor4C(1u, rows, frame->stream,
			own != 0u ? state->own_out : state->partial, post_p, comb_p, st, D41_HIDDEN) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageMoe(void *model, void *frame_void, uint32_t index)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const uint32_t rows = frame->current->rows;
	SparkStatus status = D41Moe(state, &state->layers[index], frame->current, frame->stream);
	if ( D41_SHARED_ROUTED == 0u && status == SPARK_STATUS_OK && index < 2u )
		status = D41DumpRows(state, index, 5u, state->shared_out, rows, D41_HIDDEN, frame->stream);
	if ( status == SPARK_STATUS_OK && index < 2u )
		status = D41DumpRows(state, index, 2u, state->partial, rows, D41_HIDDEN, frame->stream);
	return status;
}

static SparkStatus D41StageTap(void *model, void *frame_void, uint32_t index)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	if ( state->taps == 0u || state->tap_output[index] < 0 )
		return SPARK_STATUS_OK;
	const uint32_t rows = frame->current->rows, own = state->own_rows;
	const uint64_t offset = (uint64_t)(frame->wave_first + frame->shifted) * state->tap_stride + (uint64_t)state->tap_output[index] * D41_HIDDEN;
	const uint32_t gx = (D41_HIDDEN + D41_THREADS - 1u) / D41_THREADS, gy = own != 0u ? own : rows;
	SparkStatus status;
	if ( own == 0u )
	{
		if ( state->tap_slab != 0 )
			(void)NormSkl2_lm_stream_mean_rows_pdl(gx, gy, 1u, 0u, 1u, frame->stream, state->streams, state->tap_slab + offset, rows, D41K_HC,
				D41_HIDDEN, state->tap_stride);
		return D41Launched();
	}
	(void)NormSkl2_lm_stream_mean_rows_pdl(gx, gy, 1u, 0u, 1u, frame->stream, state->streams + (uint64_t)state->own_first * D41K_HC * D41_HIDDEN,
		state->moe_send, own, D41K_HC, D41_HIDDEN, D41_HIDDEN);
	status = D41Launched();
	if ( status == SPARK_STATUS_OK )
		status = CudaStageRound(&state->base, frame->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, state->moe_send,
			state->moe_received);
	if ( status == SPARK_STATUS_OK && state->tap_slab != 0 )
	{
		const size_t dst_pitch = (size_t)state->tap_stride * sizeof(uint16_t);
		const size_t row_bytes = (size_t)D41_HIDDEN * sizeof(uint16_t);
		if ( SparkGpuMemcpy2DAsync(state->tap_slab + offset, dst_pitch,
			state->moe_received, row_bytes, row_bytes, rows, SPARK_GPU_COPY_DEVICE_TO_DEVICE, frame->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return status;
}

static SparkStatus D41StageFinish(void *model, void *frame_void, uint32_t index)
{
	D41ModelState *state = (D41ModelState *)model;
	D41Frame *frame = (D41Frame *)frame_void;
	const uint32_t rows = frame->current->rows;
	const uint64_t stream_bytes = (uint64_t)rows * D41K_HC * D41_HIDDEN * sizeof(uint16_t);
	if ( state->dump != 0 )
	{
		const uint32_t header[4] = { 0x44344c44u, index, rows, D41_TOPK };
		if ( SparkGpuStreamSynchronize(frame->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(state->dump_streams, state->streams, stream_bytes, SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fwrite(header, sizeof(header), 1u, state->dump);
		fwrite(state->dump_streams, 1u, (size_t)stream_bytes, state->dump);
		fwrite(state->dump_routes, sizeof(uint32_t), (size_t)rows * D41_TOPK, state->dump);
		fwrite(state->dump_weights, sizeof(float), (size_t)rows * D41_TOPK, state->dump);
		fflush(state->dump);
	}
	return D41Launched();
}

static const D41ScheduleOps kD41ScheduleOps =
{
	1u,
	D41StageBegin,
	D41StageWave,
	D41StageWaveEnd,
	D41StageLayerRows,
	D41StageHasRows,
	D41StageEngram,
	D41StageHyperMix,
	D41StageCollapseNorm,
	D41StageAttention,
	D41StageAttentionReduce,
	D41StageHyperPost,
	D41StageMoe,
	D41StageTap,
	D41StageFinish,
	D41StageLayerEnd,
	D41StageEnd
};

static SparkStatus D41StageKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_pointer)
{
	D41ModelState *state = (D41ModelState *)model;
	SparkGpuStream stream = (SparkGpuStream)stream_pointer;
	const uint32_t rows = step->rows, state_stride = (uint32_t)(state->recurrent_bytes / sizeof(float));
	const uint32_t *path_rows = step->tree != 0u ? step->sequence_row_indices : (const uint32_t *)0;
	if ( state == 0 || kept == 0 || rows > D41_VERIFY_ROWS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree != 0u && (step->sequences != 1u || step->slots == 0 || step->sequence_of_row == 0 || step->sequence_row_indices == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t index = 0u; index < D41_LAYERS; ++index )
		(void)D41WindowRingStoreLaunchC(D41Grid1(rows), stream, state->verify_window + (uint64_t)index * D41_VERIFY_ROWS * D41_HEAD_DIM,
			(uint16_t *)state->recurrent + (uint64_t)index * D41_RING_ROWS * D41_HEAD_DIM, step->positions, state->row_lane, state->row_ordinal,
			step->sequence_row_begin, step->recurrent_index, state->recurrent_bytes / sizeof(uint16_t), D41_RING_ROWS, D41_WINDOW, D41_KV_TP,
			D41_KV_RANK(state), rows, 1u, kept, path_rows);
	for ( uint32_t cache = 0u; cache < D41_PAIR_CACHES; ++cache )
		(void)D41CompressorSaveLaunchC(D41Grid1(rows), stream, state->verify_c_kv + (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM, state->verify_c_score + (uint64_t)cache * D41_VERIFY_ROWS * D41_HEAD_DIM, (float *)(state->recurrent + state->ring_bytes) + (uint64_t)cache * 2u * D41_HEAD_DIM, step->positions, state->row_lane, state->row_ordinal, step->sequence_row_begin, step->recurrent_index, rows, 2u, state_stride, D41_HEAD_DIM, 1u, kept, path_rows);
	(void)D41NgramHistoryLaunchC(D41Grid1((step->sequences + 63u) / 64u), stream, step->token_ids, state->token_map, step->sequence_row_begin,
		step->sequence_row_indices, step->recurrent_index,
		(int32_t *)(state->recurrent + state->ring_bytes + state->compressor_bytes), (uint32_t)(state->recurrent_bytes / sizeof(int32_t)),
		step->sequences, D41_ENGRAM_ORDERS, 1u, kept);
	if ( step->tree != 0u )
	{
		for ( uint32_t cache = 0u; cache < D41_PAIR_CACHES; ++cache )
			(void)D41CompressedPathMoveLaunchC(D41_RATIO2_PAGE_SLOTS, D41_SLOT_BYTES, D41Grid1(rows), stream, state->latent_views[cache],
				step->sequence_of_row, step->positions, step->sequence_row_indices, kept, step->slots, 2u, D41_SLOT_BYTES / 2u);
		(void)D41CompressedPathMoveLaunchC(D41_RATIO1_PAGE_SLOTS, D41_SLOT_BYTES, D41Grid1(rows), stream, state->latent_views[3],
			step->sequence_of_row, step->positions, step->sequence_row_indices, kept, step->slots, 1u, D41_SLOT_BYTES / 2u);
	}
	return D41Launched();
}

static SparkStatus D41Frequencies(float *table)
{
	if ( D41LaunchFrequencies(table, D41_ROPE_THETA, D41_COMPRESS_THETA, D41_YARN_FACTOR, D41_YARN_ORIGINAL, D41_BETA_FAST,
		D41_BETA_SLOW) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static const D41PackEntry *D41Find(const D41ModelState *state, uint32_t kind, uint32_t layer)
{
	for ( uint32_t index = 0u; index < state->header.tensor_count; ++index )
		if ( state->entries[index].tensor_kind == kind && state->entries[index].layer_index == layer )
			return &state->entries[index];
	return 0;
}

static SparkStatus D41PackDirectoryCheck(const D41ModelState *state, const char *path)
{
	static const char *const reasons[] = { "", "has a kind or shape this stage does not read", "holds bytes or offsets that do not match its shape",
		"is a global tensor with a layer or a duplicate", "is not a tensor of its layer, or a duplicate", "overlaps another tensor",
		"overlaps its own scales" };
	uint32_t at = 0u;
	const int32_t check = SparkDsv41FlashStagePackDirectoryCheck(&state->header, state->entries, &at);
	if ( check == 0 )
		return SPARK_STATUS_OK;
	if ( check == SPARK_DSV41_FLASH_STAGEPACK_CHECK_GLOBALS )
		fprintf(stderr, "sparkpipe_dsv41_flash: %s lacks the embedding, final norm or head, or holds another global tensor\n", path);
	else if ( check == SPARK_DSV41_FLASH_STAGEPACK_CHECK_LAYER_SET )
		fprintf(stderr, "sparkpipe_dsv41_flash: %s layer %u does not hold exactly the tensor kinds the stage reads\n", path, at);
	else
	{
		const D41PackEntry *entry = &state->entries[at];
		fprintf(stderr, "sparkpipe_dsv41_flash: %s entry %u (kind %u layer %u, %u x %u x %u, %llu + %llu bytes) %s\n", path, at, entry->tensor_kind,
			entry->layer_index, entry->group_count, entry->rows, entry->columns, (unsigned long long)entry->payload_bytes,
			(unsigned long long)entry->scale_bytes, -check < (int32_t)(sizeof(reasons) / sizeof(reasons[0])) ? reasons[-check] : "fails the pack contract");
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static uint64_t D41StagePlan(void *model, uint8_t *base, uint32_t lane)
{
	D41ModelState *state = (D41ModelState *)model;
	const uint64_t r = state->base.max_rows, s = state->base.slots, routes = r * D41_TOPK;
	const uint32_t recorded = D41_RECORDED_ROWS(state);
	const uint64_t destination = D41DestinationStride(recorded, D41_LOCAL_HEADS) * sizeof(float), scored = state->select_rows;
	const uint64_t exchanged = D41_WHOLE ? 0u : D41_TP;
	const uint64_t spread_only = D41_WHOLE ? 0u : 1u;
	const uint64_t engram_rows = (r * D41_ENGRAM_EMBED + D41_HIDDEN - 1u) / D41_HIDDEN;
	const uint64_t fused_rows = r < D41FusedOutputRows ? r : (uint64_t)D41FusedOutputRows;
	const uint64_t whole_group_a = r * D41_GROUP_WIDTH;
	const uint64_t whole_group_b = fused_rows * D41_LOCAL_HEADS * D41_HEAD_DIM;
	const uint64_t group_input_bytes = (D41_WHOLE ? (whole_group_a > whole_group_b ? whole_group_a : whole_group_b) :
		r * 2u * D41_LOCAL_HEADS * D41_HEAD_DIM) * 2u;
	const uint64_t q_gathered_bytes = D41_ROWS ? r * D41_INDEX_PACK * 2u :
		D41_WHOLE ? D41_TP * r * D41_INDEX_PACK * 2u :
		D41_TP * r * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) * 2u;
	(void)lane;
	const uint64_t sparse = D41_ROWS && !D41_ENGRAM_DISK && D41_OWN_ROWS_MIN <= r ? 1u : 0u;
	const uint64_t own_max = (r + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	const uint64_t attn_rows = D41_ROWS && state->dump == 0 && (r % D41_OWN_ROWS_STEP) == 0u && D41_OWN_ROWS_MIN < r ?
		(own_max > D41_OWN_ROWS_MIN ? own_max : (uint64_t)D41_OWN_ROWS_MIN) : r;
	const CudaStageSlice persistent[] =
	{
		{ (void **)&state->streams, r * D41K_HC * D41_HIDDEN * 2u },
		{ (void **)&state->streams_whole, D41_OWN_ROWS_MIN <= r ? r * D41K_HC * D41_HIDDEN * 2u : 0u },
		{ (void **)&state->pre_whole, D41_OWN_ROWS_MIN <= r ? r * D41K_HC * 4u : 0u },
		{ (void **)&state->own_x, D41_OWN_ROWS_MIN <= r ? r / D41_TP * D41_HIDDEN * 2u : 0u },
		{ (void **)&state->own_out, D41_OWN_ROWS_MIN <= r ? r / D41_TP * D41_HIDDEN * 2u : 0u },
		{ (void **)&state->own_q, D41_OWN_ROWS_MIN <= r ? r / D41_TP * (D41_QLORA + D41_HEAD_DIM) * 2u : 0u },
		{ (void **)&state->window_edges, D41_ROWS && D41_OWN_ROWS_MIN <= r ? (uint64_t)D41_TP * D41_WINDOW_EDGE_ROWS * D41_HEAD_DIM * 2u : 0u },
		{ (void **)&state->own_c, D41_ROWS && D41_OWN_ROWS_MIN <= r ? r / D41_TP * D41_HEAD_DIM * 4u * 2u : 0u },
		{ (void **)&state->own_selected, D41_OWN_ROWS_MIN <= r ? r / D41_TP * D41_INDEX_TOPK * 4u : 0u },
		{ (void **)&state->exchange_slot, D41_ROWS && D41_OWN_ROWS_MIN <= r ? r * 4u : 0u },
		{ (void **)&state->exchange_slot_count, D41_ROWS ? D41_TP * 4u : 0u },
		{ (void **)&state->route_output_row, D41_ROWS && D41_OWN_ROWS_MIN <= r ? routes * 4u : 0u },
		{ (void **)&state->exchange_count, D41_ROWS ? sizeof(D41Counts) : 0u },
		{ (void **)&state->exchange_counts, D41_ROWS ? D41_TP * sizeof(D41Counts) : 0u },
		{ (void **)&state->exchange_totals, D41_ROWS ? sizeof(D41Totals) : 0u },
		{ (void **)&state->exchange_quota, D41_ROWS ? D41_BACKUP_COPIES * D41_EXPERTS * sizeof(uint16_t) : 0u },
		{ (void **)&state->o_b_all, !D41_ROWS && D41_OWN_ROWS_MIN <= r ? D41_LAYERS * D41_TP * D41_HIDDEN * D41_WO_A_ROWS : 0u },
		{ (void **)&state->o_b_all_scale, !D41_ROWS && D41_OWN_ROWS_MIN <= r ? D41_LAYERS * D41_TP * D41_HIDDEN * (D41_WO_A_ROWS / D41_FP8_BLOCK) : 0u },
		{ (void **)&state->mx.codes, D41_MX_MIN_ROWS <= r ? r * D41_MX_WIDTH : 0u },
		{ (void **)&state->mx.scales, D41_MX_MIN_ROWS <= r ? r * D41_MX_WIDTH / D41_FP8_BLOCK : 0u },
		{ (void **)&state->x, r * D41_HIDDEN * 2u }, { (void **)&state->xq, r * D41_HIDDEN * 2u },
		{ (void **)&state->kv, r * D41_HEAD_DIM * 2u }, { (void **)&state->window_kv, r * D41_HEAD_DIM * 2u },
		{ (void **)&state->mixes, (r < 64u ? 5u * r : (5u * 64u > r ? 5u * 64u : r)) * LM_HC_SINKHORN_PARTIALS(D41K_HC) * 4u },
		{ (void **)&state->mix_counters, r * 4u }, { (void **)&state->route_counters, 4u },
		{ (void **)&state->pre_attn, r * D41K_HC * 4u }, { (void **)&state->post_attn, r * D41K_HC * 4u }, { (void **)&state->comb_attn, r * 16u * 4u },
		{ (void **)&state->post_ffn, r * D41K_HC * 4u }, { (void **)&state->comb_ffn, r * 16u * 4u },
		{ (void **)&state->pre_head, r * D41K_HC * 4u }, { (void **)&state->pre_init, r * D41K_HC * 4u },
		{ (void **)&state->c_kv, r * D41_HEAD_DIM * 4u }, { (void **)&state->c_score, r * D41_HEAD_DIM * 4u },
		{ (void **)&state->c_latent, r * D41_HEAD_DIM * 2u }, { (void **)&state->c_latent_store, r * D41_HEAD_DIM * 2u },
		{ (void **)&state->emit_row, r * 4u }, { (void **)&state->bound_ratio2, r * 4u }, { (void **)&state->bound_ratio1, r * 4u },
		{ (void **)&state->rope_sc_full, r * D41K_ROPE_PAIRS * sizeof(D41Float2) }, { (void **)&state->rope_sc_compress, r * D41K_ROPE_PAIRS * sizeof(D41Float2) },
		{ (void **)&state->length_ratio2, s * 4u }, { (void **)&state->length_ratio1, s * 4u },
		{ (void **)&state->fork_ratio2, r * 4u }, { (void **)&state->offset_ratio2, r * 4u },
		{ (void **)&state->row_lane, r * 4u }, { (void **)&state->row_ordinal, r * 4u }, { (void **)&state->tail_row_begin, 2u * 4u },
		{ (void **)&state->wave_row_indices, r * 4u },
		{ (void **)&state->selected, r * D41_INDEX_TOPK * 4u },
		{ (void **)&state->block_mask, r * state->local_block_stride },
		{ (void **)&state->verify_window, (uint64_t)D41_LAYERS * D41_VERIFY_ROWS * D41_HEAD_DIM * 2u },
		{ (void **)&state->verify_c_kv, (uint64_t)D41_PAIR_CACHES * D41_VERIFY_ROWS * D41_HEAD_DIM * 4u },
		{ (void **)&state->verify_c_score, (uint64_t)D41_PAIR_CACHES * D41_VERIFY_ROWS * D41_HEAD_DIM * 4u },
		{ (void **)&state->landing, exchanged * SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(state->max_positions, 1u) * D41_HIDDEN * 2u },
		{ (void **)&state->ring_send, spread_only * (uint64_t)D41_RING_LANDING_ROWS * D41_HIDDEN * 2u },
		{ (void **)&state->ring_landing, exchanged * D41_RING_LANDING_ROWS * D41_HIDDEN * 2u },
		{ (void **)&state->gather_plan, (3u * s + 1u) * 4u },
		{ (void **)&state->split_selected, spread_only * r * D41_INDEX_TOPK * 4u },
		{ (void **)&state->split_offsets, spread_only * r * (D41_TP + 1u) * 4u },
		{ (void **)&state->attn_merged, attn_rows * D41_LOCAL_HEADS * D41_HEAD_DIM * 2u },
		{ (void **)&state->attn_gathered, exchanged * r * D41_LOCAL_HEADS * D41_HEAD_DIM * 2u },
		{ (void **)&state->partial, r * D41_HIDDEN * 2u },
#if !D41_WHOLE
		{ (void **)&state->expert_act, routes * D41_MOE_INTER * 2u },
#endif
		{ (void **)&state->moe_send, D41_TP * r * D41_MOE_ROW_ELEMENTS * 2u },
		{ (void **)&state->moe_received, D41_TP * r * D41_MOE_ROW_ELEMENTS * 2u },
		{ (void **)&state->moe_gathered, state->moe_whole != 0u ? D41_TP * (r < D41_OWN_ROWS_MIN ? r : D41_OWN_ROWS_MIN) * D41_HIDDEN * 2u :
			D41_TP * r * D41_HIDDEN_SLICE * 2u },
		{ (void **)&state->engram_ids, (D41_ENGRAM_DISK ? 0u : 1u) * r * D41_ENGRAM_COLUMNS * 8u },
		{ (void **)&state->engram_ids_next, (D41_ENGRAM_DISK ? 0u : 1u) * r * D41_ENGRAM_COLUMNS * 8u },
		{ (void **)&state->engram_slot, sparse * 2u * r * D41_ENGRAM_COLUMNS * 4u },
		{ (void **)&state->engram_counts, sparse * 2u * D41_TP * D41_TP * 4u },
		{ (void **)&state->recurrent, s * state->recurrent_bytes },
	};
	const CudaStageSlice engram_scratch[] =
	{
		{ (void **)&state->engram_embed, engram_rows * D41_HIDDEN * 2u },
		{ (void **)&state->engram_send, sparse * D41_TP * own_max * D41_ENGRAM_COLUMNS * D41K_ENGRAM_RECORD_BYTES },
		{ (void **)&state->engram_received, sparse * D41_TP * own_max * D41_ENGRAM_COLUMNS * D41K_ENGRAM_RECORD_BYTES },
		{ (void **)&state->engram_kv, r * D41_ENGRAM_KV_ROWS * 2u },
		{ (void **)&state->engram_kv_local, r * D41_ENGRAM_KV_LOCAL * 2u },
		{ (void **)&state->engram_kv_gathered, r * D41_ENGRAM_KV_ROWS * 2u },
	};
	const CudaStageSlice attn_scratch[] =
	{
		{ (void **)&state->q_latent, r * D41_QLORA * 2u },
		{ (void **)&state->qrq, r * D41_QLORA * 2u },
		{ (void **)&state->q_local, attn_rows * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) * 2u },
		{ (void **)&state->q_gathered, q_gathered_bytes },
		{ (void **)&state->idx_key, r * D41_INDEX_DIM * 2u },
		{ (void **)&state->idx_pack_local, r * D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM * 2u },
		{ (void **)&state->idx_query, r * D41_INDEX_HEADS * D41_INDEX_DIM * 2u },
		{ (void **)&state->idx_w_full, r * D41_INDEX_HEADS * 2u },
		{ (void **)&state->local_scores, scored * state->local_score_stride * 4u },
		{ (void **)&state->topk_values, state->topk_entries * 4u },
		{ (void **)&state->topk_positions, state->topk_entries * 4u },
		{ (void **)&state->local_selected, r * D41_INDEX_TOPK * 4u },
		{ (void **)&state->candidates, r * D41_INDEX_TOPK * 8u },
		{ (void **)&state->candidates_gathered, exchanged * r * D41_INDEX_TOPK * 8u },
		{ (void **)&state->block_scores, scored * state->local_block_stride * 4u },
		{ (void **)&state->block_local_selected, r * state->local_block_keep * 4u },
		{ (void **)&state->block_candidates, spread_only * r * state->local_block_keep * 8u },
		{ (void **)&state->block_gathered, exchanged * D41_SELECTION_CHUNK * state->local_block_keep * 8u },
		{ (void **)&state->block_selected, spread_only * D41_SELECTION_CHUNK * state->global_block_keep * 4u },
		{ (void **)&state->records_send, exchanged * destination },
		{ (void **)&state->records_received, (D41_WHOLE ? 1u : D41_TP) * destination },
		{ (void **)&state->wo_a_group, (D41_WHOLE ? 1u : 0u) * r * D41_GROUP_ROWS * 2u },
		{ (void **)&state->group_input, group_input_bytes },
		{ (void **)&state->wo_a_out, r * D41_WO_A_ROWS * 2u },
	};
	const CudaStageSlice moe_scratch[] =
	{
		{ (void **)&state->router_logits, r * D41_EXPERTS * 4u },
		{ (void **)&state->route_weight, routes * 4u },
		{ (void **)&state->packed_weight, routes * 4u },
		{ (void **)&state->route_expert, routes * 4u },
		{ (void **)&state->route_global, state->moe_whole != 0u ? routes * 4u : 0u },
		{ (void **)&state->group_row_offset, (D41_EXPERTS + 1u) * 4u },
		{ (void **)&state->route_packed_row, routes * 4u },
		{ (void **)&state->route_source_token, routes * 4u },
		{ (void **)&state->tile_prefix_up, (D41_EXPERTS + 1u) * 4u },
		{ (void **)&state->tile_prefix_down, (D41_EXPERTS + 1u) * 4u },
		{ (void **)&state->expert_gate_up, state->moe_whole != 0u ? 0u : routes * 2u * D41_EXPERT_SLICE * 2u },
#if D41_WHOLE
		{ (void **)&state->expert_act, routes * D41_MOE_INTER * 2u },
#endif
		{ (void **)&state->expert_slice, routes * (state->moe_whole != 0u ? D41_HIDDEN : D41_HIDDEN_SLICE) * 2u },
		{ (void **)&state->moe_final, r * (state->moe_whole != 0u ? D41_HIDDEN : D41_HIDDEN_SLICE) * 2u },
		{ (void **)&state->shared_gate, r * D41_MOE_INTER * 2u },
		{ (void **)&state->shared_up, r * D41_MOE_INTER * 2u },
		{ (void **)&state->shared_act, r * D41_MOE_INTER * 2u },
		{ (void **)&state->shared_out, r * D41_HIDDEN * 2u },
	};
	const uint64_t align = CUDA_STAGE_SLICE_ALIGNMENT;
	const uint64_t prefix = (CUDA_STAGE_PLACE(persistent, base) + align - 1u) & ~(align - 1u);
	uint8_t *overlay = base != 0 ? base + prefix : 0;
	const uint64_t engram_bytes = CUDA_STAGE_PLACE(engram_scratch, overlay);
	const uint64_t attn_bytes = CUDA_STAGE_PLACE(attn_scratch, overlay);
	const uint64_t moe_bytes = CUDA_STAGE_PLACE(moe_scratch, overlay);
	uint64_t peak = engram_bytes > attn_bytes ? engram_bytes : attn_bytes;
	if ( moe_bytes > peak )
		peak = moe_bytes;
	return prefix + peak;
}

static SparkStatus D41ReadFile(const char *path, uint64_t offset, void *target, uint64_t bytes)
{
	FILE *file = fopen(path, "rb");
	SparkStatus status = SPARK_STATUS_OK;
	if ( file == 0 )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	if ( fseeko(file, (off_t)offset, SEEK_SET) != 0 || fread(target, 1u, (size_t)bytes, file) != bytes )
		status = SPARK_STATUS_IO_ERROR;
	fclose(file);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static uint64_t D41FileBytes(const char *path)
{
	FILE *file = fopen(path, "rb");
	uint64_t bytes = 0u;
	if ( file == 0 )
		return 0u;
	if ( fseeko(file, 0, SEEK_END) == 0 )
		bytes = (uint64_t)ftello(file);
	fclose(file);
	return bytes;
}

static void D41Sibling(const char *pack_path, const char *name, char *out, size_t capacity)
{
	const char *slash = strrchr(pack_path, '/');
	const int prefix = slash != 0 ? (int)(slash - pack_path) : 1;
	snprintf(out, capacity, "%.*s/%s", prefix, slash != 0 ? pack_path : ".", name);
}

static uint32_t D41BackupRank(uint32_t copy, uint32_t owner, uint32_t slot)
{
	return copy == 0u ? (owner + 1u + slot % (D41_TP > 1u ? D41_TP - 1u : 1u)) % D41_TP :
		(owner + D41_TP / 2u + slot % (D41_TP > 1u ? D41_TP / 2u : 1u)) % D41_TP;
}

static uint32_t D41BackupPlaces(D41ModelState *state, const uint8_t *owner, const uint8_t *slot, uint8_t *backup, uint8_t *group)
{
	const uint64_t table = (uint64_t)D41_LAYERS * D41_EXPERTS;
	const uint64_t backup_bytes = (uint64_t)D41_BACKUP_COPIES * table;
	const uint32_t me = state->header.tp_rank;
	state->owner_host = (uint8_t *)malloc((2u + D41_BACKUP_COPIES) * table);
	state->expert_at_host = (uint16_t *)malloc((uint64_t)D41_LAYERS * D41_TP * D41_LOCAL_EXPERTS * sizeof(uint16_t));
	if ( state->owner_host == 0 || state->expert_at_host == 0 )
		return 0u;
	state->backup_host = state->owner_host + table;
	state->group_host = state->owner_host + (1u + D41_BACKUP_COPIES) * table;
	for ( uint32_t layer = 0u; layer < D41_LAYERS; ++layer )
	{
		const uint64_t base = (uint64_t)layer * D41_EXPERTS;
		uint16_t *at = state->expert_at_host + (uint64_t)layer * D41_TP * D41_LOCAL_EXPERTS;
		uint8_t *layer_backup = backup + (uint64_t)layer * D41_BACKUP_COPIES * D41_EXPERTS;
		uint32_t placed[D41_BACKUP_COPIES][D41_TP], held[D41_EXPERTS];
		const uint32_t copies = D41HasBackupLayer(layer) != 0u ? D41BackupCopies(layer) : 0u;
		memset(placed, 0, sizeof(placed));
		for ( uint32_t expert = 0u; expert < D41_EXPERTS; ++expert )
		{
			at[owner[base + expert] * D41_LOCAL_EXPERTS + slot[base + expert]] = (uint16_t)expert;
			held[expert] = D41_HELD_EXPERTS;
			for ( uint32_t copy = 0u; copy < D41_BACKUP_COPIES; ++copy )
				layer_backup[copy * D41_EXPERTS + expert] = copy < copies ? (uint8_t)D41BackupRank(copy, owner[base + expert], slot[base + expert]) :
					(uint8_t)UINT8_MAX;
		}
		for ( uint32_t copy = 0u; copy < copies; ++copy )
			for ( uint32_t home = 0u; home < D41_TP; ++home )
				for ( uint32_t index = 0u; index < D41_LOCAL_EXPERTS; ++index )
				{
					const uint32_t expert = at[home * D41_LOCAL_EXPERTS + index], holder = layer_backup[copy * D41_EXPERTS + expert];
					if ( holder >= D41_TP || holder == home || placed[copy][holder] >= D41_LOCAL_EXPERTS ||
						(copy != 0u && holder == layer_backup[expert]) )
						return 0u;
					if ( holder == me )
						held[expert] = D41_LOCAL_EXPERTS + copy * D41_LOCAL_EXPERTS + placed[copy][holder];
					placed[copy][holder]++;
				}
		for ( uint32_t expert = 0u; expert < D41_EXPERTS; ++expert )
			group[base + expert] = owner[base + expert] == me ? slot[base + expert] : (uint8_t)held[expert];
	}
	memcpy(state->owner_host, owner, table);
	memcpy(state->backup_host, backup, backup_bytes);
	memcpy(state->group_host, group, table);
	return 1u;
}

static SparkStatus D41OpenExpertPlacement(D41ModelState *state, const char *pack_path)
{
	const uint64_t table = (uint64_t)D41_LAYERS * D41_EXPERTS;
	const uint64_t maps_bytes = (3u + D41_BACKUP_COPIES) * table;
	uint16_t *ids = (uint16_t *)malloc(table * sizeof(uint16_t));
	uint8_t *maps = (uint8_t *)calloc(maps_bytes, 1u);
	uint32_t head[5], placed = (state->header.flags & SPARK_DSV41_FLASH_STAGEPACK_FLAG_PLACED_EXPERTS) != 0u ? 1u : 0u, valid = 1u;
	char path[1024];
	SparkStatus status = SPARK_STATUS_OK;
	if ( ids == 0 || maps == 0 )
	{
		free(ids);
		free(maps);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for ( uint64_t index = 0u; index < table; ++index )
		ids[index] = (uint16_t)(index % D41_EXPERTS);
	D41Sibling(pack_path, "expert_placement.bin", path, sizeof(path));
	if ( placed != 0u && (D41ReadFile(path, 0u, head, sizeof(head)) != SPARK_STATUS_OK || head[0] != SPARK_DSV41_FLASH_EXPERT_PLACEMENT_MAGIC ||
		head[1] != 1u || head[2] != D41_LAYERS || head[3] != D41_TP || head[4] != D41_LOCAL_EXPERTS ||
		D41ReadFile(path, sizeof(head), ids, table * sizeof(uint16_t)) != SPARK_STATUS_OK) )
		valid = 0u;
	for ( uint32_t layer = 0u; layer < D41_LAYERS && valid != 0u; ++layer )
		for ( uint32_t index = 0u; index < D41_EXPERTS; ++index )
		{
			const uint32_t expert = ids[(uint64_t)layer * D41_EXPERTS + index];
			uint8_t *owner = maps + (uint64_t)layer * D41_EXPERTS, *slot = maps + table + (uint64_t)layer * D41_EXPERTS;
			if ( expert >= D41_EXPERTS || owner[expert] != 0u )
			{
				valid = 0u;
				break;
			}
			owner[expert] = (uint8_t)(index / D41_LOCAL_EXPERTS + 1u);
			slot[expert] = (uint8_t)(index % D41_LOCAL_EXPERTS);
		}
	for ( uint64_t index = 0u; index < table; ++index )
		maps[index] = (uint8_t)(maps[index] - 1u);
	free(ids);
	if ( valid != 0u )
		valid = D41BackupPlaces(state, maps, maps + table, maps + 2u * table, maps + (2u + D41_BACKUP_COPIES) * table);
	if ( valid == 0u )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: %s does not place every expert of every layer on one of %u ranks, %u a rank (tools/dsv41_flash_expert_placement.py)\n",
			path, D41_TP, D41_LOCAL_EXPERTS);
		free(maps);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if ( SparkGpuMalloc((void **)&state->expert_owner, maps_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->expert_owner, maps, maps_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	state->expert_slot = state->expert_owner + table;
	state->expert_backup = state->expert_owner + 2u * table;
	state->expert_group = state->expert_owner + (2u + D41_BACKUP_COPIES) * table;
	free(maps);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus D41OpenEngramTables(D41ModelState *state, const char *pack_path)
{
	char path[1024];
	uint32_t head[5];
	uint64_t rows[2];
	int64_t numbers[8 + 48 + 48];
	const size_t map_bytes = D41_VOCAB * sizeof(int32_t);
	const size_t mul_bytes = D41_ENGRAM_MULTIPLIERS * sizeof(int64_t);
	const size_t col_bytes = D41_ENGRAM_COLUMNS * sizeof(int64_t);
	D41Sibling(pack_path, "engram_tables.bin", path, sizeof(path));
	if ( D41ReadFile(path, 0u, head, sizeof(head)) != SPARK_STATUS_OK || head[0] != D41_ENGRAM_TABLES_MAGIC || head[1] != 1u ||
		head[2] != D41_VOCAB || head[3] != D41_ENGRAM_COLUMNS ||
		D41ReadFile(path, sizeof(head), rows, sizeof(rows)) != SPARK_STATUS_OK ||
		D41ReadFile(path, sizeof(head) + sizeof(rows), numbers, sizeof(numbers)) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: %s is not the engram hash table file (tools/dsv41_flash_engram_tables.py)\n", path);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	state->engram_pad = (int32_t)head[4];
	int32_t *map = (int32_t *)malloc(map_bytes);
	if ( map == 0 || D41ReadFile(path, sizeof(head) + sizeof(rows) + sizeof(numbers), map, map_bytes) != SPARK_STATUS_OK )
	{
		free(map);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if ( SparkGpuMalloc((void **)&state->token_map, map_bytes) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->token_map, map, map_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
	{
		free(map);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	free(map);
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		D41Engram *engram = &state->engram[which];
		const uint64_t part = (rows[which] + D41_TP - 1u) / D41_TP;
		const uint64_t first = (uint64_t)state->base.tp_rank * part;
		engram->part = part;
		engram->table_rows = rows[which];
		engram->first_row = first;
		engram->local_rows = first >= rows[which] ? 0u : (rows[which] - first < part ? rows[which] - first : part);
		if ( SparkGpuMalloc((void **)&engram->multipliers, mul_bytes) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&engram->primes, col_bytes) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&engram->offsets, col_bytes) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(engram->multipliers, numbers + which * D41_ENGRAM_MULTIPLIERS, mul_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(engram->primes, numbers + 8u + which * D41_ENGRAM_COLUMNS, col_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(engram->offsets, numbers + 56u + which * D41_ENGRAM_COLUMNS, col_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41OpenEngramShard(D41ModelState *state, const char *pack_path)
{
	char sha_path[1100];
	FILE *file;
	D41PackHeader header;
	D41Sibling(pack_path, "engram.spengram", state->engram_path, sizeof(state->engram_path));
	snprintf(sha_path, sizeof(sha_path), "%s.digest", state->engram_path);
	state->engram_bytes = D41FileBytes(state->engram_path);
	file = fopen(sha_path, "rb");
	memset(state->engram_sha256, 0, sizeof(state->engram_sha256));
	if ( file != 0 )
	{
		if ( fread(state->engram_sha256, 1u, SPARK_SHA256_HEX_BYTES - 1u, file) != SPARK_SHA256_HEX_BYTES - 1u )
			state->engram_sha256[0] = 0;
		fclose(file);
	}
	memset(&header, 0, sizeof(header));
	if ( state->engram_bytes == 0u || strlen(state->engram_sha256) != 64u ||
		D41ReadFile(state->engram_path, 0u, &header, sizeof(header)) != SPARK_STATUS_OK || header.magic != 0x31474544u )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: the engram shard %s (with its .digest) is missing or not an engram shard\n", state->engram_path);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	const int32_t check = SparkDsv41FlashEngramHeaderCheck(&header, &state->header, state->base.tp_rank, state->engram_bytes);
	if ( check != 0 || D41ReadFile(state->engram_path, header.directory_offset, state->engram_entries, sizeof(state->engram_entries)) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: the engram shard %s is not this rank's (%u of %u) shard of the rank pack's checkpoint "
			"(check %d; shard: format %u, rank %u of %u, %u tensors)\n", state->engram_path, state->base.tp_rank, D41_TP, check, header.format_version, header.tp_rank,
			header.tp_degree, header.tensor_count);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	uint32_t at = 0u;
	if ( SparkDsv41FlashEngramDirectoryCheck(state->engram_entries, state->engram_bytes, &at) != 0 )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: engram shard %s entry %u has the wrong kind, layer, codec, shape or bytes\n", state->engram_path, at);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static void D41StageRelease(void *model)
{
	D41ModelState *state = (D41ModelState *)model;
	if ( state->engram_pack != 0 )
		SparkWeightdLazyPackDestroy(state->engram_pack);
	if ( state->engram_ahead.started != 0u )
	{
		pthread_mutex_lock(&state->engram_ahead.lock);
		state->engram_ahead.stop = 1u;
		pthread_cond_signal(&state->engram_ahead.wake);
		pthread_mutex_unlock(&state->engram_ahead.lock);
		pthread_join(state->engram_ahead.thread, 0);
		pthread_cond_destroy(&state->engram_ahead.done);
		pthread_cond_destroy(&state->engram_ahead.wake);
		pthread_mutex_destroy(&state->engram_ahead.lock);
	}
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		SparkRowFileClose(state->engram_file[which]);
		if ( state->engram_ahead_ids_host[which] != 0 )
			(void)SparkGpuFreeHost(state->engram_ahead_ids_host[which]);
		if ( state->engram_ahead_rows_host[which] != 0 )
			(void)SparkGpuFreeHost(state->engram_ahead_rows_host[which]);
	}
	if ( state->engram_ids_host != 0 )
		(void)SparkGpuFreeHost(state->engram_ids_host);
	if ( state->engram_rows_host != 0 )
		(void)SparkGpuFreeHost(state->engram_rows_host);
	if ( state->engram_resident != 0 )
		(void)SparkGpuFree(state->engram_resident);
	free(state->engram_calls);
	if ( state->host_error != 0 )
		(void)SparkGpuFreeHost(state->host_error);
	if ( state->exchange_counts_host != 0 )
		(void)SparkGpuFreeHost(state->exchange_counts_host);
	if ( state->exchange_totals_host != 0 )
		(void)SparkGpuFreeHost(state->exchange_totals_host);
	if ( state->counts_ready != 0 )
		(void)SparkGpuEventDestroy(state->counts_ready);
	if ( state->backup_cells != 0 )
		(void)SparkGpuFree(state->backup_cells);
	free(state->owner_host);
	free(state->expert_at_host);
	if ( state->shared_join != 0 )
		(void)SparkGpuEventDestroy(state->shared_join);
	if ( state->shared_fork != 0 )
		(void)SparkGpuEventDestroy(state->shared_fork);
	if ( state->shared_stream != 0 )
		(void)SparkGpuStreamDestroy(state->shared_stream);
	if ( state->expert_owner != 0 )
		(void)SparkGpuFree(state->expert_owner);
	if ( state->fp8_side != 0 )
		(void)SparkGpuFree(state->fp8_side);
	if ( state->cells != 0 )
		(void)SparkGpuFree(state->cells);
	(void)SparkGpuFree(state->token_map);
	(void)SparkGpuFree(state->full_frequency);
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		(void)SparkGpuFree(state->engram[which].multipliers);
		(void)SparkGpuFree(state->engram[which].primes);
		(void)SparkGpuFree(state->engram[which].offsets);
	}
	if ( state->dump != 0 )
		fclose(state->dump);
	free(state->dump_streams);
	free(state->dump_routes);
	free(state->dump_weights);
	free(state->entries);
}

static const CudaStageKvViewDesc kD41KvDescs[4] =
{
	{ 0u, 3u, 0u, D41_RATIO2_PAGE_SLOTS, D41_RATIO2_PAGE_BYTES, D41_SLOT_BYTES, 0u, offsetof(D41ModelState, latent_views), 0 },
	{ 1u, 1u, 3u, D41_RATIO1_PAGE_SLOTS, D41_RATIO1_PAGE_BYTES, D41_SLOT_BYTES, 0u, offsetof(D41ModelState, latent_views), 0 },
	{ 0u, 3u, 0u, D41_RATIO2_PAGE_SLOTS, D41_RATIO2_PAGE_BYTES, D41_SLOT_BYTES, D41_HEAD_DIM * sizeof(uint16_t), offsetof(D41ModelState, index_views), 0 },
	{ 1u, 1u, 3u, D41_RATIO1_PAGE_SLOTS, D41_RATIO1_PAGE_BYTES, D41_SLOT_BYTES, D41_HEAD_DIM * sizeof(uint16_t), offsetof(D41ModelState, index_views), 0 }
};

static SparkStatus D41StageUpload(void *model);

static const SparkGpuStageSpec kD41StageSpec =
{
	"sparkpipe_dsv41_flash",
	"DSV41-STATE",
	0,
	D41_TP,
	D41_HIDDEN,
	D41_VOCAB,
	D41_LAYERS,
	D41_EPS,
	0u,
	0u,
	0u,
	(uint32_t)sizeof(D41ModelState),
	SPARK_STATUS_UNSUPPORTED,
	kD41KvDescs,
	(uint32_t)CUDA_STAGE_ARRAY_LEN(kD41KvDescs),
	D41StageAccepts,
	0,
	0,
	0,
	D41StagePlan,
	0,
	0,
	0,
	0,
	0,
	0,
	D41StageUpload,
	D41StageRelease,
	D41StageRecurrentParts,
	D41StageReportFields,
	0,
	0,
	0,
	0,
	0
};

static SparkStatus D41StageConfigure(D41ModelState *state, const SparkStageRunnerConfiguration *configuration, SparkStageRunnerModelGeometry *geometry)
{
	uint64_t pack_bytes;
	SparkStatus status;
	state->configuration = configuration;
	state->context_slots = configuration->max_active_sequence_count;
	state->max_positions = configuration->kv_pages_per_sequence * D41_PAGE_TOKENS;
#ifdef DEBUG
	if ( getenv("SPARK_DSV41_FLASH_LAYER_DUMP") != 0 )
	{
		state->dump = fopen(getenv("SPARK_DSV41_FLASH_LAYER_DUMP"), "wb");
		state->dump_streams = (uint16_t *)malloc((size_t)state->base.max_rows * D41K_HC * D41_HIDDEN * sizeof(uint16_t));
		state->dump_routes = (uint32_t *)malloc((size_t)state->base.max_rows * D41_TOPK * sizeof(uint32_t));
		state->dump_weights = (float *)malloc((size_t)state->base.max_rows * D41_TOPK * sizeof(float));
		if ( state->dump == 0 || state->dump_streams == 0 || state->dump_routes == 0 || state->dump_weights == 0 )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fprintf(stderr, "sparkpipe_dsv41_flash: this rank dumps every layer's streams and routes to %s (debug; graphs off)\n",
			getenv("SPARK_DSV41_FLASH_LAYER_DUMP"));
	}
#endif
	pack_bytes = D41FileBytes(configuration->rank_pack_path);
	status = D41ReadFile(configuration->rank_pack_path, 0u, &state->header, sizeof(state->header));
	if ( status != SPARK_STATUS_OK || state->header.magic != SPARK_DSV41_FLASH_STAGEPACK_MAGIC ||
		state->header.format_version != SPARK_DSV41_FLASH_STAGEPACK_FORMAT_VERSION || state->header.tp_degree != D41_TP ||
		state->header.tp_rank != configuration->tp_rank || state->header.hidden_dimension != D41_HIDDEN || state->header.layer_count != D41_LAYERS ||
		state->header.vocab_count != D41_VOCAB || state->header.file_bytes != pack_bytes || state->header.tensor_count == 0u ||
		state->header.header_bytes != sizeof(state->header) || state->header.directory_entry_bytes != sizeof(D41PackEntry) ||
		state->header.codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION || (state->header.flags & ~SPARK_DSV41_FLASH_STAGEPACK_KNOWN_FLAGS) != 0u ||
		state->header.stage_count != 1u || state->header.stage_index != 0u || state->header.first_layer_index != 0u ||
		state->header.total_layer_count != D41_LAYERS || state->header.routed_expert_count != D41_EXPERTS ||
		state->header.linear_weight_codec != SPARK_WEIGHT_CODEC_FP8_E4M3 || state->header.expert_weight_codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1 ||
		state->header.directory_offset < state->header.header_bytes || state->header.directory_offset > pack_bytes ||
		state->header.tensor_count > (pack_bytes - state->header.directory_offset) / sizeof(D41PackEntry) )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: %s is not this rank's DSV4.1 stage pack for %u ranks of format %u (expert slices)\n",
			configuration->rank_pack_path, D41_TP, SPARK_DSV41_FLASH_STAGEPACK_FORMAT_VERSION);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	state->moe_whole = (state->header.flags & SPARK_DSV41_FLASH_STAGEPACK_FLAG_WHOLE_EXPERTS) != 0u ? 1u : 0u;
	if ( state->moe_whole != 0u && !D41_WHOLE )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: %s gives this rank whole experts; a %u-rank build that shards the context runs expert slices\n",
			configuration->rank_pack_path, D41_TP);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	if ( SparkDsv41FlashStagePackIdentityCheck(&state->header, DSV41_FLASH_CONTRACT_SHA256) != 0 )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: %s was not packed from this build's contract (%s) or carries no model revision or source identity (check %d)\n",
			configuration->rank_pack_path, DSV41_FLASH_CONTRACT_SHA256, SparkDsv41FlashStagePackIdentityCheck(&state->header, DSV41_FLASH_CONTRACT_SHA256));
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	state->entries = (D41PackEntry *)malloc((size_t)state->header.tensor_count * sizeof(D41PackEntry));
	if ( state->entries == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = D41ReadFile(configuration->rank_pack_path, state->header.directory_offset, state->entries,
		(uint64_t)state->header.tensor_count * sizeof(D41PackEntry));
	if ( status == SPARK_STATUS_OK )
		status = D41PackDirectoryCheck(state, configuration->rank_pack_path);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = D41OpenEngramTables(state, configuration->rank_pack_path);
	if ( status == SPARK_STATUS_OK )
		status = D41OpenEngramShard(state, configuration->rank_pack_path);
	if ( status == SPARK_STATUS_OK )
		status = D41OpenExpertPlacement(state, configuration->rank_pack_path);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkGpuMalloc((void **)&state->full_frequency, 2u * D41K_ROPE_PAIRS * sizeof(float)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->compress_frequency = state->full_frequency + D41K_ROPE_PAIRS;
	status = D41Frequencies(state->full_frequency);
	if ( status != SPARK_STATUS_OK )
		return status;
	D41SharedSlice(state->base.tp_rank, &state->shared_first, &state->shared_width);
	state->shard.degree = D41_KV_TP;
	state->shard.rank = D41_KV_RANK(state);
	state->shard.grain = D41_GRAIN;
	state->local_score_stride = ((SparkKvShardGatherKeys(state->shard, state->max_positions) + 63u) / 64u) * 64u;
	state->select_rows = state->base.max_rows;
	if ( D41_WHOLE && (uint64_t)state->select_rows * state->local_score_stride * sizeof(float) > D41_SELECT_BYTES )
		state->select_rows = (uint32_t)(D41_SELECT_BYTES / ((uint64_t)state->local_score_stride * sizeof(float)));
	if ( state->select_rows == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->global_score_stride = ((state->max_positions + 63u) / 64u) * 64u;
	state->candidate_blocks = state->max_positions > D41_CANDIDATE_ROWS ? 1u : 0u;
	if ( state->candidate_blocks != 0u )
	{
		state->local_block_stride = ((state->local_score_stride / D41_GRAIN + 63u) / 64u) * 64u;
		state->global_block_stride = (((state->max_positions + D41_GRAIN - 1u) / D41_GRAIN + 63u) / 64u) * 64u;
		state->local_block_keep = state->local_block_stride < D41_CANDIDATE_BLOCKS ? state->local_block_stride : D41_CANDIDATE_BLOCKS;
		state->global_block_keep = state->global_block_stride < D41_CANDIDATE_BLOCKS ? state->global_block_stride : D41_CANDIDATE_BLOCKS;
		state->block_round_parts = 1u;
		while ( state->local_block_keep * (uint32_t)(sizeof(D41U32x2) / sizeof(uint16_t)) / state->block_round_parts > D41_HIDDEN )
			state->block_round_parts *= 2u;
	}
	{
		const uint64_t local = (uint64_t)state->select_rows * LmTopkExactCandidateEntries(state->local_score_stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK);
		const uint64_t local_blocks = state->candidate_blocks != 0u ?
			(uint64_t)state->select_rows * LmTopkExactCandidateEntries(state->local_block_stride, state->local_block_keep, LM_TOPK_EXACT_CHUNK) : 0u;
		state->topk_entries = 2u * (local > local_blocks ? local : local_blocks);
	}
	state->ring_bytes = (uint64_t)D41_LAYERS * D41_RING_ROWS * D41_HEAD_DIM * sizeof(uint16_t);
	state->compressor_bytes = 3u * 2u * D41_HEAD_DIM * sizeof(float);
	state->history_bytes = 4u * sizeof(int32_t);
	state->recurrent_bytes = (state->ring_bytes + state->compressor_bytes + state->history_bytes + 255u) & ~255ull;
	state->base.arena_bytes = D41StagePlan(state, 0, 0u);
	if ( state->base.arena_bytes > configuration->state_budget_bytes )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: rank state %llu bytes is over the %llu-byte budget (rows %u, slots %u, positions %u)\n",
			(unsigned long long)state->base.arena_bytes, (unsigned long long)configuration->state_budget_bytes, state->base.max_rows, state->base.slots,
			state->max_positions);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	{
		const D41PackEntry *embed = D41Find(state, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EMBEDDING, SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER);
		const D41PackEntry *norm = D41Find(state, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_FINAL_NORM, SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER);
		const D41PackEntry *head = D41Find(state, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_LM_HEAD, SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER);
		if ( embed == 0 || norm == 0 || head == 0 )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		geometry->hidden = D41_HIDDEN;
		geometry->vocab = D41_VOCAB;
		geometry->total_layers = D41_LAYERS;
		geometry->layer_count = D41_LAYERS;
		geometry->rms_epsilon = D41_EPS;
		geometry->pack_bytes = pack_bytes;
		geometry->embed_offset = embed->payload_offset;
		geometry->embed_bytes = embed->payload_bytes;
		geometry->embed_rows = embed->rows;
		geometry->embed_gather = D41_ROWS ? 1u : 0u;
		geometry->graph_ignores_gather = 1u;
		geometry->head_norm_offset = norm->payload_offset;
		geometry->head_norm_bytes = norm->payload_bytes;
		geometry->head_offset = head->payload_offset;
		geometry->head_bytes = head->payload_bytes;
		geometry->head_rows = head->rows;
		CudaStageKvGeometryC(kD41KvDescs, (uint32_t)CUDA_STAGE_ARRAY_LEN(kD41KvDescs), geometry);
		geometry->kv_shard = state->shard;
		geometry->recurrent_bytes = state->recurrent_bytes;
		geometry->tree_verify = 1u;
		geometry->tree_slot_grain = (D41_KV_TP > 1u ? 2u : 1u) * D41_GRAIN * D41_KV_TP;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41DenseManifest(const struct SparkWeightdManifest *manifest, void *context)
{
	(void)context;
	if ( manifest == 0 || manifest->range_count != 0u )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: the stage runner attaches the DSV4.1 packs whole (a zero-range .experts manifest)\n");
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41SliceEntry(SparkWeightdLazyPack *pack, const D41PackEntry *entry, uint32_t scale, const void **out)
{
	const uint64_t offset = scale != 0u ? entry->scale_offset : entry->payload_offset;
	const uint64_t bytes = scale != 0u ? entry->scale_bytes : entry->payload_bytes;
	if ( bytes == 0u || SparkWeightdLazyPackSlice(pack, offset, bytes, out) != SPARK_STATUS_OK || *out == 0 )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus D41Fp8SliceAt(D41ModelState *state, const D41PackEntry *entry, const void *payload, const void *scale, uint32_t row_first,
	uint32_t rows, uint32_t column_first, uint32_t columns, uint32_t widen, uint64_t *cursor, D41Fp8Linear *out)
{
	const uint32_t whole_rows = column_first == 0u && entry != 0 && columns == entry->columns ? 1u : 0u;
	const uint32_t need_wide = widen != 0u &&
		!(columns % D41_MX_TILE_K == 0u && columns <= D41_MX_WIDTH && D41_MX_MIN_ROWS <= LM_SKINNY_ROWS_WIDE) ? 1u : 0u;
	if ( entry == 0 || entry->weight_codec != SPARK_WEIGHT_CODEC_FP8_E4M3 || entry->rows % D41_FP8_BLOCK != 0u ||
		entry->columns % D41_FP8_BLOCK != 0u || rows == 0u || columns == 0u || row_first % D41_FP8_BLOCK != 0u ||
		column_first % D41_FP8_BLOCK != 0u || columns % D41_FP8_BLOCK != 0u || row_first > entry->rows || rows > entry->rows - row_first ||
		column_first > entry->columns || columns > entry->columns - column_first ||
		(state->fp8_side != 0 && (payload == 0 || scale == 0 || ((uintptr_t)payload % 16u) != 0u)) )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const uint64_t scale_bytes = (((uint64_t)rows * (columns / D41_FP8_BLOCK)) + 255u) & ~255ull;
	const uint64_t weight_bytes = whole_rows != 0u ? 0u : (((uint64_t)rows * columns) + 255u) & ~255ull;
	const uint64_t wide_bytes = need_wide != 0u ? (((uint64_t)rows * columns * sizeof(uint16_t)) + 255u) & ~255ull : 0u;
	if ( state->fp8_side != 0 )
	{
		uint8_t *row_scale = state->fp8_side + *cursor;
		uint8_t *weight = whole_rows != 0u ? (uint8_t *)0 : row_scale + scale_bytes;
		uint16_t *wide = need_wide != 0u ? (uint16_t *)(row_scale + scale_bytes + weight_bytes) : (uint16_t *)0;
		(void)D41Fp8SliceLaunchC(D41Grid1(rows), 0, (const uint8_t *)payload, (const uint8_t *)scale, weight, row_scale, wide, entry->columns, row_first, column_first, columns);
		out->scale = row_scale;
		out->weight = whole_rows != 0u ? (const uint8_t *)payload + (uint64_t)row_first * entry->columns : weight;
		out->wide = wide;
	}
	*cursor += scale_bytes + weight_bytes + wide_bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus D41Fp8SlicePack(D41ModelState *state, SparkWeightdLazyPack *pack, const D41PackEntry *entry, uint32_t row_first,
	uint32_t rows, uint32_t column_first, uint32_t columns, uint32_t widen, uint64_t *cursor, D41Fp8Linear *out)
{
	const void *payload = 0, *scale = 0;
	if ( entry == 0 || D41SliceEntry(pack, entry, 0u, &payload) != SPARK_STATUS_OK || D41SliceEntry(pack, entry, 1u, &scale) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return D41Fp8SliceAt(state, entry, payload, scale, row_first, rows, column_first, columns, widen, cursor, out);
}

static SparkStatus D41Fp8(D41ModelState *state, SparkWeightdLazyPack *pack, const D41PackEntry *entry, uint64_t *cursor, D41Fp8Linear *out)
{
	if ( entry == 0 )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return D41Fp8SlicePack(state, pack, entry, 0u, entry->rows, 0u, entry->columns, 1u, cursor, out);
}

#define D41_ENTRY(kind, layer) D41Find(state, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_##kind, layer)
#define D41_PAYLOAD(kind, layer, field) \
	do { const D41PackEntry *found = D41_ENTRY(kind, layer); const void *bound = 0; \
		if ( found == 0 || D41SliceEntry(lazy_pack, found, 0u, &bound) != SPARK_STATUS_OK ) { \
			fprintf(stderr, "sparkpipe_dsv41_flash: layer %u has no " #kind "\n", layer); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); } \
		*(const void **)&(field) = bound; } while ( 0 )
#define D41_SCALE(kind, layer, field) \
	do { const D41PackEntry *found = D41_ENTRY(kind, layer); const void *bound = 0; \
		if ( found == 0 || D41SliceEntry(lazy_pack, found, 1u, &bound) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); \
		*(const void **)&(field) = bound; } while ( 0 )
#define D41_FP8(kind, layer, field) \
	do { if ( D41Fp8(state, lazy_pack, D41_ENTRY(kind, layer), &cursor, &(field)) != SPARK_STATUS_OK ) { \
			fprintf(stderr, "sparkpipe_dsv41_flash: layer %u " #kind " is not a 32x32-block fp8 tensor\n", layer); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); } } while ( 0 )
#define D41_FP8_SLICE_EX(kind, layer, field, first_row, row_count, first_column, column_count, widen) \
	do { const D41PackEntry *found = D41_ENTRY(kind, layer); \
		if ( found == 0 || D41Fp8SlicePack(state, lazy_pack, found, first_row, row_count == 0u ? found->rows : row_count, first_column, \
			column_count == 0u ? found->columns : column_count, widen, &cursor, &(field)) != SPARK_STATUS_OK ) { \
			fprintf(stderr, "sparkpipe_dsv41_flash: layer %u " #kind " has no 32x32-block fp8 slice for this rank\n", layer); \
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); } } while ( 0 )
#define D41_FP8_NARROW(kind, layer, field, first_row, row_count, first_column, column_count) \
	D41_FP8_SLICE_EX(kind, layer, field, first_row, row_count, first_column, column_count, 0u)
#define D41_FP8_SLICE(kind, layer, field, first_row, row_count, first_column, column_count) \
	D41_FP8_SLICE_EX(kind, layer, field, first_row, row_count, first_column, column_count, 1u)

static SparkStatus D41BindLayers(D41ModelState *state, SparkWeightdLazyPack *lazy_pack, uint64_t *side_bytes)
{
	uint64_t cursor = 0u;
	for ( uint32_t index = 0u; index < D41_LAYERS; ++index )
	{
		D41Layer *layer = &state->layers[index];
		D41_PAYLOAD(ATTN_NORM, index, layer->attn_norm);
		D41_PAYLOAD(FFN_NORM, index, layer->ffn_norm);
		D41_PAYLOAD(Q_NORM, index, layer->q_norm);
		D41_PAYLOAD(KV_NORM, index, layer->kv_norm);
		D41_PAYLOAD(ATTN_SINK, index, layer->sink);
		if ( D41_ENTRY(ATTN_SINK, index)->columns != D41_HEADS )
		{
			fprintf(stderr, "sparkpipe_dsv41_flash: layer %u carries %u attention sinks, not all %u\n", index, D41_ENTRY(ATTN_SINK, index)->columns,
				D41_HEADS);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		layer->group_sink = layer->sink + (uint64_t)(D41_ATTENTION_RANK(state) / 2u) * 2u * D41_LOCAL_HEADS;
		layer->sink += (uint64_t)D41_ATTENTION_RANK(state) * D41_LOCAL_HEADS;
		D41_FP8(Q_A, index, layer->q_a);
		D41_FP8(Q_B, index, layer->q_b);
		D41_FP8(KV_A, index, layer->kv_a);
		for ( uint32_t group = 0u; group < D41_LOCAL_GROUPS; ++group )
			D41_FP8_SLICE(O_A, index, layer->o_a[group], group * D41_GROUP_ROWS, D41_GROUP_ROWS, 0u, 0u);
		D41_FP8(O_B, index, layer->o_b);
		D41_PAYLOAD(HC_ATTN_FN, index, layer->hc_attn_fn);
		D41_PAYLOAD(HC_ATTN_BASE, index, layer->hc_attn_base);
		D41_PAYLOAD(HC_ATTN_SCALE, index, layer->hc_attn_scale);
		D41_PAYLOAD(HC_FFN_FN, index, layer->hc_ffn_fn);
		D41_PAYLOAD(HC_FFN_BASE, index, layer->hc_ffn_base);
		D41_PAYLOAD(HC_FFN_SCALE, index, layer->hc_ffn_scale);
		D41_PAYLOAD(ROUTER, index, layer->router);
		D41_PAYLOAD(ROUTER_BIAS, index, layer->router_bias);
		D41_PAYLOAD(EXPERT_W13_SLICE, index, layer->e_w13);
		D41_SCALE(EXPERT_W13_SLICE, index, layer->e_w13_scale);
		D41_PAYLOAD(EXPERT_W2_SLICE, index, layer->e_w2);
		D41_SCALE(EXPERT_W2_SLICE, index, layer->e_w2_scale);
		D41_FP8_SLICE(SHARED_W1, index, layer->sh_w1, state->shared_first, state->shared_width, 0u, 0u);
		if ( D41_SHARED_ROUTED != 0u && state->moe_whole == 0u )
		{
			const uint32_t routed_sources = D41_SHARED_ROUTED != 0u ? D41_TP : 0u;
			for ( uint32_t source = 0u; source < routed_sources; ++source )
			{
				uint32_t first, width;
				D41SharedSlice(source, &first, &width);
				D41_FP8_SLICE(SHARED_W2, index, layer->sh_w2_part[source], state->base.tp_rank * D41_HIDDEN_SLICE, D41_HIDDEN_SLICE, first, width);
			}
		}
		else
			D41_FP8_SLICE(SHARED_W2, index, layer->sh_w2, 0u, 0u, state->shared_first, state->shared_width);
		D41_FP8_SLICE(SHARED_W3, index, layer->sh_w3, state->shared_first, state->shared_width, 0u, 0u);
		if ( D41_ROWS )
		{
			uint32_t split_first, split_width;
			D41SharedPart(state->base.tp_rank, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE, &split_first, &split_width);
			D41_FP8_NARROW(SHARED_W1, index, layer->sh_w1_split, split_first, split_width, 0u, 0u);
			D41_FP8_NARROW(SHARED_W3, index, layer->sh_w3_split, split_first, split_width, 0u, 0u);
			D41_FP8_NARROW(SHARED_W2, index, layer->sh_w2_split, 0u, 0u, split_first, split_width);
		}
		if ( D41KvSource(index) )
		{
			D41_PAYLOAD(COMPRESSOR_WKV, index, layer->c_wkv);
			D41_PAYLOAD(COMPRESSOR_NORM, index, layer->c_norm);
			D41_PAYLOAD(INDEXER_WK, index, layer->idx_wk);
			D41_PAYLOAD(INDEXER_K_NORM, index, layer->idx_kn);
			if ( D41Ratio(index) > 1u )
				D41_PAYLOAD(COMPRESSOR_WGATE, index, layer->c_wgate);
		}
		if ( D41Ratio(index) > 0u && D41IndexSource(index) )
		{
			D41_FP8(INDEXER_Q_B, index, layer->idx_q_b);
			D41_PAYLOAD(INDEXER_WEIGHTS_PROJ, index, layer->idx_wp);
		}
	}
	*side_bytes = cursor;
	return SPARK_STATUS_OK;
}

static SparkStatus D41EngramPlane(D41ModelState *state, const D41PackEntry *entry, uint32_t scale, uint64_t *resident, const void **out)
{
	const uint64_t offset = scale != 0u ? entry->scale_offset : entry->payload_offset;
	const uint64_t bytes = scale != 0u ? entry->scale_bytes : entry->payload_bytes;
	const uint64_t chunk = 32ull << 20;
	if ( !D41_ENGRAM_DISK )
		return D41SliceEntry(state->engram_pack, entry, scale, out);
	*out = 0;
	if ( bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( state->engram_resident != 0 )
	{
		uint8_t *bounce = (uint8_t *)malloc((size_t)(bytes < chunk ? bytes : chunk));
		uint8_t *target = state->engram_resident + *resident;
		SparkStatus status = bounce != 0 ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
		for ( uint64_t done = 0u; done < bytes && status == SPARK_STATUS_OK; done += chunk )
		{
			const uint64_t piece = bytes - done < chunk ? bytes - done : chunk;
			status = D41ReadFile(state->engram_path, offset + done, bounce, piece);
			if ( status == SPARK_STATUS_OK && SparkGpuMemcpy(target + done, bounce, (size_t)piece, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
				status = SPARK_STATUS_IO_ERROR;
		}
		free(bounce);
		if ( status != SPARK_STATUS_OK )
			SPARK_FAIL(status);
		*out = target;
	}
	*resident += (bytes + 255u) & ~255ull;
	return SPARK_STATUS_OK;
}

static SparkStatus D41BindEngram(D41ModelState *state, uint64_t *cursor, uint64_t *resident, const SparkStageRunnerConfiguration *configuration)
{
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		const D41PackEntry *embed = &state->engram_entries[which * 4u], *wkv = &state->engram_entries[which * 4u + 1u];
		const D41PackEntry *q = &state->engram_entries[which * 4u + 2u], *k = &state->engram_entries[which * 4u + 3u];
		D41Engram *engram = &state->engram[which];
		const void *bound = 0, *wkv_payload = 0, *wkv_scale = 0;
		if ( embed->rows != engram->local_rows || embed->columns != D41_ENGRAM_HEAD_DIM || wkv->rows != D41_ENGRAM_KV_ROWS ||
			wkv->columns != D41_ENGRAM_EMBED || q->rows != D41K_HC || q->columns != D41_HIDDEN )
		{
			fprintf(stderr, "sparkpipe_dsv41_flash: engram shard layer %u holds %u rows of %u, expected %llu of %u\n", which == 0u ? 1u : 14u,
				embed->rows, embed->columns, (unsigned long long)engram->local_rows, D41_ENGRAM_HEAD_DIM);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		if ( !D41_ENGRAM_DISK )
		{
			if ( D41SliceEntry(state->engram_pack, embed, 0u, &bound) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			engram->payload = (const uint8_t *)bound;
		}
		else if ( embed->payload_bytes != (uint64_t)embed->rows * D41_ENGRAM_HEAD_DIM )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		if ( D41EngramPlane(state, embed, 1u, resident, &bound) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		engram->scale = (const uint8_t *)bound;
		if ( D41EngramPlane(state, q, 0u, resident, &bound) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		engram->q_weight = (const uint16_t *)bound;
		if ( D41EngramPlane(state, k, 0u, resident, &bound) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		engram->k_weight = (const uint16_t *)bound;
		if ( D41EngramPlane(state, wkv, 0u, resident, &wkv_payload) != SPARK_STATUS_OK ||
			D41EngramPlane(state, wkv, 1u, resident, &wkv_scale) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( D41Fp8SliceAt(state, wkv, wkv_payload, wkv_scale, state->base.tp_rank * D41_ENGRAM_KV_LOCAL, D41_ENGRAM_KV_LOCAL, 0u, D41_ENGRAM_EMBED, 1u,
			cursor, &engram->wkv) != SPARK_STATUS_OK ||
			(D41_WHOLE && D41Fp8SliceAt(state, wkv, wkv_payload, wkv_scale, 0u, D41_ENGRAM_KV_ROWS, 0u, D41_ENGRAM_EMBED, 0u, cursor,
			&engram->wkv_whole) != SPARK_STATUS_OK) )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	(void)configuration;
	return SPARK_STATUS_OK;
}

static SparkStatus D41OpenEngramRows(D41ModelState *state)
{
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		const D41PackEntry *embed = &state->engram_entries[which * 4u];
		const SparkRowFileOptions options = { embed->payload_offset, embed->rows, D41_ENGRAM_HEAD_DIM, D41_ENGRAM_CACHE_ROWS, D41_ENGRAM_READERS, 0u };
		const SparkStatus status = SparkRowFileOpen(state->engram_path, &options, &state->engram_file[which]);
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr, "sparkpipe_dsv41_flash: the engram rows of layer %u in %s could not be opened for direct reads status=%d\n",
				which == 0u ? 1u : 14u, state->engram_path, (int)status);
			return status;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41EngramBuffers(D41ModelState *state)
{
	const uint64_t ids = (uint64_t)state->base.max_rows * D41_ENGRAM_COLUMNS * sizeof(int64_t);
	const uint64_t rows = (uint64_t)state->base.max_rows * D41_ENGRAM_COLUMNS * D41_ENGRAM_HEAD_DIM;
	state->engram_calls = (D41EngramCall *)calloc(2u * ((size_t)state->base.max_rows + 1u), sizeof(D41EngramCall));
	if ( state->engram_calls == 0 ||
		SparkGpuHostAlloc((void **)&state->engram_ids_host, ids, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ||
		SparkGpuHostAlloc((void **)&state->engram_rows_host, rows, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(state->engram_ids_host, 0, ids);
	memset(state->engram_rows_host, 0, rows);
	if ( SparkGpuHostGetDevicePointer((void **)&state->engram_ids, state->engram_ids_host, 0u) != SPARK_GPU_SUCCESS ||
		SparkGpuHostGetDevicePointer((void **)&state->engram_rows, state->engram_rows_host, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( state->base.max_rows <= SPARK_STAGE_RUNNER_GRAPH_ROWS )
		return SPARK_STATUS_OK;
	for ( uint32_t which = 0u; which < 2u; ++which )
	{
		if ( SparkGpuHostAlloc((void **)&state->engram_ahead_ids_host[which], ids, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ||
			SparkGpuHostAlloc((void **)&state->engram_ahead_rows_host[which], rows, SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		memset(state->engram_ahead_ids_host[which], 0, ids);
		memset(state->engram_ahead_rows_host[which], 0, rows);
		if ( SparkGpuHostGetDevicePointer((void **)&state->engram_ahead_ids[which], state->engram_ahead_ids_host[which], 0u) != SPARK_GPU_SUCCESS ||
			SparkGpuHostGetDevicePointer((void **)&state->engram_ahead_rows[which], state->engram_ahead_rows_host[which], 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	pthread_mutex_init(&state->engram_ahead.lock, 0);
	pthread_cond_init(&state->engram_ahead.wake, 0);
	pthread_cond_init(&state->engram_ahead.done, 0);
	if ( pthread_create(&state->engram_ahead.thread, 0, D41EngramAheadWork, state) != 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->engram_ahead.started = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttachEngram(D41ModelState *state, const SparkStageRunnerConfiguration *configuration)
{
	SparkWeightdLazyAttachRequest request;
	SparkWeightdLazyPackOptions options;
	memset(&request, 0, sizeof(request));
	memset(&options, 0, sizeof(options));
	memcpy(request.identity.pack_sha256, state->engram_sha256, SPARK_SHA256_HEX_BYTES);
	snprintf(request.identity.model, sizeof(request.identity.model), "%s", "deepseek-v4.1-flash-engram");
	snprintf(request.identity.revision, sizeof(request.identity.revision), "%s", "official");
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = state->engram_bytes;
	request.identity.topology = D41_TP;
	if ( strlen(state->engram_path) >= sizeof(request.pack_path) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memcpy(request.pack_path, state->engram_path, strlen(state->engram_path) + 1u);
	options.timeout_nanoseconds = SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS;
	options.manifest_check = D41DenseManifest;
	options.manifest_check_context = state;
	return SparkWeightdLazyPackCreate(configuration->weights.socket_path, &request, &options, &state->engram_pack);
}

static SparkStatus D41PackCells(D41ModelState *state, SparkWeightdLazyPack *lazy_pack)
{
	const uint32_t kinds[2] = {SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EXPERT_W13_SLICE, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EXPERT_W2_SLICE};
	const uint32_t whole = state->moe_whole, groups = whole != 0u ? D41_LOCAL_EXPERTS : D41_EXPERTS;
	const uint32_t rows[2] = {2u * (whole != 0u ? D41_MOE_INTER : D41_EXPERT_SLICE), whole != 0u ? D41_HIDDEN : D41_HIDDEN_SLICE};
	const uint32_t columns[2] = {D41_HIDDEN, D41_MOE_INTER};
	const uint64_t bytes[2] = {D41CellPackBytes(groups, rows[0], columns[0]), D41CellPackBytes(groups, rows[1], columns[1])};
	uint8_t *place[D41_LAYERS][2];
	uint64_t separate = 0u, in_place = 0u;
	uint8_t *scratch = 0;
	for ( uint32_t index = 0u; index < D41_LAYERS; ++index )
		for ( uint32_t m = 0u; m < 2u; ++m )
		{
			const D41PackEntry *entry = D41Find(state, kinds[m], index);
			void *region = 0;
			place[index][m] = 0;
			if ( entry == 0 || entry->group_count != groups || entry->rows != rows[m] || entry->columns != columns[m] / 2u ||
				entry->weight_codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
			{
				fprintf(stderr, "sparkpipe_dsv41_flash: layer %u expert tensor %u is not %u experts x %u rows x %u MXFP4 columns\n", index, m,
					groups, rows[m], columns[m]);
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
			}
			if ( entry->scale_offset == entry->payload_offset + entry->payload_bytes && entry->payload_bytes + entry->scale_bytes == bytes[m] &&
				SparkWeightdLazyPackPrivateSlice(lazy_pack, entry->payload_offset, bytes[m], &region) == SPARK_STATUS_OK )
			{
				place[index][m] = (uint8_t *)region;
				in_place += bytes[m];
			}
			else
				separate += bytes[m];
		}
	state->cells_bytes = separate;
	if ( (separate != 0u && SparkGpuMalloc((void **)&state->cells, separate) != SPARK_GPU_SUCCESS) ||
		(in_place != 0u && SparkGpuMalloc((void **)&scratch, bytes[0] > bytes[1] ? bytes[0] : bytes[1]) != SPARK_GPU_SUCCESS) )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for the expert cells could not be allocated\n", (unsigned long long)separate);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	separate = 0u;
	for ( uint32_t index = 0u; index < D41_LAYERS; ++index )
	{
		D41Layer *layer = &state->layers[index];
		const uint8_t *payload[2] = {layer->e_w13, layer->e_w2}, *scale[2] = {layer->e_w13_scale, layer->e_w2_scale};
		const uint8_t **cells[2] = {&layer->e_w13_cells, &layer->e_w2_cells};
		for ( uint32_t m = 0u; m < 2u; ++m )
		{
			uint8_t *target = place[index][m];
			if ( target != 0 )
			{
				const uint64_t payload_bytes = (uint64_t)groups * rows[m] * columns[m] / 2u;
				if ( SparkGpuMemcpy(scratch, target, bytes[m], SPARK_GPU_COPY_DEVICE_TO_DEVICE) != SPARK_GPU_SUCCESS ||
					D41CellPackMxfp4(scratch, scratch + payload_bytes, target, groups, rows[m], columns[m], 0) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else
			{
				target = state->cells + separate;
				separate += bytes[m];
				if ( D41CellPackMxfp4(payload[m], scale[m], target, groups, rows[m], columns[m], 0) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			*cells[m] = target;
		}
		layer->e_w13 = layer->e_w13_scale = layer->e_w2 = layer->e_w2_scale = 0;
	}
	if ( D41_BACKUP_LAYERS != 0u && whole != 0u )
	{
		const uint32_t backup_layers = D41_BACKUP_LAYERS;
		const uint64_t g13 = bytes[0] / groups, g2 = bytes[1] / groups, copy_bytes = (uint64_t)D41_LOCAL_EXPERTS * (g13 + g2);
		uint64_t total_copies = 0u, offset = 0u;
		for ( uint32_t index = 0u; index < backup_layers; ++index )
			total_copies += D41BackupCopies(index);
		if ( SparkGpuMalloc((void **)&state->backup_cells, total_copies * copy_bytes) != SPARK_GPU_SUCCESS )
		{
			state->backup_cells = 0;
			fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for backup expert copies could not be allocated\n",
				(unsigned long long)(total_copies * copy_bytes));
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		for ( uint32_t index = 0u; index < backup_layers; ++index )
		{
			const uint64_t copies = D41BackupCopies(index);
			state->layers[index].e_w13_backup = state->backup_cells + offset;
			state->layers[index].e_w2_backup = state->backup_cells + offset + copies * D41_LOCAL_EXPERTS * g13;
			offset += copies * copy_bytes;
		}
		state->backup_group13 = g13;
		state->backup_group2 = g2;
		state->backup_filled = 0u;
	}
	if ( SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( scratch != 0 )
		(void)SparkGpuFree(scratch);
	fprintf(stderr, "DSV41-CELLS rank=%u experts=%s in_place_bytes=%llu separate_bytes=%llu\n", state->base.tp_rank, whole != 0u ? "whole" : "slices",
		(unsigned long long)in_place, (unsigned long long)state->cells_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageBind(void *model, SparkWeightdLazyPack *lazy_pack, SparkStageRunnerModelGeometry *geometry)
{
	D41ModelState *state = (D41ModelState *)model;
	uint64_t bytes = 0u, resident = 0u;
	const size_t counts_host_bytes = 3u * D41_TP * D41_TP * sizeof(uint32_t);
	const size_t totals_host_bytes = sizeof(D41Totals) + (size_t)D41_BACKUP_COPIES * D41_TP * D41_EXPERTS * sizeof(uint16_t);
	SparkStatus status;
	(void)geometry;
	status = D41_ENGRAM_DISK ? SPARK_STATUS_OK : D41AttachEngram(state, state->configuration);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: weightd refused the engram shard %s status=%d\n", state->engram_path, (int)status);
		return status;
	}
	status = D41BindLayers(state, lazy_pack, &bytes);
	if ( status == SPARK_STATUS_OK )
		status = D41BindEngram(state, &bytes, &resident, state->configuration);
	if ( status != SPARK_STATUS_OK )
		return status;
	state->fp8_side_bytes = bytes;
	state->engram_resident_bytes = resident;
	if ( resident != 0u && SparkGpuMalloc((void **)&state->engram_resident, resident) != SPARK_GPU_SUCCESS )
	{
		state->engram_resident = 0;
		fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for the engram scales and projections could not be allocated\n", (unsigned long long)resident);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkGpuMalloc((void **)&state->fp8_side, bytes) != SPARK_GPU_SUCCESS )
	{
		state->fp8_side = 0;
		fprintf(stderr, "sparkpipe_dsv41_flash: %llu bytes for the fp8 row scales, slices and bf16 widenings could not be allocated\n", (unsigned long long)bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	bytes = 0u;
	resident = 0u;
	status = D41BindLayers(state, lazy_pack, &bytes);
	if ( status == SPARK_STATUS_OK )
		status = D41BindEngram(state, &bytes, &resident, state->configuration);
	if ( status == SPARK_STATUS_OK && D41_ENGRAM_DISK )
		status = D41OpenEngramRows(state);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = D41PackCells(state, lazy_pack);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( SparkGpuHostAlloc((void **)&state->host_error, sizeof(LmKvAccessError), SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS )
	{
		state->host_error = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memset(state->host_error, 0, sizeof(LmKvAccessError));
	if ( D41_ROWS && SparkGpuHostAlloc((void **)&state->exchange_counts_host, counts_host_bytes, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS )
	{
		state->exchange_counts_host = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( D41_ROWS && SparkGpuHostAlloc((void **)&state->exchange_totals_host, totals_host_bytes, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS )
	{
		state->exchange_totals_host = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	state->exchange_quota_host = D41_ROWS ? (uint16_t *)(state->exchange_totals_host + 1) : 0;
	if ( D41_ROWS && SparkGpuEventCreateWithFlags(&state->counts_ready, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS )
	{
		state->counts_ready = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( SparkGpuStreamCreateWithFlags(&state->shared_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		SparkGpuEventCreateWithFlags(&state->shared_fork, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
		SparkGpuEventCreateWithFlags(&state->shared_join, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuHostGetDevicePointer((void **)&state->base.kv_error, state->host_error, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "sparkpipe_dsv41_flash: the %llu-byte rank state could not be allocated\n", (unsigned long long)state->base.arena_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	status = SparkGpuStageAllocate(&kD41StageSpec, state);
	if ( status == SPARK_STATUS_OK && D41_ENGRAM_DISK )
		status = D41EngramBuffers(state);
	return status;
}

static SparkStatus D41StageUpload(void *model)
{
	D41ModelState *state = (D41ModelState *)model;
	const size_t init_bytes = (size_t)state->base.max_rows * D41K_HC * sizeof(float);
	float *init = (float *)calloc((size_t)state->base.max_rows * D41K_HC, sizeof(float));
	if ( init == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t row = 0u; row < state->base.max_rows; ++row )
		init[(uint64_t)row * D41K_HC] = 1.0f;
	const SparkGpuError error = SparkGpuMemcpy(state->pre_init, init, init_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE);
	free(init);
	if ( error != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

#undef D41_FP8_SLICE
#undef D41_FP8_NARROW
#undef D41_FP8_SLICE_EX
#undef D41_FP8
#undef D41_SCALE
#undef D41_PAYLOAD
#undef D41_ENTRY

static uint32_t D41StageGraphKey(void *model, const SparkStageRunnerStep *step)
{
	(void)model;
	if ( step->commit != 0u && step->sequences > 1u && step->rows > step->sequences )
		return 0u;
	return step->commit == 0u && step->last_rows_only == 0u && step->sequences == 1u && step->rows > 1u && step->rows <= D41_VERIFY_ROWS ? 2u : 1u;
}

static SparkStatus D41StageTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	D41ModelState *state = (D41ModelState *)model;
	int16_t outputs[D41_LAYERS];
	uint32_t index, reach = UINT32_MAX;
	if ( state == 0 || plan == 0 || plan->first_row == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( index = 0u; index < D41_LAYERS; ++index )
		outputs[index] = -1;
	for ( index = 0u; index < plan->entry_count; ++index )
	{
		const uint32_t layer = plan->entries[index].layer;
		if ( plan->entries[index].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL )
			continue;
		if ( plan->entries[index].form != SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT || layer >= D41_LAYERS )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		outputs[layer] = (int16_t)index;
		if ( layer >= D41_CANDIDATE_SOURCE && D41TailReach(layer + 1u) < reach )
			reach = D41TailReach(layer + 1u);
	}
	memcpy(state->tap_output, outputs, sizeof(outputs));
	state->taps = 1u;
	state->tap_slab = plan->capture != 0u ? plan->slab : 0;
	state->tap_stride = plan->row_stride_elements;
	state->tap_first_row = plan->first_row;
	state->tap_reach = reach;
	fprintf(stderr, "sparkpipe_dsv41_flash: taps entries=%u capture=%u; layer outputs are the mean of the %u streams, valid on the last %u positions of a tail wave\n",
		plan->entry_count, plan->capture, D41K_HC, reach);
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageOpen(const SparkStageRunnerModelOpen *request, void **model, SparkStageRunnerModelGeometry *geometry)
{
	const SparkStageRunnerConfiguration *configuration = request->configuration;
	D41ModelState *state;
	if ( D41StageAccepts(configuration) == 0u || configuration->stage_count != 1u || configuration->tp_degree != D41_TP ||
		configuration->max_input_row_count == 0u || configuration->state_budget_bytes == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	state = (D41ModelState *)calloc(1u, sizeof(D41ModelState));
	if ( state == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*model = state;
	state->base.services = request->services;
	state->base.spec = &kD41StageSpec;
	state->base.tp_degree = configuration->tp_degree;
	state->base.tp_rank = configuration->tp_rank;
	state->base.max_rows = configuration->max_input_row_count;
	state->base.slots = configuration->resident_sequence_capacity > configuration->max_active_sequence_count ?
		configuration->resident_sequence_capacity : configuration->max_active_sequence_count;
	memset(geometry, 0, sizeof(*geometry));
	return D41StageConfigure(state, configuration, geometry);
}

static SparkStatus D41StageStep(void *model, const SparkStageRunnerStep *step, void *stream)
{
	D41Frame frame;
	return D41ScheduleRun(&kD41ScheduleOps, model, step, stream, &frame);
}

static SparkStatus D41StageStepBegin(void *model, const SparkStageRunnerStep *step, void *frame, void *stream)
{
	return D41StageBegin(model, step, stream, frame);
}

static SparkStatus D41StageStepWave(void *model, void *frame, void *stream, uint32_t *more)
{
	(void)stream;
	return D41StageWave(model, frame, more);
}

static SparkStatus D41StageStepLayer(void *model, void *frame, uint32_t layer, void *stream)
{
	(void)stream;
	return D41ScheduleLayerC(&kD41ScheduleOps, model, frame, layer);
}

static SparkStatus D41StageStepWaveEnd(void *model, void *frame, void *stream)
{
	(void)stream;
	return D41StageWaveEnd(model, frame);
}

static SparkStatus D41StageStepEnd(void *model, void *frame, SparkStatus status, void *stream)
{
	(void)stream;
	return D41StageEnd(model, frame, status);
}

static inline const SparkStageRunnerModelInterface *D41StageInterface(void)
{
	static const SparkStageRunnerModelInterface interface_table =
	{
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION,
		"sparkpipe_dsv41_flash",
		"deepseek-v4.1-flash",
		"official",
		D41StageOpen,
		SparkGpuStageDenseManifest,
		D41StageBind,
		SparkGpuStageClose,
		D41StageStep,
		SparkGpuStageUnsupportedSideband,
		SparkGpuStageAttachKv,
		SparkGpuStageRecurrentCopy,
		SparkGpuStageResetSlot,
		SparkGpuStageProbeBuffers,
		SparkGpuStageReport,
		D41StageGraphKey,
		0,
		D41StageKeepRows,
		D41StageTapPlan,
		0,
		D41StageCheckErrors,
		0,
		D41StageStepBegin,
		D41StageStepWave,
		D41StageStepLayer,
		D41StageStepWaveEnd,
		D41StageStepEnd,
		(uint32_t)sizeof(D41Frame),
		0u,
		0
	};
	return &interface_table;
}
