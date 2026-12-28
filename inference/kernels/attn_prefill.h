#pragma once

#include "inference/kernels/attn.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include <math.h>
#include <stdint.h>

#define LM_PREFILL_ATTN_THREADS 256u
#define LM_PREFILL_ATTN_WARPS 8u
#define LM_PREFILL_ATTN_QUERIES 16u
#define LM_PREFILL_ATTN_TILE 32u
#define LM_PREFILL_ATTN_SCORE_STRIDE (LM_PREFILL_ATTN_TILE + 1u)
#define LM_PREFILL_ATTN_WEIGHT_STRIDE (LM_PREFILL_ATTN_TILE + 8u)
#define LM_PREFILL_ATTN_SHARED_LIMIT 101376u
#define LM_PREFILL_ATTN_COUNT_SHIFT 24u
#define LM_PREFILL_ATTN_ROW_MASK ((1u << LM_PREFILL_ATTN_COUNT_SHIFT) - 1u)
#define LM_PREFILL_ATTN_EMPTY_BLOCK 0xffffffffu
#define LM_PREFILL_ATTN_BLOCK_ROWS(heads) (LM_PREFILL_ATTN_QUERIES / (heads))
#define LM_PREFILL_ATTN_PARTIAL_STRIDE (LM_PREFILL_ATTN_TILE + 8u)
#define LM_PREFILL_UNION_THREADS 256u
#define LM_PREFILL_UNION_WINDOW 32768u

static inline uint32_t LmPrefillSharedBytes(uint32_t dim, uint32_t queries)
{
	return 2u * LM_PREFILL_ATTN_TILE * dim * 2u
		+ 2u * queries * LM_PREFILL_ATTN_PARTIAL_STRIDE * 4u
		+ queries * LM_PREFILL_ATTN_WEIGHT_STRIDE * 2u
		+ 3u * queries * 4u
		+ 2u * LM_PREFILL_ATTN_TILE * 8u
		+ 2u * LM_PREFILL_ATTN_TILE * 4u;
}

#define LmPrefillAttnSharedBytesC LmPrefillSharedBytes

static inline uint64_t LmPrefillUnionCount(
	uint32_t queries, uint32_t table_blocks, uint32_t heads, uint32_t selected_count)
{
	if ( heads == 0u || heads > queries )
		return 0u;
	return (uint64_t)table_blocks * (queries / heads) * selected_count;
}

#define LmPrefillSparseUnionEntriesC LmPrefillUnionCount

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#include "inference/kernels/attn_shared_skl2.h"
#include "inference/kernels/kv_shard.h"

typedef struct LmPrefillUnionReq
{
	uint32_t rows_per_block;
	uint32_t selected_n;
	uint32_t blocks;
	const uint32_t *selected;
	const uint32_t *row_position;
	uint32_t rows;
	const uint32_t *block_table;
	uint32_t union_capacity;
	uint32_t *union_positions;
	uint8_t *union_masks;
	uint32_t *union_counts;
	SparkGpuStream stream;
} LmPrefillUnionReq;

static inline SparkGpuError LmPrefillUnionRun(const LmPrefillUnionReq *q)
{
	return AttnSharedSkl2_sh_attn_prefill_sparse_union_256(
		q->blocks, 1u, 1u, 0u, 1u, q->stream,
		q->selected, q->row_position, q->rows, q->block_table, q->union_capacity,
		q->union_positions, q->union_masks, q->union_counts, q->rows_per_block, q->selected_n);
}

#define LmPrefillSparseUnionLaunchC(rpb_, sn_, bl_, sel_, rp_, rw_, bt_, cap_, up_, um_, uc_, sm_) \
	LmPrefillUnionRun(&(const LmPrefillUnionReq){ \
		(rpb_), (sn_), (bl_), (sel_), (rp_), (rw_), (bt_), (cap_), (up_), (um_), (uc_), (sm_) })

typedef struct LmPrefillTableReq
{
	uint32_t heads;
	uint32_t queries;
	LmKvView cache;
	const uint32_t *sequence_of_row;
	uint32_t rows;
	uint32_t *block_table;
	uint32_t table_blocks;
	uint32_t *segment_ends;
	uint32_t segment_capacity;
	SparkGpuStream stream;
} LmPrefillTableReq;

static inline SparkGpuError LmPrefillTableRun(const LmPrefillTableReq *q)
{
	const uint32_t rpb = q->queries / q->heads;
	if ( q->rows == 0u || q->sequence_of_row == 0 || q->block_table == 0 )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( q->table_blocks < (q->rows + rpb - 1u) / rpb )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	if ( q->segment_ends != 0 && q->segment_capacity == 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	return AttnSharedSkl2_sh_attn_prefill_block_table_32(
		1u, 1u, 1u, 0u, 1u, q->stream, &q->cache, q->sequence_of_row, q->rows,
		q->block_table, q->table_blocks, q->segment_ends, q->segment_capacity, rpb);
}

#define LmPrefillBlockTableLaunchC(hd_, qr_, ca_, sq_, rw_, bt_, tb_, se_, sc_, sm_) \
	LmPrefillTableRun(&(const LmPrefillTableReq){ \
		(hd_), (qr_), (ca_), (sq_), (rw_), (bt_), (tb_), (se_), (sc_), (sm_) })

typedef struct LmLatentPrefillReq
{
	uint32_t page_slots;
	uint32_t page_bytes;
	uint32_t slot_bytes;
	uint32_t selected_n;
	uint32_t queries;
	const uint16_t *query_latent_bf16;
	const uint16_t *query_rope_bf16;
	LmKvView cache;
	const uint32_t *sequence_of_row;
	const uint32_t *row_position;
	uint32_t heads;
	float qk_scale;
	uint16_t *output_bf16;
	uint32_t rows;
	const uint32_t *block_table;
	uint32_t table_blocks;
	const uint32_t *selected_positions;
	uint32_t selected_count;
	uint32_t *union_positions;
	uint8_t *union_masks;
	uint32_t *union_counts;
	uint64_t union_entries;
	SparkGpuStream stream;
} LmLatentPrefillReq;

static inline uint32_t LmLatentBaseValid(const LmLatentPrefillReq *q)
{
	if ( q->rows == 0u || q->heads != 4u || q->output_bf16 == 0 )
		return 0u;
	if ( q->query_latent_bf16 == 0 || q->query_rope_bf16 == 0 )
		return 0u;
	if ( q->sequence_of_row == 0 || q->row_position == 0 )
		return 0u;
	return q->block_table != 0 && q->table_blocks == 0u ? 0u : 1u;
}

static inline SparkGpuError LmLatentPrefillRun(const LmLatentPrefillReq *q)
{
	if ( LmLatentBaseValid(q) == 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const uint32_t rpb = q->queries / 4u;
	const LmKvShardView single = { q->cache, { 1u, 0u, 1u } };
	const uint32_t blocks = q->block_table != 0 ? q->table_blocks : (q->rows + rpb - 1u) / rpb;
	return AttnSharedSkl2_sh_attn_latent_prefill_q16_dense(
		blocks, q->queries / 16u, 1u, 80000u, 1u, q->stream,
		q->query_latent_bf16, q->query_rope_bf16, &single, q->sequence_of_row, q->row_position,
		q->qk_scale, q->output_bf16, q->rows, q->block_table,
		(const uint32_t *)0, (const uint8_t *)0, (const uint32_t *)0, 0u,
		q->page_slots, q->page_bytes, q->slot_bytes);
}

#define LmLatentAttentionPrefillLaunchC(ps_, pb_, sb_, qr_, ql_, qp_, ca_, sq_, rp_, hd_, sc_, ob_, \
		rw_, bt_, tb_, sm_) \
	LmLatentPrefillRun(&(const LmLatentPrefillReq){ \
		(ps_), (pb_), (sb_), 0u, (qr_), (ql_), (qp_), (ca_), (sq_), (rp_), (hd_), (sc_), (ob_), (rw_), \
		(bt_), (tb_), 0, 0u, 0, 0, 0, 0u, (sm_) })

static inline uint32_t LmLatentSparseValid(const LmLatentPrefillReq *q, uint32_t blocks, uint32_t cap)
{
	if ( LmLatentBaseValid(q) == 0u || q->selected_positions == 0 || q->selected_count == 0u )
		return 0u;
	if ( q->union_positions == 0 || q->union_masks == 0 || q->union_counts == 0 )
		return 0u;
	return q->selected_count == q->selected_n && (uint64_t)blocks * cap <= q->union_entries ? 1u : 0u;
}

static inline SparkGpuError LmLatentSparseRun(const LmLatentPrefillReq *q)
{
	const uint32_t rpb = q->queries / 4u;
	const uint32_t blocks = q->block_table != 0 ? q->table_blocks : (q->rows + rpb - 1u) / rpb;
	const uint32_t cap = rpb * q->selected_count;
	if ( LmLatentSparseValid(q, blocks, cap) == 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	const SparkGpuError err = LmPrefillSparseUnionLaunchC(
		rpb, q->selected_n, blocks, q->selected_positions, q->row_position, q->rows, q->block_table,
		cap, q->union_positions, q->union_masks, q->union_counts, q->stream);
	if ( err != SPARK_GPU_SUCCESS )
		return err;
	const LmKvShardView single = { q->cache, { 1u, 0u, 1u } };
	return AttnSharedSkl2_sh_attn_latent_prefill_q16_sparse(
		blocks, q->queries / 16u, 1u, 80000u, 1u, q->stream,
		q->query_latent_bf16, q->query_rope_bf16, &single, q->sequence_of_row, q->row_position,
		q->qk_scale, q->output_bf16, q->rows, q->block_table,
		q->union_positions, q->union_masks, q->union_counts, cap,
		q->page_slots, q->page_bytes, q->slot_bytes);
}

#define LmLatentAttentionSparsePrefillLaunchC( \
		ps_, pb_, sb_, sn_, qr_, ql_, qp_, ca_, sq_, rp_, hd_, sc_, ob_, rw_, bt_, tb_, sp_, sct_, up_, um_, uc_, ue_, sm_) \
	LmLatentSparseRun(&(const LmLatentPrefillReq){ \
		(ps_), (pb_), (sb_), (sn_), (qr_), (ql_), (qp_), (ca_), (sq_), (rp_), (hd_), (sc_), (ob_), (rw_), \
		(bt_), (tb_), (sp_), (sct_), (up_), (um_), (uc_), (ue_), (sm_) })
#endif
