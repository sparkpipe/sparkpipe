#pragma once
#include "inference/kernels/head_skl2.h"
#include "inference/kernels/norm_skl2.h"
#include "inference/kernels/stage_head_shape.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_lm_certified_launch.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

static inline int32_t LmStageEmbedding(const uint16_t *embed_weight, const uint32_t *token_ids, uint16_t *hidden_bf16, uint32_t rows,
	uint32_t hidden, uint32_t vocab_slice_offset, uint32_t vocab_slice_rows, SparkGpuStream stream)
{
	const uint32_t vec_ok = ((hidden & 7u) == 0u) && LmIsAligned16(embed_weight) && LmIsAligned16(hidden_bf16);
	const uint32_t items = vec_ok != 0u ? (hidden >> 3u) : hidden;
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_embedding_lookup_pdl_bf16x8,
	    (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, rows, LM_STAGE_HEAD_THREADS, 0u, stream, SG_P(embed_weight), SG_P(token_ids), SG_P(hidden_bf16), SG_U32(hidden), SG_U32(vocab_slice_offset), SG_U32(vocab_slice_rows)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageEmbeddingAlias(const uint16_t *embed_weight, const uint32_t *token_ids, uint16_t *hidden_bf16, uint32_t rows,
	uint32_t hidden, uint32_t vocab_slice_offset, uint32_t vocab_slice_rows, uint32_t alias_first, uint32_t alias_count, uint32_t alias_row,
	SparkGpuStream stream)
{
	const uint32_t vec_ok = ((hidden & 7u) == 0u) && LmIsAligned16(embed_weight) && LmIsAligned16(hidden_bf16);
	const uint32_t items = vec_ok != 0u ? (hidden >> 3u) : hidden;
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_embedding_alias_pdl_bf16x8,
	    (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, rows, LM_STAGE_HEAD_THREADS, 0u, stream, SG_P(embed_weight), SG_P(token_ids), SG_P(hidden_bf16), SG_U32(hidden), SG_U32(vocab_slice_offset), SG_U32(vocab_slice_rows), SG_U32(alias_first), SG_U32(alias_count), SG_U32(alias_row)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageEmbeddingWhole(const uint16_t *table, const uint32_t *token_ids, uint16_t *hidden_bf16, uint32_t rows, uint32_t hidden,
	uint32_t vocab, uint32_t alias_first, uint32_t alias_count, uint32_t alias_row, SparkGpuStream stream)
{
	const uint32_t vec_ok = ((hidden & 7u) == 0u) && LmIsAligned16(table) && LmIsAligned16(hidden_bf16);
	const uint32_t items = vec_ok != 0u ? (hidden >> 3u) : hidden;
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_embedding_whole_pdl_bf16x8,
	    (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, rows, LM_STAGE_HEAD_THREADS, 0u, stream, SG_P(table), SG_P(token_ids), SG_P(hidden_bf16), SG_U32(hidden), SG_U32(vocab), SG_U32(alias_first), SG_U32(alias_count), SG_U32(alias_row)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

typedef struct LmStageHeadRows
{
	const uint16_t *hidden_bf16;
	uint16_t *normed_bf16;
	const void *norm_weight;
	const void *head_weight;
	uint32_t hidden;
	float epsilon;
	uint32_t norm_f32;
	uint32_t norm_round_first;
	uint32_t prenormed;
	uint32_t vocab_slice_rows;
	uint32_t rank_offset;
	float *candidate_score;
	uint32_t *candidate_token;
	uint32_t *output_token;
	float *output_score;
} LmStageHeadRows;

static inline SparkGpuError LmStageRmsNormDispatch(uint32_t norm_f32, uint32_t round_first, uint32_t rows, SparkGpuStream stream,
	const uint16_t *in_bf16, const void *weight, uint16_t *out_bf16, uint32_t dim, float epsilon)
{
	const uint32_t id = norm_f32 != 0u
		? (round_first != 0u ? NORMSKL2_fused_residual_rmsnorm_f32_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8)
		: (round_first != 0u ? NORMSKL2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8 : NORMSKL2_fused_residual_rmsnorm_bf16_pdl_bf16x8);
	return NORM_SKL2_LAUNCH(1u, id, rows, 1u, 256u, 0u, stream,
	    SG_P(in_bf16), SG_P(0), SG_P(weight), SG_P(0), SG_P(out_bf16), SG_U32(dim), SG_U32(dim), SG_F32(epsilon));
}

static inline SparkGpuError LmStageHeadLogitsRows(uint32_t rows, uint32_t vocabulary, SparkGpuStream stream,
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, float *logits, uint32_t hidden, uint32_t logit_stride)
{
	return NORM_SKL2_LAUNCH(1u, NORMSKL2_head_logits_rows_pdl_bf16, (vocabulary + 127u) / 128u, rows, 256u, 0u, stream,
	    SG_P(normed_bf16), SG_P(head_weight_bf16), SG_P(logits), SG_U32(rows), SG_U32(hidden), SG_U32(vocabulary), SG_U32(logit_stride));
}

static inline int32_t LmStageNormRowsPtr(const LmStageHeadRows *head, uint32_t rows, SparkGpuStream stream)
{
	if ( head->prenormed != 0u )
		return(head->normed_bf16 == head->hidden_bf16 ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE);
	return(LmStageRmsNormDispatch(head->norm_f32, head->norm_round_first, rows, stream,
		head->hidden_bf16, head->norm_weight, head->normed_bf16, head->hidden, head->epsilon) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageHeadSlicePtr(const LmStageHeadRows *head, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t tiles = (head->vocab_slice_rows + LM_STAGE_HEAD_TILE - 1u) / LM_STAGE_HEAD_TILE;
	if ( LmStageNormRowsPtr(head, rows, stream) != LM_LAUNCH_OK )
		return(LM_LAUNCH_ERR_LAUNCH);
	if ( NORM_SKL2_LAUNCH(1u, NORMSKL2_head_candidate_256_1024_pdl_bf16, tiles, rows, 256u, 0u, stream,
	    SG_P(head->normed_bf16), SG_P(head->head_weight), SG_P(0), SG_P(head->candidate_score), SG_P(head->candidate_token), SG_U32(rows), SG_U32(head->hidden), SG_U32(head->vocab_slice_rows)) != SPARK_GPU_SUCCESS || NORM_SKL2_LAUNCH(1u, NORMSKL2_head_commit_argmax_pdl_f32, rows, 1u, 256u, 0u, stream, SG_P(head->candidate_score), SG_P(head->candidate_token), SG_U32(tiles), SG_P(head->output_token), SG_P(head->output_score), SG_U32(rows)) != SPARK_GPU_SUCCESS ) return(LM_LAUNCH_ERR_LAUNCH);
	if ( head->rank_offset == 0u || rows == 0u )
		return(LM_LAUNCH_OK);
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_head_rank_token_pdl_u32, 1u, rows, LM_STAGE_HEAD_THREADS, 0u, stream,
	    SG_P(head->output_token), SG_U32(rows), SG_U32(head->rank_offset)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageSoftcap(float *values, uint64_t count, float cap, float scale, SparkGpuStream stream)
{
	const uint64_t items = LmIsAligned16(values) ? ((count + 3u) >> 2u) : count;
	const uint64_t blocks = (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS;
	if ( (cap == 0.0f && scale == 0.0f) || count == 0u )
		return LM_LAUNCH_OK;
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_softcap_pdl_f32, (uint32_t)(blocks < 4096u ? blocks : 4096u), 1u, LM_STAGE_HEAD_THREADS, 0u, stream,
	    SG_P(values), SG_U64(count), SG_F32(cap), SG_F32(scale)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

typedef struct LmStageHeadCertified
{
	const uint8_t *payload;
	const float *scale;
	const float *norm;
	void *scratch;
	uint32_t *candidates;
	uint32_t *screened;
} LmStageHeadCertified;

static inline int32_t LmStageHeadCertifiedSlicePtr(const LmStageHeadRows *head, const LmStageHeadCertified *certified, uint32_t rows, SparkGpuStream stream)
{
	if ( head->hidden_bf16 == 0 || head->normed_bf16 == 0 || (head->norm_weight == 0 && head->prenormed == 0u) || head->head_weight == 0 ||
		head->output_token == 0 || head->output_score == 0 || certified->payload == 0 || certified->scale == 0 ||
		certified->norm == 0 || certified->scratch == 0 || certified->candidates == 0 || certified->screened == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( LmStageNormRowsPtr(head, rows, stream) != LM_LAUNCH_OK )
		return(LM_LAUNCH_ERR_LAUNCH);
	return(SparkLmHostLaunchHeadCertifiedFp8RowsWithScore(stream, head->normed_bf16, head->head_weight, certified->payload,
		certified->scale, certified->norm, certified->scratch, certified->candidates, certified->screened, head->output_token,
		head->output_score, head->rank_offset, rows, head->vocab_slice_rows, head->hidden) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageMaxlocPack(const float *scores, const uint32_t *tokens, uint64_t *maxloc, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u )
		return LM_LAUNCH_OK;
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_pack_pdl_f32_u32, 1u, rows, LM_STAGE_HEAD_THREADS, 0u, stream,
	    SG_P(scores), SG_P(tokens), SG_P(maxloc), SG_U32(rows)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageMaxlocUnpack(const uint64_t *maxloc, uint32_t *tokens, float *scores, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u )
		return LM_LAUNCH_OK;
	return(HEAD_SKL2_LAUNCH(1u, HEADSKL2_stage_maxloc_unpack_pdl_u64, 1u, rows, LM_STAGE_HEAD_THREADS, 0u, stream,
	    SG_P(maxloc), SG_P(tokens), SG_P(scores), SG_U32(rows)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageLastRowsGather(const uint32_t *row_begin, const uint32_t *row_indices,
	const uint16_t *hidden_bf16, uint16_t *out_bf16, uint32_t sequences, uint32_t hidden, SparkGpuStream stream)
{
	return(HEAD_SKL2_LAUNCH(0u, HEADSKL2_stage_last_rows_gather_pdl_bf16x8, sequences, 1u, LM_STAGE_HEAD_THREADS, 0u, stream,
	    SG_P(row_begin), SG_P(row_indices), SG_P(hidden_bf16), SG_P(out_bf16), SG_U32(hidden)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageLastRowsScatter(const uint32_t *row_begin, const uint32_t *row_indices,
	const uint32_t *token, const float *score, uint32_t *out_token, float *out_score, uint32_t sequences, SparkGpuStream stream)
{
	return(HEAD_SKL2_LAUNCH(0u, HEADSKL2_stage_last_rows_scatter_pdl_u32_f32,
	    (sequences + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, 1u, LM_STAGE_HEAD_THREADS, 0u, stream, SG_P(row_begin), SG_P(row_indices), SG_P(token), SG_P(score), SG_P(out_token), SG_P(out_score), SG_U32(sequences)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static inline int32_t LmStageRowsGather(const uint32_t *rows_idx, const uint16_t *hidden_bf16, uint16_t *out_bf16, uint32_t rows, uint32_t hidden, SparkGpuStream stream)
{
	return(HEAD_SKL2_LAUNCH(0u, HEADSKL2_stage_rows_gather_pdl_bf16x8, rows, 1u, LM_STAGE_HEAD_THREADS, 0u, stream,
	    SG_P(rows_idx), SG_P(hidden_bf16), SG_P(out_bf16), SG_U32(hidden)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

#ifdef __cplusplus
static inline int32_t LmStageNormRows(const LmStageHeadRows &head, uint32_t rows, SparkGpuStream stream)
{ return LmStageNormRowsPtr(&head, rows, stream); }
static inline int32_t LmStageHeadSlice(const LmStageHeadRows &head, uint32_t rows, SparkGpuStream stream)
{ return LmStageHeadSlicePtr(&head, rows, stream); }
static inline int32_t LmStageHeadCertifiedSlice(const LmStageHeadRows &head, const LmStageHeadCertified &certified, uint32_t rows, SparkGpuStream stream)
{ return LmStageHeadCertifiedSlicePtr(&head, &certified, rows, stream); }
#endif
