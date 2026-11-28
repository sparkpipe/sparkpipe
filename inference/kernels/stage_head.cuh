#pragma once

#include "inference/kernels/dtype.cuh"
#include "inference/kernels/head.cuh"
#include "inference/kernels/head_skl2.h"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/stage_head_shape.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_lm_certified_launch.h"
#include <stdint.h>
#include "sparkpipe/spark_gpu.h"

static int32_t LmStageEmbedding(const uint16_t *embed_weight, const uint32_t *token_ids, uint16_t *hidden_bf16, uint32_t rows,
	uint32_t hidden, uint32_t vocab_slice_offset, uint32_t vocab_slice_rows, SparkGpuStream stream)
{
	const uint32_t vec_ok = ((hidden & 7u) == 0u) && LmIsAligned16(embed_weight) && LmIsAligned16(hidden_bf16);
	const uint32_t items = vec_ok != 0u ? (hidden >> 3u) : hidden;
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_embedding_lookup_pdl_bf16x8,
		dim3((items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		embed_weight, token_ids, hidden_bf16, hidden, vocab_slice_offset, vocab_slice_rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageEmbeddingAlias(const uint16_t *embed_weight, const uint32_t *token_ids, uint16_t *hidden_bf16, uint32_t rows,
	uint32_t hidden, uint32_t vocab_slice_offset, uint32_t vocab_slice_rows, uint32_t alias_first, uint32_t alias_count, uint32_t alias_row,
	SparkGpuStream stream)
{
	const uint32_t vec_ok = ((hidden & 7u) == 0u) && LmIsAligned16(embed_weight) && LmIsAligned16(hidden_bf16);
	const uint32_t items = vec_ok != 0u ? (hidden >> 3u) : hidden;
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_embedding_alias_pdl_bf16x8,
		dim3((items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		embed_weight, token_ids, hidden_bf16, hidden, vocab_slice_offset, vocab_slice_rows, alias_first, alias_count, alias_row) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageEmbeddingWhole(const uint16_t *table, const uint32_t *token_ids, uint16_t *hidden_bf16, uint32_t rows, uint32_t hidden,
	uint32_t vocab, uint32_t alias_first, uint32_t alias_count, uint32_t alias_row, SparkGpuStream stream)
{
	const uint32_t vec_ok = ((hidden & 7u) == 0u) && LmIsAligned16(table) && LmIsAligned16(hidden_bf16);
	const uint32_t items = vec_ok != 0u ? (hidden >> 3u) : hidden;
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_embedding_whole_pdl_bf16x8,
		dim3((items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS, rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		table, token_ids, hidden_bf16, hidden, vocab, alias_first, alias_count, alias_row) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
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

static int32_t LmStageNormRows(const LmStageHeadRows &head, uint32_t rows, SparkGpuStream stream)
{
	if ( head.prenormed != 0u )
		return(head.normed_bf16 == head.hidden_bf16 ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE);
	if ( head.norm_f32 != 0u && head.norm_round_first != 0u )
		LM_LAUNCH_DEPENDENT((LmFusedResidualRmsNormKernel<LM_STAGE_HEAD_THREADS,float,true>), rows, LM_STAGE_HEAD_THREADS, (head.hidden + 8u) * sizeof(float), stream,
			head.hidden_bf16,(const uint16_t *)0,(const float *)head.norm_weight,(uint16_t *)0,head.normed_bf16,head.hidden,head.hidden,head.epsilon);
	else if ( head.norm_f32 != 0u )
		LM_LAUNCH_DEPENDENT((LmFusedResidualRmsNormKernel<LM_STAGE_HEAD_THREADS,float>), rows, LM_STAGE_HEAD_THREADS, (head.hidden + 8u) * sizeof(float), stream,
			head.hidden_bf16,(const uint16_t *)0,(const float *)head.norm_weight,(uint16_t *)0,head.normed_bf16,head.hidden,head.hidden,head.epsilon);
	else if ( head.norm_round_first != 0u )
		LM_LAUNCH_DEPENDENT((LmFusedResidualRmsNormKernel<LM_STAGE_HEAD_THREADS,uint16_t,true>), rows, LM_STAGE_HEAD_THREADS, (head.hidden + 8u) * sizeof(float), stream,
			head.hidden_bf16,(const uint16_t *)0,(const uint16_t *)head.norm_weight,(uint16_t *)0,head.normed_bf16,head.hidden,head.hidden,head.epsilon);
	else
		LM_LAUNCH_DEPENDENT((LmFusedResidualRmsNormKernel<LM_STAGE_HEAD_THREADS,uint16_t>), rows, LM_STAGE_HEAD_THREADS, (head.hidden + 8u) * sizeof(float), stream,
			head.hidden_bf16,(const uint16_t *)0,(const uint16_t *)head.norm_weight,(uint16_t *)0,head.normed_bf16,head.hidden,head.hidden,head.epsilon);
	return(SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageHeadSlice(const LmStageHeadRows &head, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t tiles = (head.vocab_slice_rows + LM_STAGE_HEAD_TILE - 1u) / LM_STAGE_HEAD_TILE;
	if ( LmStageNormRows(head,rows,stream) != LM_LAUNCH_OK )
		return(LM_LAUNCH_ERR_LAUNCH);
	LM_LAUNCH_DEPENDENT((LmHeadCandidateKernel<LM_STAGE_HEAD_THREADS,LM_STAGE_HEAD_TILE>), dim3(tiles,rows), LM_STAGE_HEAD_THREADS, 0, stream,
		head.normed_bf16,(const uint16_t *)head.head_weight,(const uint32_t *)0,head.candidate_score,head.candidate_token,rows,head.hidden,head.vocab_slice_rows);
	LM_LAUNCH_DEPENDENT((LmHeadCommitKernel<LM_STAGE_HEAD_THREADS>), rows, LM_STAGE_HEAD_THREADS, 0, stream,
		head.candidate_score,head.candidate_token,tiles,head.output_token,head.output_score,rows);
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
		return(LM_LAUNCH_ERR_LAUNCH);
	if ( head.rank_offset == 0u || rows == 0u )
		return(LM_LAUNCH_OK);
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_head_rank_token_pdl_u32, dim3(1u, rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		head.output_token, rows, head.rank_offset) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageSoftcap(float *values, uint64_t count, float cap, float scale, SparkGpuStream stream)
{
	const uint64_t items = LmIsAligned16(values) ? ((count + 3u) >> 2u) : count;
	const uint64_t blocks = (items + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS;
	if ( (cap == 0.0f && scale == 0.0f) || count == 0u )
		return LM_LAUNCH_OK;
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_softcap_pdl_f32, dim3((uint32_t)(blocks < 4096u ? blocks : 4096u)), LM_STAGE_HEAD_THREADS, 0u, stream,
		values, count, cap, scale) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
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

static int32_t LmStageHeadCertifiedSlice(const LmStageHeadRows &head, const LmStageHeadCertified &certified, uint32_t rows, SparkGpuStream stream)
{
	if ( head.hidden_bf16 == 0 || head.normed_bf16 == 0 || (head.norm_weight == 0 && head.prenormed == 0u) || head.head_weight == 0 ||
		head.output_token == 0 || head.output_score == 0 || certified.payload == 0 || certified.scale == 0 ||
		certified.norm == 0 || certified.scratch == 0 || certified.candidates == 0 || certified.screened == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( LmStageNormRows(head,rows,stream) != LM_LAUNCH_OK )
		return(LM_LAUNCH_ERR_LAUNCH);
	return(SparkLmHostLaunchHeadCertifiedFp8RowsWithScore(stream,head.normed_bf16,head.head_weight,certified.payload,
		certified.scale,certified.norm,certified.scratch,certified.candidates,certified.screened,head.output_token,
		head.output_score,head.rank_offset,rows,head.vocab_slice_rows,head.hidden) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageMaxlocPack(const float *scores, const uint32_t *tokens, uint64_t *maxloc, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u )
		return LM_LAUNCH_OK;
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_maxloc_pack_pdl_f32_u32, dim3(1u, rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		scores, tokens, maxloc, rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageMaxlocUnpack(const uint64_t *maxloc, uint32_t *tokens, float *scores, uint32_t rows, SparkGpuStream stream)
{
	if ( rows == 0u )
		return LM_LAUNCH_OK;
	return(LmHeadSkl2Launch<true>(HEADSKL2_stage_maxloc_unpack_pdl_u64, dim3(1u, rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		maxloc, tokens, scores, rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageLastRowsGather(const uint32_t *row_begin, const uint32_t *row_indices,
	const uint16_t *hidden_bf16, uint16_t *out_bf16, uint32_t sequences, uint32_t hidden, SparkGpuStream stream)
{
	return(LmHeadSkl2Launch<false>(HEADSKL2_stage_last_rows_gather_pdl_bf16x8, dim3(sequences), LM_STAGE_HEAD_THREADS, 0u, stream,
		row_begin, row_indices, hidden_bf16, out_bf16, hidden) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageLastRowsScatter(const uint32_t *row_begin, const uint32_t *row_indices,
	const uint32_t *token, const float *score, uint32_t *out_token, float *out_score, uint32_t sequences, SparkGpuStream stream)
{
	return(LmHeadSkl2Launch<false>(HEADSKL2_stage_last_rows_scatter_pdl_u32_f32,
		dim3((sequences + LM_STAGE_HEAD_THREADS - 1u) / LM_STAGE_HEAD_THREADS), LM_STAGE_HEAD_THREADS, 0u, stream,
		row_begin, row_indices, token, score, out_token, out_score, sequences) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

static int32_t LmStageRowsGather(const uint32_t *rows_idx, const uint16_t *hidden_bf16, uint16_t *out_bf16, uint32_t rows, uint32_t hidden, SparkGpuStream stream)
{
	return(LmHeadSkl2Launch<false>(HEADSKL2_stage_rows_gather_pdl_bf16x8, dim3(rows), LM_STAGE_HEAD_THREADS, 0u, stream,
		rows_idx, hidden_bf16, out_bf16, hidden) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}
