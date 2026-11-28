#pragma once
#include <stdint.h>
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_gpu.h"
#include "inference/kernels/head_skl2.h"

#define SPARK_LM_CTA_THREADS 256u
#define SPARK_LM_CTA_WARPS 8u
#define SPARK_LM_HEAD_CERTIFIED_FP8_THREADS 1024u
#define SPARK_LM_HEAD_CERTIFIED_FP8_WARPS 32u
#define SPARK_LM_HEAD_CERTIFIED_FP8_ROWS 8u

static inline SparkGpuError SparkLmHostLaunchHeadCertifiedFp8Quantize(
	SparkGpuStream stream, const void *head_bf16, uint8_t *shadow_payload,
	float *shadow_scale_f32, float *cert_norm_f32, uint32_t candidate_count,
	uint32_t hidden_dimension)
{
	uint32_t blocks;
	if ( head_bf16 == 0 || shadow_payload == 0 || shadow_scale_f32 == 0 ||
		cert_norm_f32 == 0 || candidate_count == 0u || hidden_dimension == 0u ||
		(hidden_dimension % SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE) != 0u )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	blocks = (candidate_count + SPARK_LM_CTA_WARPS - 1u) / SPARK_LM_CTA_WARPS;
	return(LmHeadSkl2Launch<false>(HEADSKL2_head_certified_fp8_quantize_256,
		dim3(blocks), SPARK_LM_CTA_THREADS, 0u, stream,
		head_bf16, shadow_payload, shadow_scale_f32, cert_norm_f32,
		candidate_count, hidden_dimension));
}

typedef struct SparkLmHeadCertifiedFp8Scratch
{
	float *coarse_scores;
	float *bounds;
	float *hidden_norms;
	float *partial_scores;
	uint32_t *partial_candidates;
} SparkLmHeadCertifiedFp8Scratch;

static inline SparkLmHeadCertifiedFp8Scratch SparkLmHeadCertifiedFp8ScratchView(
	void *scratch, uint32_t vocabulary_count, uint32_t hidden_dimension)
{
	SparkLmHeadCertifiedFp8Scratch view;
	view.coarse_scores = (float *)scratch;
	view.bounds = view.coarse_scores + vocabulary_count;
	view.hidden_norms = view.bounds + vocabulary_count;
	view.partial_scores = view.hidden_norms +
		(hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE);
	view.partial_candidates = (uint32_t *)(view.partial_scores +
		SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT);
	return(view);
}

static inline SparkGpuError SparkLmHostLaunchHeadCertifiedFp8B1WithScore(
	SparkGpuStream stream, const void *hidden_bf16, const void *head_weight_bf16,
	const uint8_t *shadow_payload, const float *shadow_scale_f32,
	const float *cert_norm_f32, void *scratch, uint32_t *candidate_ids,
	uint32_t *candidate_count, uint32_t *output_token_id, float *output_score,
	uint32_t candidate_offset, uint32_t row_count, uint32_t vocabulary_count,
	uint32_t hidden_dimension)
{
	uint32_t groups = hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE;
	uint32_t norm_blocks = (groups + SPARK_LM_CTA_WARPS - 1u) / SPARK_LM_CTA_WARPS;
	uint32_t score_blocks = (vocabulary_count + SPARK_LM_HEAD_CERTIFIED_FP8_WARPS - 1u) /
		SPARK_LM_HEAD_CERTIFIED_FP8_WARPS;
	SparkLmHeadCertifiedFp8Scratch view;
	SparkGpuError err;
	if ( hidden_bf16 == 0 || head_weight_bf16 == 0 || shadow_payload == 0 ||
		shadow_scale_f32 == 0 || cert_norm_f32 == 0 || scratch == 0 ||
		candidate_ids == 0 || candidate_count == 0 || output_token_id == 0 ||
		output_score == 0 || row_count != 1u || vocabulary_count == 0u ||
		hidden_dimension == 0u || (hidden_dimension % 256u) != 0u )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	view = SparkLmHeadCertifiedFp8ScratchView(scratch, vocabulary_count, hidden_dimension);
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_hidden_norm_256,
		dim3(norm_blocks), SPARK_LM_CTA_THREADS, 0u, stream,
		hidden_bf16, view.hidden_norms, hidden_dimension);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_fp8_score_1024,
		dim3(score_blocks), SPARK_LM_HEAD_CERTIFIED_FP8_THREADS, 0u, stream,
		hidden_bf16, shadow_payload, shadow_scale_f32, cert_norm_f32,
		view.hidden_norms, view.coarse_scores, view.bounds,
		vocabulary_count, hidden_dimension);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_screen_256,
		dim3(1u), SPARK_LM_CTA_THREADS, 0u, stream,
		view.coarse_scores, view.bounds, candidate_ids, candidate_count, vocabulary_count);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_rescore_f32_bf16,
		dim3(SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT), SPARK_LM_CTA_THREADS,
		(size_t)hidden_dimension * sizeof(float), stream,
		hidden_bf16, head_weight_bf16, candidate_ids, candidate_count,
		view.partial_scores, view.partial_candidates, hidden_dimension);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	return(LmHeadSkl2Launch<false>(HEADSKL2_head_certified_reduce_f32,
		dim3(1u), SPARK_LM_CTA_THREADS, 0u, stream,
		view.partial_scores, view.partial_candidates, output_token_id, output_score,
		candidate_offset));
}

static inline SparkGpuError SparkLmHostLaunchHeadCertifiedFp8RowsWithScore(
	SparkGpuStream stream, const void *hidden_bf16, const void *head_weight_bf16,
	const uint8_t *shadow_payload, const float *shadow_scale_f32,
	const float *cert_norm_f32, void *scratch, uint32_t *candidate_ids,
	uint32_t *candidate_count, uint32_t *output_token_id, float *output_score,
	uint32_t candidate_offset, uint32_t row_count, uint32_t vocabulary_count,
	uint32_t hidden_dimension)
{
	uint32_t groups = hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE;
	uint32_t norm_blocks = (groups + SPARK_LM_CTA_WARPS - 1u) / SPARK_LM_CTA_WARPS;
	uint32_t score_blocks = (vocabulary_count + SPARK_LM_HEAD_CERTIFIED_FP8_WARPS - 1u) /
		SPARK_LM_HEAD_CERTIFIED_FP8_WARPS;
	uint32_t partial_count = row_count <= 4u ? SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT :
		(row_count <= 16u ? 32u : 16u);
	uint64_t row_floats = SparkHeadCertifiedFp8ScratchBytes(vocabulary_count, hidden_dimension) / sizeof(float);
	uint32_t first, rows;
	SparkLmHeadCertifiedFp8Scratch view;
	SparkGpuError err;
	if ( row_count == 1u )
		return(SparkLmHostLaunchHeadCertifiedFp8B1WithScore(stream, hidden_bf16, head_weight_bf16, shadow_payload,
			shadow_scale_f32, cert_norm_f32, scratch, candidate_ids, candidate_count, output_token_id, output_score,
			candidate_offset, 1u, vocabulary_count, hidden_dimension));
	if ( hidden_bf16 == 0 || head_weight_bf16 == 0 || shadow_payload == 0 ||
		shadow_scale_f32 == 0 || cert_norm_f32 == 0 || scratch == 0 ||
		candidate_ids == 0 || candidate_count == 0 || output_token_id == 0 ||
		output_score == 0 || row_count == 0u || vocabulary_count == 0u ||
		hidden_dimension == 0u || (hidden_dimension % 256u) != 0u )
		return(SPARK_GPU_ERROR_INVALID_VALUE);
	view = SparkLmHeadCertifiedFp8ScratchView(scratch, vocabulary_count, hidden_dimension);
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_hidden_norm_batched_256,
		dim3(norm_blocks, row_count), SPARK_LM_CTA_THREADS, 0u, stream,
		hidden_bf16, view.hidden_norms, row_floats, hidden_dimension, row_count);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	if ( row_count > SPARK_LM_HEAD_CERTIFIED_FP8_ROWS && (hidden_dimension % 64u) == 0u )
	{
		uint32_t nb = (vocabulary_count + 63u) / 64u;
		if ( row_count <= 16u )
			err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_fp8_score_mma_16x64,
				dim3(((row_count + 15u) / 16u) * nb), 128u, 0u, stream,
				(const uint16_t *)hidden_bf16, shadow_payload, shadow_scale_f32, cert_norm_f32,
				view.hidden_norms, view.coarse_scores, view.bounds, row_floats, row_count,
				vocabulary_count, hidden_dimension);
		else if ( row_count <= 32u )
			err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_fp8_score_mma_32x64,
				dim3(((row_count + 31u) / 32u) * nb), 256u, 0u, stream,
				(const uint16_t *)hidden_bf16, shadow_payload, shadow_scale_f32, cert_norm_f32,
				view.hidden_norms, view.coarse_scores, view.bounds, row_floats, row_count,
				vocabulary_count, hidden_dimension);
		else
			err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_fp8_score_mma_64x64,
				dim3(((row_count + 63u) / 64u) * nb), 256u, 0u, stream,
				(const uint16_t *)hidden_bf16, shadow_payload, shadow_scale_f32, cert_norm_f32,
				view.hidden_norms, view.coarse_scores, view.bounds, row_floats, row_count,
				vocabulary_count, hidden_dimension);
		if ( err != SPARK_GPU_SUCCESS ) return(err);
	}
	else
	{
		for ( first = 0u; first < row_count; first += rows )
		{
			rows = row_count - first < SPARK_LM_HEAD_CERTIFIED_FP8_ROWS ? row_count - first : SPARK_LM_HEAD_CERTIFIED_FP8_ROWS;
			view = SparkLmHeadCertifiedFp8ScratchView((float *)scratch + first * row_floats, vocabulary_count, hidden_dimension);
			err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_fp8_score_rows_1024,
				dim3(score_blocks), SPARK_LM_HEAD_CERTIFIED_FP8_THREADS, 0u, stream,
				(const uint16_t *)hidden_bf16 + (uint64_t)first * hidden_dimension,
				shadow_payload, shadow_scale_f32, cert_norm_f32, view.hidden_norms,
				view.coarse_scores, view.bounds, row_floats, rows, vocabulary_count, hidden_dimension);
			if ( err != SPARK_GPU_SUCCESS ) return(err);
		}
		view = SparkLmHeadCertifiedFp8ScratchView(scratch, vocabulary_count, hidden_dimension);
	}
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_screen_batched_512,
		dim3(1u, row_count), 512u, 0u, stream,
		view.coarse_scores, view.bounds, row_floats, candidate_ids, candidate_count,
		vocabulary_count, row_count);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	err = LmHeadSkl2Launch<false>(HEADSKL2_head_certified_rescore_batched_f32_bf16,
		dim3(partial_count, row_count), SPARK_LM_CTA_THREADS,
		(size_t)hidden_dimension * sizeof(float), stream,
		hidden_bf16, head_weight_bf16, candidate_ids, candidate_count,
		view.partial_scores, view.partial_candidates, row_floats, vocabulary_count,
		hidden_dimension, row_count);
	if ( err != SPARK_GPU_SUCCESS ) return(err);
	return(LmHeadSkl2Launch<false>(HEADSKL2_head_certified_reduce_batched_f32,
		dim3(1u, row_count), SPARK_LM_CTA_THREADS, 0u, stream,
		view.partial_scores, view.partial_candidates, row_floats, output_token_id,
		output_score, candidate_offset, partial_count, row_count));
}
