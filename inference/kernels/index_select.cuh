#pragma once

#include <stdint.h>
#include <math.h>
#include "inference/kernels/frame_error.h"
#include "inference/kernels/index_shard.cuh"
#include "inference/kernels/topk_exact.cuh"
#include "inference/kernels/route_skl2.cuh"
#include "sparkpipe/spark_gpu.h"

#define LM_INDEX_SELECT_THREADS 512u
#define LM_INDEX_SELECT_NONE 0xffffffffu

static inline uint32_t LmIndexSelectBitmapWords(uint32_t positions)
{
	return (positions + 31u) / 32u;
}

static inline SparkGpuError LmIndexSelectLocalLaunchC(SparkKvShard shard, const float *scores, uint32_t score_stride, const uint32_t *sequence_of_row,
	const uint32_t *context_length, const uint32_t *row_position, uint32_t keep, uint32_t dense_limit, uint32_t rows, void *candidates, LmFrameError *error,
	SparkGpuStream stream)
{
	if ( scores == 0 || sequence_of_row == 0 || context_length == 0 || candidates == 0 || error == 0 || rows == 0u || keep == 0u ||
		score_stride == 0u || shard.degree == 0u || shard.grain == 0u )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2_idx_select_local_256(rows, 1u, 1u, 0u, 1u, stream,
		scores, sequence_of_row, context_length, row_position, candidates, error,
		shard.degree, shard.rank, shard.grain, score_stride, keep, dense_limit);
#else
	(void)row_position; (void)dense_limit; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmIndexSelectMergeLaunchC(const void *gathered, uint64_t rank_stride_candidates, SparkKvShard shard, uint32_t keep,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t k, uint32_t dense_limit, uint32_t rows,
	uint32_t row_words, uint32_t *bitmaps, uint32_t *selected, LmFrameError *error, SparkGpuStream stream)
{
	if ( gathered == 0 || sequence_of_row == 0 || context_length == 0 || bitmaps == 0 || selected == 0 || error == 0 || rows == 0u || keep == 0u || k == 0u || k > 4096u || shard.degree == 0u ||
		shard.degree > SPARK_KV_SHARD_MAX_DEGREE || shard.grain == 0u || row_words == 0u || rank_stride_candidates < (uint64_t)rows * keep )
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	return RouteSkl2_idx_select_merge_256(rows, 1u, 1u, 0u, 1u, stream,
		gathered, selected, sequence_of_row, context_length, row_position, error,
		rank_stride_candidates, shard.degree, shard.grain, keep, k, dense_limit, row_words);
#else
	(void)row_position; (void)dense_limit; (void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#ifdef __cplusplus
template<uint32_t THREADS>
static inline SparkGpuError LmIndexSelectLocalLaunch(SparkKvShard shard, const float *scores, uint32_t score_stride, const uint32_t *sequence_of_row,
	const uint32_t *context_length, const uint32_t *row_position, uint32_t keep, uint32_t dense_limit, uint32_t rows, uint2 *candidates, LmFrameError *error,
	SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexSelectLocalLaunchC(shard, scores, score_stride, sequence_of_row, context_length, row_position, keep, dense_limit, rows, candidates, error, stream);
}

template<uint32_t THREADS>
static inline SparkGpuError LmIndexSelectMergeLaunch(const uint2 *gathered, uint64_t rank_stride_candidates, SparkKvShard shard, uint32_t keep,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t k, uint32_t dense_limit, uint32_t rows,
	uint32_t row_words, uint32_t *bitmaps, uint32_t *selected, LmFrameError *error, SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexSelectMergeLaunchC(gathered, rank_stride_candidates, shard, keep, sequence_of_row, context_length, row_position, k, dense_limit, rows, row_words, bitmaps, selected, error, stream);
}
#endif
