#pragma once
#include "inference/kernels/topk.cuh"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/route_skl2.cuh"
#include "sparkpipe/spark_gpu.h"

#define LM_TOPK_RADIX_BITS 8u
#define LM_TOPK_BUCKETS (1u << LM_TOPK_RADIX_BITS)
#define LM_TOPK_EXACT_PASSES (32u / LM_TOPK_RADIX_BITS)
#define LM_TOPK_EXACT_PREFIX 0u
#define LM_TOPK_EXACT_MASK 1u
#define LM_TOPK_EXACT_NEED 2u
#define LM_TOPK_EXACT_EMITTED 3u
#define LM_TOPK_EXACT_SEEN 4u
#define LM_TOPK_EXACT_STATE 5u
#define LM_TOPK_WARP_LANES 32u

#if defined(LM_HOST_CUDA_PRELUDE)
#include "tests/host_cuda/route_host_skl2_emu.cuh"

#ifdef __cplusplus
template<uint32_t THREADS>
static inline void LmTopkExactKernel(const float *scores, uint32_t n, uint32_t k, uint32_t *out_indices,
	const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0,
	uint32_t dense_limit = 0u, uint32_t pool_stride = 1u)
{
	if ( threadIdx.x == 0u )
		RouteHostTopkExactRow(scores + (uint64_t)blockIdx.x * n, n, k, out_indices + (uint64_t)blockIdx.x * k,
			sequence_of_row, context_length, row_position, dense_limit, pool_stride, blockIdx.x);
}
#endif
#endif

static inline SparkGpuError LmTopkExactRowsLaunchC(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *out_indices, SparkGpuStream stream, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t dense_limit, uint32_t pool_stride)
{
	if ( rows == 0u || k == 0u )
		return SPARK_GPU_SUCCESS;
#if defined(LM_HOST_CUDA_PRELUDE)
	(void)stream;
	for ( uint32_t r = 0u; r < rows; ++r )
		RouteHostTopkExactRow(scores + (uint64_t)r * n, n, k, out_indices + (uint64_t)r * k,
			sequence_of_row, context_length, row_position, dense_limit, pool_stride, r);
	return SPARK_GPU_SUCCESS;
#elif (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH))
	return RouteSkl2_d41_topk_exact_fast_256(rows, 1u, 1u, 0u, 1u, stream,
		scores, (const float *)0, (uint32_t *)0, n, k, n, 1u, out_indices,
		sequence_of_row, context_length, row_position, dense_limit, pool_stride);
#else
	(void)scores; (void)n; (void)out_indices; (void)stream; (void)sequence_of_row; (void)context_length; (void)row_position; (void)dense_limit; (void)pool_stride;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmTopkExactLaunchC(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t chunk, uint32_t chunked_rows, float *scratch_values, uint32_t *scratch_positions, uint64_t scratch_entries, uint32_t *out_indices, SparkGpuStream stream, const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position, uint32_t dense_limit, uint32_t pool_stride)
{
	const uint64_t level = LmTopkExactCandidateEntries(n, k, chunk);
	if ( rows > chunked_rows || level == 0u )
		return LmTopkExactRowsLaunchC(scores, rows, n, k, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride);
	if ( scratch_values == 0 || scratch_positions == 0 || (uint64_t)rows * level * 2u > scratch_entries )
		return SPARK_GPU_ERROR_INVALID_VALUE;
#if (defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)) && !defined(LM_HOST_CUDA_PRELUDE)
	if ( LmTopkExactCandidateEntries((uint32_t)level, k, chunk) == 0u )
	{
		const uint32_t chunks = (n + chunk - 1u) / chunk;
		SparkGpuError err = RouteSkl2_d41_topk_exact_chunk_reg_256(chunks, rows, 1u, 0u, 1u, stream,
			scores, scratch_values, scratch_positions, n, k, chunk, chunks, out_indices,
			sequence_of_row, context_length, row_position, dense_limit, pool_stride);
		if ( err != SPARK_GPU_SUCCESS )
			return err;
		return RouteSkl2_d41_topk_exact_gather_reg_256(rows, 1u, 1u, 0u, 1u, stream,
			scores, scratch_values, scratch_positions, n, k, chunk, chunks, out_indices,
			sequence_of_row, context_length, row_position, dense_limit, pool_stride);
	}
#endif
	return LmTopkExactRowsLaunchC(scores, rows, n, k, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride);
}

#ifdef __cplusplus
template<uint32_t THREADS>
static inline SparkGpuError LmTopkExactRowsLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *out_indices, SparkGpuStream stream, const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0, uint32_t dense_limit = 0u, uint32_t pool_stride = 1u)
{
	(void)THREADS;
	return LmTopkExactRowsLaunchC(scores, rows, n, k, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride);
}

template<uint32_t THREADS>
static inline SparkGpuError LmTopkExactLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t chunk, uint32_t chunked_rows, float *scratch_values, uint32_t *scratch_positions, uint64_t scratch_entries, uint32_t *out_indices, SparkGpuStream stream, const uint32_t *sequence_of_row = 0, const uint32_t *context_length = 0, const uint32_t *row_position = 0, uint32_t dense_limit = 0u, uint32_t pool_stride = 1u)
{
	(void)THREADS;
	return LmTopkExactLaunchC(scores, rows, n, k, chunk, chunked_rows, scratch_values, scratch_positions, scratch_entries, out_indices, stream, sequence_of_row, context_length, row_position, dense_limit, pool_stride);
}
#endif
