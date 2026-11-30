#pragma once

#include <stdint.h>
#include <math.h>

#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/topk.cuh"
#include "inference/kernels/route_skl2.cuh"
#include "sparkpipe/spark_gpu.h"

#define LM_INDEX_SHARD_CANDIDATE_BYTES 8u
#define LM_INDEX_SHARD_NO_POSITION 0xffffffffu

#if defined(__CUDACC__) || defined(SPARKPIPE_SKL2_HOST_LAUNCH)
#if defined(LM_HOST_CUDA_PRELUDE)
#include "tests/host_cuda/route_host_skl2_emu.cuh"
#endif

static inline SparkGpuError LmIndexShardCandidatePackLaunchC(SparkKvShard shard, const float *local_scores, uint32_t score_stride, const uint32_t *local_selected, uint32_t keep, uint32_t rows, void *candidates, SparkGpuStream stream)
{
	if ( local_scores == 0 || local_selected == 0 || candidates == 0 || rows == 0u || keep == 0u || score_stride == 0u || shard.degree == 0u || shard.grain == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
#if defined(LM_HOST_CUDA_PRELUDE)
	(void)stream;
	return RouteHostIndexShardPack(shard, local_scores, score_stride, local_selected, keep, rows, (uint2 *)candidates);
#else
	return RouteSkl2_idx_shard_pack_256(rows, 1u, 1u, 0u, 1u, stream,
		local_scores, local_selected, candidates, score_stride, keep, shard.degree, shard.rank, shard.grain);
#endif
}

static inline SparkGpuError LmIndexShardCandidateScatterLaunchC(const void *gathered, uint64_t rank_stride_candidates, uint32_t degree, uint32_t keep, uint32_t rows, uint32_t score_stride, float *scores, SparkGpuStream stream)
{
	if ( gathered == 0 || scores == 0 || rows == 0u || keep == 0u || score_stride == 0u || degree == 0u || degree > SPARK_KV_SHARD_MAX_DEGREE || rank_stride_candidates < (uint64_t)rows * keep )
		return SPARK_GPU_ERROR_INVALID_VALUE;
#if defined(LM_HOST_CUDA_PRELUDE)
	(void)stream;
	return RouteHostIndexShardScatter((const uint2 *)gathered, rank_stride_candidates, degree, keep, rows, score_stride, scores);
#else
	return RouteSkl2_idx_shard_scatter_256(rows, 1u, 1u, 0u, 1u, stream,
		gathered, scores, rank_stride_candidates, degree, keep, score_stride);
#endif
}

static inline SparkGpuError LmIndexShardCandidateTopkLaunchC(uint32_t capacity, const void *gathered, uint64_t rank_stride_candidates, uint32_t degree, uint32_t keep, uint32_t rows, uint32_t positions, uint32_t k, uint32_t fill, uint32_t *selected, SparkGpuStream stream)
{
	if ( gathered == 0 || selected == 0 || rows == 0u || keep == 0u || k == 0u || k > capacity || k > 4096u || positions == 0u || degree == 0u || degree > SPARK_KV_SHARD_MAX_DEGREE || rank_stride_candidates < (uint64_t)rows * keep )
		return SPARK_GPU_ERROR_INVALID_VALUE;
#if defined(LM_HOST_CUDA_PRELUDE)
	(void)stream;
	return RouteHostIndexShardTopk((const uint2 *)gathered, rank_stride_candidates, degree, keep, rows, positions, k, fill, selected);
#else
	return RouteSkl2_idx_shard_topk_256(rows, 1u, 1u, 0u, 1u, stream,
		gathered, selected, rank_stride_candidates, degree, keep, positions, k, fill);
#endif
}

#ifdef __cplusplus
template<uint32_t THREADS>
static inline SparkGpuError LmIndexShardCandidatePackLaunch(SparkKvShard shard, const float *local_scores, uint32_t score_stride, const uint32_t *local_selected, uint32_t keep, uint32_t rows, uint2 *candidates, SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexShardCandidatePackLaunchC(shard, local_scores, score_stride, local_selected, keep, rows, candidates, stream);
}

template<uint32_t THREADS>
static inline SparkGpuError LmIndexShardCandidateScatterLaunch(const uint2 *gathered, uint64_t rank_stride_candidates, uint32_t degree, uint32_t keep, uint32_t rows, uint32_t score_stride, float *scores, SparkGpuStream stream)
{
	(void)THREADS;
	return LmIndexShardCandidateScatterLaunchC(gathered, rank_stride_candidates, degree, keep, rows, score_stride, scores, stream);
}

template<uint32_t THREADS, uint32_t CAPACITY>
static inline SparkGpuError LmIndexShardCandidateTopkLaunch(const uint2 *gathered, uint64_t rank_stride_candidates, uint32_t degree, uint32_t keep, uint32_t rows, uint32_t positions, uint32_t k, uint32_t fill, uint32_t *selected, SparkGpuStream stream)
{
	static_assert((CAPACITY & (CAPACITY - 1u)) == 0u, "the position sort needs a power-of-two capacity");
	(void)THREADS;
	return LmIndexShardCandidateTopkLaunchC(CAPACITY, gathered, rank_stride_candidates, degree, keep, rows, positions, k, fill, selected, stream);
}
#endif
#endif
