#pragma once

#include <stdint.h>
#include <math.h>

#include "inference/kernels/kv_shard.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/route_skl2.h"
#include "sparkpipe/spark_gpu.h"

#define LM_INDEX_SHARD_CANDIDATE_BYTES 8u
#define LM_INDEX_SHARD_NO_POSITION 0xffffffffu

#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)

typedef struct LmIdxPackReq
{
	SparkKvShard shard;
	const float *local_scores;
	const uint32_t *local_selected;
	void *candidates;
	uint32_t score_stride, keep, rows;
} LmIdxPackReq;

typedef struct LmIdxScatterReq
{
	const void *gathered;
	float *scores;
	uint32_t *selected;
	uint64_t rank_stride_candidates;
	uint32_t capacity, degree, keep, rows, score_stride, positions, k, fill;
} LmIdxScatterReq;

static inline uint32_t LmIdxPackBad(const LmIdxPackReq *r)
{
	if (r->local_scores == 0 || r->local_selected == 0 || r->candidates == 0) {
		return 1u;
	}
	if (r->rows == 0u || r->keep == 0u || r->score_stride == 0u) {
		return 1u;
	}
	return (r->shard.degree == 0u || r->shard.grain == 0u) ? 1u : 0u;
}

static inline SparkGpuError LmIdxShardPack(const LmIdxPackReq *r, SparkGpuStream stream)
{
	if (LmIdxPackBad(r) != 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	return RouteSkl2_idx_shard_pack_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->local_scores, r->local_selected, r->candidates,
		r->score_stride, r->keep, r->shard.degree, r->shard.rank, r->shard.grain);
}

static inline uint32_t LmIdxGatheredBad(const LmIdxScatterReq *r)
{
	if (r->gathered == 0 || r->rows == 0u || r->keep == 0u) {
		return 1u;
	}
	if (r->degree == 0u || r->degree > SPARK_KV_SHARD_MAX_DEGREE) {
		return 1u;
	}
	return r->rank_stride_candidates < (uint64_t)r->rows * r->keep ? 1u : 0u;
}

static inline SparkGpuError LmIdxShardScatter(const LmIdxScatterReq *r, SparkGpuStream stream)
{
	if (LmIdxGatheredBad(r) != 0u || r->scores == 0 || r->score_stride == 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	return RouteSkl2_idx_shard_scatter_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->gathered, r->scores, r->rank_stride_candidates, r->degree, r->keep, r->score_stride);
}

static inline SparkGpuError LmIdxShardTopk(const LmIdxScatterReq *r, SparkGpuStream stream)
{
	if (LmIdxGatheredBad(r) != 0u || r->selected == 0 || r->positions == 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if (r->k == 0u || r->k > r->capacity || r->k > 4096u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	return RouteSkl2_idx_shard_topk_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->gathered, r->selected, r->rank_stride_candidates, r->degree, r->keep, r->positions, r->k, r->fill);
}

#define LmIndexShardCandidatePackLaunchC(sh, lsc, sstr, lsel, kp, rws, cnd, sm) \
	LmIdxShardPack(&(const LmIdxPackReq){ (sh), (lsc), (lsel), (cnd), (sstr), (kp), (rws) }, (sm))

#define LmIndexShardCandidateScatterLaunchC(gth, rsc, deg, kp, rws, sstr, scs, sm) \
	LmIdxShardScatter(&(const LmIdxScatterReq){ \
		(gth), (scs), 0, (rsc), 0u, (deg), (kp), (rws), (sstr), 0u, 0u, 0u }, (sm))

#define LmIndexShardCandidateTopkLaunchC(cap, gth, rsc, deg, kp, rws, pos, k, fl, sel, sm) \
	LmIdxShardTopk(&(const LmIdxScatterReq){ \
		(gth), 0, (sel), (rsc), (cap), (deg), (kp), (rws), 0u, (pos), (k), (fl) }, (sm))

#endif
