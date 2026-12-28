#pragma once

#include <stdint.h>
#include <math.h>
#include "inference/kernels/frame_error.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/route_skl2.h"
#include "sparkpipe/spark_gpu.h"

#define LM_INDEX_SELECT_THREADS 512u
#define LM_INDEX_SELECT_NONE 0xffffffffu

static inline uint32_t LmIndexSelectBitmapWords(uint32_t positions)
{
	return (positions + 31u) / 32u;
}

typedef struct LmIdxSelReq
{
	SparkKvShard shard;
	const float *scores;
	const void *gathered;
	const uint32_t *sequence_of_row, *context_length, *row_position;
	void *candidates;
	uint32_t *bitmaps, *selected;
	LmFrameError *error;
	uint64_t rank_stride_candidates;
	uint32_t score_stride, keep, k, dense_limit, rows, row_words;
} LmIdxSelReq;

static inline uint32_t LmIdxSelBaseBad(const LmIdxSelReq *r)
{
	if (r->sequence_of_row == 0 || r->context_length == 0 || r->error == 0) {
		return 1u;
	}
	if (r->rows == 0u || r->keep == 0u) {
		return 1u;
	}
	return (r->shard.degree == 0u || r->shard.grain == 0u) ? 1u : 0u;
}

static inline SparkGpuError LmIdxSelLocal(const LmIdxSelReq *r, SparkGpuStream stream)
{
	if (LmIdxSelBaseBad(r) != 0u || r->scores == 0 || r->candidates == 0 || r->score_stride == 0u) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return RouteSkl2_idx_select_local_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->scores, r->sequence_of_row, r->context_length, r->row_position, r->candidates, r->error,
		r->shard.degree, r->shard.rank, r->shard.grain, r->score_stride, r->keep, r->dense_limit);
#else
	(void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline uint32_t LmIdxSelMergeBad(const LmIdxSelReq *r)
{
	if (r->gathered == 0 || r->bitmaps == 0 || r->selected == 0) {
		return 1u;
	}
	if (r->k == 0u || r->k > 4096u || r->row_words == 0u) {
		return 1u;
	}
	return (r->shard.degree > SPARK_KV_SHARD_MAX_DEGREE ||
		r->rank_stride_candidates < (uint64_t)r->rows * r->keep) ? 1u : 0u;
}

static inline SparkGpuError LmIdxSelMerge(const LmIdxSelReq *r, SparkGpuStream stream)
{
	if (LmIdxSelBaseBad(r) != 0u || LmIdxSelMergeBad(r) != 0u) {
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE);
	}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return RouteSkl2_idx_select_merge_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->gathered, r->selected, r->sequence_of_row, r->context_length, r->row_position, r->error,
		r->rank_stride_candidates, r->shard.degree, r->shard.grain, r->keep, r->k, r->dense_limit, r->row_words);
#else
	(void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

#define LmIndexSelectLocalLaunchC(sh, scs, sstr, seq, ctx, rpos, kp, dl, rws, cnd, err, sm) \
	LmIdxSelLocal(&(const LmIdxSelReq){ \
		(sh), (scs), 0, (seq), (ctx), (rpos), (cnd), 0, 0, (err), 0u, (sstr), (kp), 0u, (dl), (rws), 0u }, (sm))

#define LmIndexSelectMergeLaunchC(gth, rsc, sh, kp, seq, ctx, rpos, k, dl, rws, rw, bm, sel, err, sm) \
	LmIdxSelMerge(&(const LmIdxSelReq){ \
		(sh), 0, (gth), (seq), (ctx), (rpos), 0, (bm), (sel), (err), \
		(rsc), 0u, (kp), (k), (dl), (rws), (rw) }, (sm))
