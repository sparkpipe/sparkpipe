#pragma once

#include "inference/kernels/topk.h"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/route_skl2.h"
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

typedef struct LmTopkExactReq
{
	const float *scores;
	float *scratch_values;
	uint32_t *scratch_positions, *out_indices;
	const uint32_t *sequence_of_row, *context_length, *row_position;
	uint64_t scratch_entries;
	uint32_t rows, n, k, chunk, chunked_rows, dense_limit, pool_stride;
} LmTopkExactReq;

static inline SparkGpuError LmTopkExactRows(const LmTopkExactReq *r, SparkGpuStream stream)
{
	if (r->rows == 0u || r->k == 0u) {
		return SPARK_GPU_SUCCESS;
	}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	return RouteSkl2_d41_topk_exact_fast_256(
		r->rows, 1u, 1u, 0u, 1u, stream,
		r->scores, (const float *)0, (uint32_t *)0, r->n, r->k, r->n, 1u, r->out_indices,
		r->sequence_of_row, r->context_length, r->row_position, r->dense_limit, r->pool_stride);
#else
	(void)stream;
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
#endif
}

static inline SparkGpuError LmTopkExactRun(const LmTopkExactReq *r, SparkGpuStream stream)
{
	const uint64_t level = LmTopkExactCandidateEntries(r->n, r->k, r->chunk);
	if (r->rows > r->chunked_rows || level == 0u) {
		return LmTopkExactRows(r, stream);
	}
	if (r->scratch_values == 0 || r->scratch_positions == 0 || (uint64_t)r->rows * level * 2u > r->scratch_entries) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
#if defined(SPARKPIPE_SKL2_HOST_LAUNCH)
	if (level <= UINT32_MAX && LmTopkExactCandidateEntries((uint32_t)level, r->k, r->chunk) == 0u) {
		const uint32_t chunks = (uint32_t)(((uint64_t)r->n + r->chunk - 1u) / r->chunk);
		SparkGpuError err = RouteSkl2_d41_topk_exact_chunk_reg_256(
			chunks, r->rows, 1u, 0u, 1u, stream,
			r->scores, r->scratch_values, r->scratch_positions, r->n, r->k, r->chunk, chunks, r->out_indices,
			r->sequence_of_row, r->context_length, r->row_position, r->dense_limit, r->pool_stride);
		if (err != SPARK_GPU_SUCCESS) {
			return err;
		}
		return RouteSkl2_d41_topk_exact_gather_reg_256(
			r->rows, 1u, 1u, 0u, 1u, stream,
			r->scores, r->scratch_values, r->scratch_positions, r->n, r->k, r->chunk, chunks, r->out_indices,
			r->sequence_of_row, r->context_length, r->row_position, r->dense_limit, r->pool_stride);
	}
#endif
	return LmTopkExactRows(r, stream);
}

#define LmTopkExactRowsLaunchC(sc, rws, n, k, out, sm, seq, ctx, rpos, dl, ps) \
	LmTopkExactRows(&(const LmTopkExactReq){ \
		(sc), 0, 0, (out), (seq), (ctx), (rpos), 0u, (rws), (n), (k), 0u, 0u, (dl), (ps) }, (sm))

#define LmTopkExactLaunchC(sc, rws, n, k, chk, crw, sv, sp, se, out, sm, seq, ctx, rpos, dl, ps) \
	LmTopkExactRun(&(const LmTopkExactReq){ \
		(sc), (sv), (sp), (out), (seq), (ctx), (rpos), (se), \
		(rws), (n), (k), (chk), (crw), (dl), (ps) }, (sm))
