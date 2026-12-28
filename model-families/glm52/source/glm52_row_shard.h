#ifndef SPARKPIPE_GLM52_ROW_SHARD_H
#define SPARKPIPE_GLM52_ROW_SHARD_H

#include <stdint.h>
#include "inference/kernels/norm.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define GLM_ROW_SHARD_ROWS 16u

typedef struct GlmRowShare
{
	uint32_t share;
	uint32_t first;
	uint32_t count;
} GlmRowShare;

typedef struct GlmRowNormSpec
{
	uint32_t round_first;
	const GlmRowShare *row;
	const uint16_t *reduced;
	uint16_t *residual;
	const uint16_t *weight;
	uint32_t keep_residual;
	uint16_t *normed;
	uint32_t dimension;
	float epsilon;
} GlmRowNormSpec;

static inline GlmRowShare GlmRowShareOf(uint32_t rows, uint32_t degree, uint32_t rank)
{
	GlmRowShare row = { 0u, rows, 0u };
	if ( degree == 0u )
		return row;
	row.share = (uint32_t)(((uint64_t)rows + degree - 1u) / degree);
	const uint64_t first = (uint64_t)rank * row.share;
	row.first = first < rows ? (uint32_t)first : rows;
	row.count = rows - row.first < row.share ? rows - row.first : row.share;
	return row;
}

static inline SparkGpuError GlmRowShareNormRun(const GlmRowNormSpec *s, SparkGpuStream stream)
{
	uint16_t *own = s->residual + (uint64_t)s->row->first * s->dimension;
	uint16_t *kept = s->keep_residual != 0u ? own : (uint16_t *)0;
	if ( s->row->count == 0u )
		return SPARK_GPU_SUCCESS;
	if ( s->round_first != 0u )
		return NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(
			s->row->count, 1u, 1u, 0u, 1u, stream,
			s->reduced, own, s->weight, kept, s->normed, s->dimension, s->dimension, s->epsilon);
	return NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(
		s->row->count, 1u, 1u, 0u, 1u, stream,
		s->reduced, own, s->weight, kept, s->normed, s->dimension, s->dimension, s->epsilon);
}

#ifdef __cplusplus
#define GlmRowShareNormC(rf, rw, rd, rs, wt, kr, nm, dm, ep, st) \
	([&]() { const GlmRowNormSpec sp_ = { (rf), (rw), (rd), (rs), (wt), (kr), (nm), (dm), (ep) }; \
		return GlmRowShareNormRun(&sp_, (st)); }())
#else
#define GlmRowShareNormC(rf, rw, rd, rs, wt, kr, nm, dm, ep, st) \
	GlmRowShareNormRun(&(const GlmRowNormSpec){ \
		(rf), (rw), (rd), (rs), (wt), (kr), (nm), (dm), (ep) }, (st))
#endif

#endif
