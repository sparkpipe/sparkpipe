#ifndef SPARKPIPE_GLM52_ROW_SHARD_H
#define SPARKPIPE_GLM52_ROW_SHARD_H

#include <stdint.h>
#include "inference/kernels/norm.cuh"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define GLM_ROW_SHARD_ROWS 16u

typedef struct GlmRowShare
{
	uint32_t share;
	uint32_t first;
	uint32_t count;
} GlmRowShare;

static inline GlmRowShare GlmRowShareOf(uint32_t rows, uint32_t degree, uint32_t rank)
{
	GlmRowShare row;
	row.share = (rows + degree - 1u) / degree;
	row.first = rank * row.share < rows ? rank * row.share : rows;
	row.count = rows - row.first < row.share ? rows - row.first : row.share;
	return row;
}

static inline void GlmRowShareNormC(uint32_t round_first, const GlmRowShare *row, const uint16_t *reduced, uint16_t *residual,
	const uint16_t *weight, uint32_t keep_residual, uint16_t *normed, uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	uint16_t *own = residual + (uint64_t)row->first * dimension;
	if ( row->count == 0u )
		return;
	if ( round_first != 0u )
		(void)NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(row->count, 1u, 1u, 0u, 1u, stream,
			reduced, own, weight, keep_residual != 0u ? own : (uint16_t *)0, normed, dimension, dimension, epsilon);
	else
		(void)NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(row->count, 1u, 1u, 0u, 1u, stream,
			reduced, own, weight, keep_residual != 0u ? own : (uint16_t *)0, normed, dimension, dimension, epsilon);
}

#ifdef __cplusplus
template<uint32_t THREADS, bool ROUND_FIRST = false>
static inline void GlmRowShareNorm(const GlmRowShare *row, const uint16_t *reduced, uint16_t *residual, const uint16_t *weight, uint32_t keep_residual,
	uint16_t *normed, uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	(void)THREADS;
	GlmRowShareNormC(ROUND_FIRST ? 1u : 0u, row, reduced, residual, weight, keep_residual, normed, dimension, epsilon, stream);
}
#endif

#endif
