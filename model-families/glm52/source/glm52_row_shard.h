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

static inline GlmRowShare GlmRowShareOf(uint32_t rows, uint32_t degree, uint32_t rank)
{
	GlmRowShare row = { 0u, rows, 0u };
	if ( degree == 0u ) return row;
	row.share = (uint32_t)(((uint64_t)rows + degree - 1u) / degree);
	const uint64_t first = (uint64_t)rank * row.share;
	row.first = first < rows ? (uint32_t)first : rows;
	row.count = rows - row.first < row.share ? rows - row.first : row.share;
	return row;
}

static inline SparkGpuError GlmRowShareNormC(uint32_t round_first, const GlmRowShare *row, const uint16_t *reduced, uint16_t *residual,
	const uint16_t *weight, uint32_t keep_residual, uint16_t *normed, uint32_t dimension, float epsilon, SparkGpuStream stream)
{
	uint16_t *own = residual + (uint64_t)row->first * dimension;
	if ( row->count == 0u )
		return SPARK_GPU_SUCCESS;
	if ( round_first != 0u )
		return NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(row->count, 1u, 1u, 0u, 1u, stream,
			reduced, own, weight, keep_residual != 0u ? own : (uint16_t *)0, normed, dimension, dimension, epsilon);
	return NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(row->count, 1u, 1u, 0u, 1u, stream,
		reduced, own, weight, keep_residual != 0u ? own : (uint16_t *)0, normed, dimension, dimension, epsilon);
}

#endif
