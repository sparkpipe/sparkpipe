#pragma once

#include "inference/kernels/layout.h"
#include "include/sparkpipe/spark_error_site.h"
#include <stdint.h>
#include <stdio.h>

#define LM_UNPAREN(...) __VA_ARGS__

#define LM_LAUNCH_OK 0
#define LM_LAUNCH_ERR_SHAPE (-41)
#define LM_LAUNCH_ERR_TILE (-42)
#define LM_LAUNCH_ERR_SHARED (-43)
#define LM_LAUNCH_ERR_MAP (-44)
#define LM_LAUNCH_ERR_ATTRIBUTE (-45)
#define LM_LAUNCH_ERR_LAUNCH (-46)
#define LM_LAUNCH_ERR_OUTPUT (-47)

#define LM_LAUNCH_REFUSE(...) \
	do { \
		(void)fprintf(stderr, __VA_ARGS__); \
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE); \
	} while (0)

#define LM_GPU_REFUSE(...) \
	do { \
		(void)fprintf(stderr, __VA_ARGS__); \
		SPARK_FAIL(SPARK_GPU_ERROR_INVALID_VALUE); \
	} while (0)

#define LM_LAUNCH_GRID_Y_MAX 65535u
#define LM_LAUNCH_TILE_MIN 16u
#define LM_LAUNCH_TILE_MAX 64u

static inline uint32_t LmLaunchGridRows(uint32_t rows)
{
	return rows < LM_LAUNCH_GRID_Y_MAX ? rows : LM_LAUNCH_GRID_Y_MAX;
}

static inline uint32_t LmGemmSelectTileK(uint32_t preferred_tile_k, uint32_t input_dimension)
{
	if ((input_dimension % preferred_tile_k) == 0u) {
		return preferred_tile_k;
	}
	if ((input_dimension % 32u) == 0u) {
		return 32u;
	}
	return 0u;
}

typedef struct LmLaunchShape {
	uint32_t tokens;
	uint32_t top_k;
	uint32_t expert_count;
	uint32_t input_dimension;
	uint32_t output_dimension;
	uint32_t stored_bits;
	uint32_t stored_bits_a;
	uint32_t tile_n;
	uint32_t tile_k;
	uint32_t stages;
	uint32_t interleaved_b;
	uint32_t k_tail;
} LmLaunchShape;

typedef struct LmLaunchPlan {
	uint32_t tile_m;
	uint32_t shared_bytes;
	uint32_t grid_blocks;
	uint32_t block_threads;
	uint64_t workspace_bytes;
	uint32_t swizzle_span;
} LmLaunchPlan;

static inline uint32_t LmLaunchPeakRows(const LmLaunchShape *shape)
{
	if (shape->expert_count == 0u) {
		return 0u;
	}
	uint64_t total = (uint64_t)shape->tokens * shape->top_k + shape->expert_count - 1u;
	return (uint32_t)((total / shape->expert_count) * 2u);
}

#define LmLaunchPeakRowsPerGroup LmLaunchPeakRows

static inline uint32_t LmLaunchSelectTile(uint32_t peak_rows)
{
	if (peak_rows <= 16u) {
		return 16u;
	}
	return peak_rows <= 32u ? 32u : 64u;
}

static inline uint32_t LmLaunchGroupedTileM(uint32_t tokens, uint32_t top_k, uint32_t expert_count)
{
	LmLaunchShape shape = {
		tokens, top_k, expert_count, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
	};
	return LmLaunchSelectTile(LmLaunchPeakRows(&shape));
}

static inline uint32_t LmLaunchSharedBytes(const LmLaunchShape *shape, uint32_t tile_m)
{
	uint32_t bits_a = shape->stored_bits_a != 0u ? shape->stored_bits_a : shape->stored_bits;
	uint32_t a = (tile_m * shape->tile_k * bits_a) / 8u;
	uint32_t b = shape->interleaved_b != 0u
		? (17u * (shape->tile_n / 16u) * (shape->tile_k / 2u))
		: (shape->tile_n * shape->tile_k * shape->stored_bits) / 8u;
	return (shape->stages * (a + b)) + (shape->stages * 8u);
}

static inline int32_t LmLaunchShapeValid(const LmLaunchShape *shape, uint32_t multiprocessors,
	const LmLaunchPlan *plan)
{
	if (shape == 0 || plan == 0 || multiprocessors == 0u) {
		return 0;
	}
	if (shape->expert_count == 0u || shape->tile_n == 0u || shape->tile_k == 0u) {
		return 0;
	}
	return shape->stages >= 2u ? 1 : 0;
}

static inline int32_t LmLaunchSwizzleValid(const LmLaunchShape *shape, LmLaunchPlan *plan)
{
	uint32_t pitch = (shape->tile_k * shape->stored_bits) / 8u;
	plan->swizzle_span = LmSwizzleSpanFor(pitch);
	int32_t interleaved_ok = (shape->interleaved_b != 0u && pitch == 16u) ? 1 : 0;
	if ((plan->swizzle_span == 0u || pitch != plan->swizzle_span) && !interleaved_ok) {
		return 0;
	}
	if (shape->stored_bits_a == 0u) {
		return 1;
	}
	uint32_t act_pitch = (shape->tile_k * shape->stored_bits_a) / 8u;
	uint32_t act_span = LmSwizzleSpanFor(act_pitch);
	if (act_span == 0u) {
		return 0;
	}
	if (shape->interleaved_b == 0u) {
		return act_pitch == act_span ? 1 : 0;
	}
	return (act_pitch % act_span) == 0u ? 1 : 0;
}

static inline int32_t LmLaunchPlanBuild(const LmLaunchShape *shape, uint32_t multiprocessors,
	LmLaunchPlan *plan)
{
	if (!LmLaunchShapeValid(shape, multiprocessors, plan)) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	plan->tile_m = LmLaunchSelectTile(LmLaunchPeakRows(shape));
	if (plan->tile_m < LM_LAUNCH_TILE_MIN || plan->tile_m > LM_LAUNCH_TILE_MAX) {
		return LM_LAUNCH_ERR_TILE;
	}
	if (shape->k_tail == 0u && (shape->input_dimension % shape->tile_k) != 0u) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	plan->shared_bytes = LmLaunchSharedBytes(shape, plan->tile_m);
	if (plan->shared_bytes > LM_SMEM_SM_TOTAL) {
		return LM_LAUNCH_ERR_SHARED;
	}
	if (!LmLaunchSwizzleValid(shape, plan)) {
		return LM_LAUNCH_ERR_MAP;
	}
	plan->grid_blocks = multiprocessors;
	plan->block_threads = 8u * 32u;
	plan->workspace_bytes = 0u;
	return LM_LAUNCH_OK;
}

#define LM_LAUNCH_MAX_OPTIN_KERNELS 16u
#define LM_LAUNCH_MAX_TRACKED_DEVICES 64u
