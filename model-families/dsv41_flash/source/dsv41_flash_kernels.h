#ifndef SPARKPIPE_DSV41_FLASH_KERNELS_H
#define SPARKPIPE_DSV41_FLASH_KERNELS_H

#include <assert.h>
#include <math.h>
#include <stdalign.h>
#include <stdint.h>

#include "sparkpipe/spark_kv_shard.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_dsv41_embedded.h"

#define D41_STATIC_ASSERT static_assert

typedef struct D41Float2 {
	float x, y;
} D41Float2;

typedef struct D41U32x2 {
	uint32_t x, y;
} D41U32x2;

typedef struct D41U32x4 {
	uint32_t x, y, z, w;
} D41U32x4;

typedef struct D41Grid {
	uint32_t x, y, z;
} D41Grid;

static inline D41Grid DfGridX(uint32_t x)
{
	return (D41Grid){x, 1u, 1u};
}

static inline D41Grid DfGridXY(uint32_t x, uint32_t y)
{
	return (D41Grid){x, y, 1u};
}

static inline D41Grid D41Grid3(uint32_t x, uint32_t y, uint32_t z)
{
	return (D41Grid){x, y, z};
}

static inline SparkGpuError DfQuantByte(SparkGpuStream st, uint16_t *data, uint64_t count)
{
	if (!data || !count || count % 32u != 0u)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint32_t groups = (uint32_t)(count / 32u);
	return D41Skl2_d41_fp8_qdq_256((groups + 7u) / 8u, 1u, 1u, 0u, 1u, st, data, data, groups);
}

static inline SparkGpuError DfQuantNibble(SparkGpuStream st, uint16_t *data, uint64_t groups)
{
	if (((uintptr_t)data & 15u) == 0u) {
		uint64_t octets = groups * 4u;
		return D41Skl2_d41_fp4_pow2_qdq_vec_256((uint32_t)((octets + 255u) / 256u),
			1u, 1u, 0u, 1u, st, data, octets);
	}
	return D41Skl2_d41_fp4_pow2_qdq_256((uint32_t)((groups + 255u) / 256u),
		1u, 1u, 0u, 1u, st, data, (uint32_t)groups, 32u);
}

#endif
