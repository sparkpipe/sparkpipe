#pragma once

#include <stdbool.h>
#include <stdint.h>

#define LM_WARP_LANES 32u
#define LM_SMEM_STATIC_LIMIT 49152u
#define LM_SMEM_SM_TOTAL 131072u
#define LM_SWIZZLE_CHUNK_BYTES 16u
#define LM_SWIZZLE_SECTOR_BYTES 128u

static inline uint32_t LmTileBytes(uint32_t rows, uint32_t depth, uint32_t element_bits)
{
	return (rows * depth * element_bits) / 8u;
}

static inline uint32_t LmSwizzleSpanFor(uint32_t row_pitch_bytes)
{
	if ((row_pitch_bytes % 128u) == 0u) {
		return 128u;
	}
	if ((row_pitch_bytes % 64u) == 0u) {
		return 64u;
	}
	return (row_pitch_bytes % 32u) == 0u ? 32u : 0u;
}

static inline uint32_t LmSwizzleRowSelector(uint32_t row, uint32_t row_pitch_bytes, uint32_t span_bytes)
{
	return ((row * row_pitch_bytes) / LM_SWIZZLE_SECTOR_BYTES) % (span_bytes / LM_SWIZZLE_CHUNK_BYTES);
}

static inline bool LmTileKIsSwizzleable(uint32_t tile_k, uint32_t element_bits)
{
	return ((tile_k * element_bits) % 8u) == 0u && LmSwizzleSpanFor(LmTileBytes(1u, tile_k, element_bits)) != 0u;
}

static inline bool LmTileTmaLoadable(uint32_t tile_k, uint32_t element_bits, bool swizzled)
{
	return ((tile_k * element_bits) % 8u) == 0u && (swizzled == false || LmTileKIsSwizzleable(tile_k, element_bits));
}

#define LmTileKIsTmaLoadable LmTileTmaLoadable

static inline uint32_t LmGridBlocksC(uint64_t elements, uint32_t threads)
{
	return (uint32_t)((elements + threads - 1u) / threads);
}

static inline uint32_t LmVecBlocksC(uint64_t elements, uint32_t threads)
{
	return (uint32_t)((((elements + 7u) >> 3u) + threads - 1u) / threads);
}

static inline bool LmIsAligned(const void *pointer, uintptr_t mask)
{
	return ((uintptr_t)pointer & mask) == 0u;
}

#define LmIsAligned16(pointer) \
	LmIsAligned((pointer), 15u)
#define LmIsAligned32(pointer) \
	LmIsAligned((pointer), 31u)
