#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
#define LM_CONSTEXPR constexpr
#else
#define LM_CONSTEXPR inline
#endif

#define LM_WARP_LANES 32u
#define LM_SMEM_STATIC_LIMIT 49152u
#define LM_SMEM_SM_TOTAL 131072u
#define LM_SWIZZLE_CHUNK_BYTES 16u
#define LM_SWIZZLE_SECTOR_BYTES 128u

static LM_CONSTEXPR uint32_t LmTileBytes(uint32_t rows, uint32_t depth, uint32_t element_bits)
{
	return((rows * depth * element_bits) / 8u);
}

static LM_CONSTEXPR uint32_t LmSwizzleSpanFor(uint32_t row_pitch_bytes)
{
	return((row_pitch_bytes % 128u) == 0u ? 128u
		: (row_pitch_bytes % 64u) == 0u ? 64u
		: (row_pitch_bytes % 32u) == 0u ? 32u : 0u);
}

static LM_CONSTEXPR uint32_t LmSwizzleRowSelector(uint32_t row, uint32_t row_pitch_bytes, uint32_t span_bytes)
{
	return(((row * row_pitch_bytes) / LM_SWIZZLE_SECTOR_BYTES)
		% (span_bytes / LM_SWIZZLE_CHUNK_BYTES));
}

static LM_CONSTEXPR bool LmTileKIsSwizzleable(uint32_t tile_k, uint32_t element_bits)
{
	return(((tile_k * element_bits) % 8u) == 0u
		&& LmSwizzleSpanFor(LmTileBytes(1u,tile_k,element_bits)) != 0u);
}

static LM_CONSTEXPR bool LmTileKIsTmaLoadable(uint32_t tile_k, uint32_t element_bits, bool swizzled)
{
	return(((tile_k * element_bits) % 8u) == 0u
		&& (swizzled == false || LmTileKIsSwizzleable(tile_k,element_bits)));
}

static inline uint32_t LmGridBlocksC(uint64_t elements, uint32_t threads) { return (uint32_t)((elements + threads - 1u) / threads); }
static inline uint32_t LmVecBlocksC(uint64_t elements, uint32_t threads) { return (uint32_t)((((elements + 7u) >> 3u) + threads - 1u) / threads); }

#ifdef __cplusplus
template<uint32_t THREADS>
static inline uint32_t LmGridBlocks(uint64_t elements) { return LmGridBlocksC(elements, THREADS); }

template<uint32_t THREADS>
static inline uint32_t LmVecBlocks(uint64_t elements) { return LmVecBlocksC(elements, THREADS); }
#endif

static inline bool LmIsAligned16(const void *pointer) { return(((uintptr_t)pointer & 15u) == 0u); }
