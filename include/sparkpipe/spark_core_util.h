#pragma once

#include <stddef.h>
#include <stdint.h>

static inline int32_t SparkCheckedAddQuad(uint64_t a, uint64_t b, uint64_t *out)
{
	if (b > UINT64_MAX - a) {
		return 0;
	}
	*out = a + b;
	return 1;
}
#define SparkCheckedAddU64 SparkCheckedAddQuad

static inline int32_t SparkCheckedMulQuad(uint64_t a, uint64_t b, uint64_t *out)
{
	if (a != 0u && b > UINT64_MAX / a) {
		return 0;
	}
	*out = a * b;
	return 1;
}
#define SparkCheckedMulU64 SparkCheckedMulQuad

static inline int32_t SparkCheckedAddWord(uint32_t a, uint32_t b, uint32_t *out)
{
	if (b > UINT32_MAX - a) {
		return 0;
	}
	*out = a + b;
	return 1;
}
#define SparkCheckedAddU32 SparkCheckedAddWord

static inline int32_t SparkCheckedMulWord(uint32_t a, uint32_t b, uint32_t *out)
{
	if (a != 0u && b > UINT32_MAX / a) {
		return 0;
	}
	*out = a * b;
	return 1;
}
#define SparkCheckedMulU32 SparkCheckedMulWord

static inline int32_t SparkCheckedAddSize(size_t a, size_t b, size_t *out)
{
	if (b > SIZE_MAX - a) {
		return 0;
	}
	*out = a + b;
	return 1;
}

static inline int32_t SparkCheckedMulSize(size_t a, size_t b, size_t *out)
{
	if (a != 0u && b > SIZE_MAX / a) {
		return 0;
	}
	*out = a * b;
	return 1;
}

static inline int32_t SparkAlignUpQuad(uint64_t value, uint64_t align, uint64_t *out)
{
	uint64_t rem;
	if (align == 0u) {
		return 0;
	}
	rem = value % align;
	if (rem == 0u) {
		*out = value;
		return 1;
	}
	return SparkCheckedAddQuad(value, align - rem, out);
}
#define SparkCheckedAlignUpU64 SparkAlignUpQuad

static inline uint64_t SparkFnvInit(void)
{
	return UINT64_C(1469598103934665603);
}
#define SparkFnv1a64Init SparkFnvInit

static inline uint64_t SparkFnvBytes(uint64_t h, const void *data, size_t len)
{
	const uint8_t *p = (const uint8_t *)data;
	for (size_t i = 0u; i < len; i++) {
		h ^= (uint64_t)p[i];
		h *= UINT64_C(1099511628211);
	}
	return h;
}
#define SparkFnv1a64Bytes SparkFnvBytes

static inline uint64_t SparkFnvQuad(uint64_t h, uint64_t v)
{
	return (h ^ v) * UINT64_C(1099511628211);
}
#define SparkFnv1a64U64 SparkFnvQuad

static inline uint64_t SparkFnvMix(uint64_t h)
{
	h ^= h >> 33u;
	h *= UINT64_C(0xff51afd7ed558ccd);
	return h ^ (h >> 33u);
}
#define SparkFnv1a64Mix SparkFnvMix

static inline uint64_t SparkMinQuad(uint64_t a, uint64_t b)
{
	return a < b ? a : b;
}
#define SparkMinU64 SparkMinQuad

static inline uint64_t SparkMaxQuad(uint64_t a, uint64_t b)
{
	return a > b ? a : b;
}
#define SparkMaxU64 SparkMaxQuad

static inline uint32_t SparkMinWord(uint32_t a, uint32_t b)
{
	return a < b ? a : b;
}
#define SparkMinU32 SparkMinWord

static inline uint32_t SparkMaxWord(uint32_t a, uint32_t b)
{
	return a > b ? a : b;
}
#define SparkMaxU32 SparkMaxWord

static inline size_t SparkMinSize(size_t a, size_t b)
{
	return a < b ? a : b;
}

static inline size_t SparkMaxSize(size_t a, size_t b)
{
	return a > b ? a : b;
}
