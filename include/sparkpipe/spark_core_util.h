#pragma once

#include <stddef.h>
#include <stdint.h>

static inline int32_t SparkCheckedAddWide(uint64_t a, uint64_t b, uint64_t *out)
{
	if ( b > UINT64_MAX - a ) return 0;
	*out = a + b;
	return 1;
}

static inline int32_t SparkCheckedMulWide(uint64_t a, uint64_t b, uint64_t *out)
{
	if ( a != 0u && b > UINT64_MAX / a ) return 0;
	*out = a * b;
	return 1;
}

static inline int32_t SparkCheckedAddWord(uint32_t a, uint32_t b, uint32_t *out)
{
	if ( b > UINT32_MAX - a ) return 0;
	*out = a + b;
	return 1;
}

static inline int32_t SparkCheckedMulWord(uint32_t a, uint32_t b, uint32_t *out)
{
	if ( a != 0u && b > UINT32_MAX / a ) return 0;
	*out = a * b;
	return 1;
}

static inline int32_t SparkCheckedAddSize(size_t a, size_t b, size_t *out)
{
	if ( b > SIZE_MAX - a ) return 0;
	*out = a + b;
	return 1;
}

static inline int32_t SparkCheckedMulSize(size_t a, size_t b, size_t *out)
{
	if ( a != 0u && b > SIZE_MAX / a ) return 0;
	*out = a * b;
	return 1;
}

static inline int32_t SparkCheckedAlignWide(uint64_t value, uint64_t align, uint64_t *out)
{
	uint64_t rem;
	if ( align == 0u ) return 0;
	rem = value % align;
	if ( rem == 0u ) {
    *out = value;
    return 1;
}
	return SparkCheckedAddWide(value, align - rem, out);
}

static inline uint64_t SparkFnvInitWide(void) { return UINT64_C(1469598103934665603); }

static inline uint64_t SparkFnvHashBytes(uint64_t h, const void *data, size_t len)
{
	const uint8_t *p = (const uint8_t *)data;
	for (size_t i = 0u; i < len; i++) {
		h ^= (uint64_t)p[i];
		h *= UINT64_C(1099511628211);
	}
	return h;
}

static inline uint64_t SparkFnvHashWide(uint64_t h, uint64_t v)
{
	return (h ^ v) * UINT64_C(1099511628211);
}

static inline uint64_t SparkFnvMixWide(uint64_t h)
{
	h ^= h >> 33u;
	h *= UINT64_C(0xff51afd7ed558ccd);
	return h ^ (h >> 33u);
}

static inline uint64_t SparkMinWide(uint64_t a, uint64_t b) { return a < b ? a : b; }
static inline uint64_t SparkMaxWide(uint64_t a, uint64_t b) { return a > b ? a : b; }
static inline uint32_t SparkMinWord(uint32_t a, uint32_t b) { return a < b ? a : b; }
static inline uint32_t SparkMaxWord(uint32_t a, uint32_t b) { return a > b ? a : b; }
static inline size_t SparkMinSize(size_t a, size_t b) { return a < b ? a : b; }
static inline size_t SparkMaxSize(size_t a, size_t b) { return a > b ? a : b; }
