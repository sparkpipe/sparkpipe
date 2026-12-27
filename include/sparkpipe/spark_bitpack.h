#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef union SparkBitpackF32 {
	float value;
	uint32_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint32_t sign : 1;
		uint32_t exponent : 8;
		uint32_t mantissa : 23;
#else
		uint32_t mantissa : 23;
		uint32_t exponent : 8;
		uint32_t sign : 1;
#endif
	} fields;
} SparkBitpackF32;

typedef union SparkBitpackBf16 {
	uint16_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint16_t sign : 1;
		uint16_t exponent : 8;
		uint16_t mantissa : 7;
#else
		uint16_t mantissa : 7;
		uint16_t exponent : 8;
		uint16_t sign : 1;
#endif
	} fields;
} SparkBitpackBf16;

typedef union SparkBitpackBf16KeyIndex32 {
	uint32_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint32_t ord_key : 16;
		uint32_t inv_idx : 16;
#else
		uint32_t inv_idx : 16;
		uint32_t ord_key : 16;
#endif
	} fields;
} SparkBitpackBf16KeyIndex32;

typedef union SparkBitpackF32KeyIndex64 {
	uint64_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint64_t ord_key : 32;
		uint64_t inv_idx : 32;
#else
		uint64_t inv_idx : 32;
		uint64_t ord_key : 32;
#endif
	} fields;
} SparkBitpackF32KeyIndex64;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(SparkBitpackF32) == 4u, "SparkBitpackF32 must be 4 bytes");
_Static_assert(sizeof(SparkBitpackBf16) == 2u, "SparkBitpackBf16 must be 2 bytes");
_Static_assert(sizeof(SparkBitpackBf16KeyIndex32) == 4u, "SparkBitpackBf16KeyIndex32 must be 4 bytes");
_Static_assert(sizeof(SparkBitpackF32KeyIndex64) == 8u, "SparkBitpackF32KeyIndex64 must be 8 bytes");
#endif

static inline uint32_t SparkBitpackF32ToOrdered(float value)
{
	SparkBitpackF32 bits;
	bits.value = value;
	if ( bits.fields.exponent == 0xFFu && bits.fields.mantissa != 0u )
		return 1u;
	if ( bits.fields.exponent == 0u && bits.fields.mantissa == 0u )
		bits.fields.sign = 0u;
	if ( bits.fields.sign != 0u )
		return ~bits.raw;
	bits.fields.sign = 1u;
	return bits.raw;
}

static inline uint16_t SparkBitpackBf16ToOrdered(uint16_t raw_bf16)
{
	SparkBitpackBf16 bits;
	bits.raw = raw_bf16;
	if ( bits.fields.exponent == 0xFFu && bits.fields.mantissa != 0u )
		return 1u;
	if ( bits.fields.exponent == 0u && bits.fields.mantissa == 0u )
		bits.fields.sign = 0u;
	if ( bits.fields.sign != 0u )
		return (uint16_t)(~bits.raw);
	bits.fields.sign = 1u;
	return bits.raw;
}

static inline uint32_t SparkBitpackPackBf16(uint16_t raw_bf16, uint16_t index)
{
	SparkBitpackBf16KeyIndex32 packed;
	packed.raw = 0u;
	packed.fields.ord_key = SparkBitpackBf16ToOrdered(raw_bf16);
	packed.fields.inv_idx = (uint16_t)(0xFFFFu - index);
	return packed.raw;
}

static inline uint16_t SparkBitpackUnpackIndex32(uint32_t packed_raw)
{
	SparkBitpackBf16KeyIndex32 packed;
	packed.raw = packed_raw;
	return (uint16_t)(0xFFFFu - packed.fields.inv_idx);
}

static inline uint64_t SparkBitpackPackF32(float value, uint32_t index)
{
	SparkBitpackF32KeyIndex64 packed;
	packed.raw = 0u;
	packed.fields.ord_key = SparkBitpackF32ToOrdered(value);
	packed.fields.inv_idx = 0xFFFFFFFFu - index;
	return packed.raw;
}

static inline uint32_t SparkBitpackUnpackIndex64(uint64_t packed_raw)
{
	SparkBitpackF32KeyIndex64 packed;
	packed.raw = packed_raw;
	return (uint32_t)(0xFFFFFFFFu - packed.fields.inv_idx);
}

#ifdef __cplusplus
}
#endif
