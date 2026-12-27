#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_F8C12_MAGIC 0x32314338u
#define SPARK_F8C12_STRIPED_MAGIC 0x53323143u
#define SPARK_F8C12_VERSION 1u
#define SPARK_F8C12_HEADER_BYTES 32u
#define SPARK_F8C12_STRIPED_HEADER_BYTES 32u
#define SPARK_F8C12_ROW_DESC_BYTES 16u
#define SPARK_F8C12_WINDOW_PAIRS 8u
#define SPARK_F8C12_MAX_HIGH_BASE 120u
#define SPARK_F8C12_ESCAPE_RECORD_BYTES 6u
#define SPARK_F8C12_MAX_ELEMENTS UINT32_MAX

typedef union SparkBf16Bits {
	uint16_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint16_t sign : 1;
		uint16_t pair : 7;
		uint16_t low : 8;
#else
		uint16_t low : 8;
		uint16_t pair : 7;
		uint16_t sign : 1;
#endif
	} fields;
} SparkBf16Bits;

typedef union SparkF8c12NibblePair {
	uint8_t raw;
	struct {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
		uint8_t hi_sign : 1;
		uint8_t hi_delta : 3;
		uint8_t lo_sign : 1;
		uint8_t lo_delta : 3;
#else
		uint8_t lo_delta : 3;
		uint8_t lo_sign : 1;
		uint8_t hi_delta : 3;
		uint8_t hi_sign : 1;
#endif
	} fields;
} SparkF8c12NibblePair;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(SparkBf16Bits) == 2u, "SparkBf16Bits must be 2 bytes");
_Static_assert(sizeof(SparkF8c12NibblePair) == 1u, "SparkF8c12NibblePair must be 1 byte");
#endif

typedef struct SparkF8c12Plan {
	uint32_t high_base;
	uint32_t flags;
	uint64_t element_count;
	uint64_t escape_count;
	uint64_t encoded_bytes;
} SparkF8c12Plan;

typedef struct SparkF8c12RowDesc {
	uint32_t high_base;
	uint32_t escape_offset;
	uint32_t escape_count;
	uint32_t reserved;
} SparkF8c12RowDesc;

typedef struct SparkF8c12StripedPlan {
	uint32_t row_count;
	uint32_t row_elements;
	uint32_t row_nibble_bytes;
	uint32_t total_escapes;
	uint32_t flags;
	uint32_t reserved;
	uint64_t encoded_bytes;
} SparkF8c12StripedPlan;

uint64_t SparkF8c12EncodedBytes(uint64_t element_count, uint64_t escape_count);

uint64_t SparkF8c12MaxEncodedBytes(uint64_t element_count);

SparkStatus SparkF8c12PlanEncode(const uint16_t *bf16_values, uint64_t element_count, SparkF8c12Plan *plan);

SparkStatus SparkF8c12Encode(const uint16_t *bf16_values, uint64_t element_count, uint8_t *out_buffer,
	uint64_t out_capacity, uint64_t *out_written_bytes);

SparkStatus SparkF8c12Inspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12Plan *plan);

SparkStatus SparkF8c12Decode(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_bf16,
	uint64_t out_element_capacity, uint64_t *out_element_count);

uint64_t SparkF8c12StripedEncodedBytes(uint32_t row_count, uint32_t row_elements, uint32_t total_escapes);

SparkStatus SparkF8c12StripedPlanEncode(const uint16_t *bf16_rows, uint32_t row_count, uint32_t row_elements,
	SparkF8c12StripedPlan *plan);

SparkStatus SparkF8c12StripedEncode(const uint16_t *bf16_rows, uint32_t row_count, uint32_t row_elements,
	uint8_t *out_buffer, uint64_t out_capacity, uint64_t *out_written_bytes);

SparkStatus SparkF8c12StripedInspect(const uint8_t *encoded, uint64_t encoded_bytes, SparkF8c12StripedPlan *plan);

SparkStatus SparkF8c12StripedDecodeRow(const uint8_t *encoded, uint64_t encoded_bytes, uint32_t row_index,
	uint16_t *out_row, uint32_t out_element_capacity);

SparkStatus SparkF8c12StripedDecodeAll(const uint8_t *encoded, uint64_t encoded_bytes, uint16_t *out_rows,
	uint64_t out_element_capacity, uint64_t *out_element_count);

#ifdef __cplusplus
}
#endif
